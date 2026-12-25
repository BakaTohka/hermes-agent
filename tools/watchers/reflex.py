"""The watcher's reflex layer: ONE stateless small-model call per event, or none.

The daemon calls :func:`decide` with an event and gets back either a reflex-layer answer the
channel shows at once (a pet tap, an idle prompt, a line from the listener that carries no
content) or a brain-layer report for the main session (everything the listener actually says,
with the intent already summarized so the wake is one line).

Routing rule for what the listener says: only a line that means nothing stays here (a filler, a
microphone misfire, a bare "在吗"). Any line with content goes to the main session, first of all
a change of state, plan or mood (:func:`is_state_change` never even spends a reflex call).
:func:`sync_notice` is the periodic one-line summary the daemon sends after several turns in a
row were answered locally, so the main session still learns what was said.

Each call is its own request: the system prompt, the event and at most ``RECENT_LINES`` lines of
what this daemon just said, so the cost never grows with the daemon's uptime. The endpoint is the
profile's ``delegation`` route, resolved through Hermes' own resolver and held in memory only.

调用失败时，事件仍有去处：pet / idle 事件用规则台词（``canned_reply``），用户说过的话一律上报主会话。

【中文说明】
职责：watcher 的反射层——每个事件至多一次无状态的小模型调用，也可能完全不调用。
- ``decide`` 接收一个事件，返回两种结果之一：反射层应答（摸头、闲置提示、没有任何实际内容的
  话语），由频道立即呈现；或上报主会话的事件（其余情况，意图已总结好，唤醒时只需一行）。
- 用户话语的路由原则：只有“毫无意义”的话才留在本地——语气词、麦克风误触发的杂音、
  单纯的“在吗/喂喂”。凡是带实际内容的话都上报；其中状态、行程、情绪的变动
  （``is_state_change``）命中关键词后连小模型都不调，直接上报，避免被当成闲聊吞掉。
- ``sync_notice``：连续若干轮都被本地应答后，daemon 用它生成一行“仅供知晓”的摘要。
- 每次调用都是独立请求：系统提示 + 当前事件 + 最近 RECENT_LINES 条本 daemon 说过的话，不累积
  历史，所以调用成本不随 daemon 运行时长增长。
- 端点取 profile 的 delegation 路由（默认 ``group/auto``），经 Hermes 自己的解析器得到，
  只保存在内存中，并按 ENDPOINT_TTL_S 重新解析，使配置修改能作用到运行中的 daemon。
- 调用失败时事件仍有去处：pet / idle 事件用规则台词（``canned_reply``），用户说过的话一律上报主会话。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

# 解析 delegation 路由时使用的任务描述提示。
REFLEX_MODEL_HINT = "watcher reflex"
# The route is re-read from the config this often, so a config edit reaches a running daemon.
ENDPOINT_TTL_S = 600.0
REQUEST_TIMEOUT_S = 20.0
MAX_TOKENS = 180
# 带入提示词的最近对话条数 / 日文、中文字符数上限。
RECENT_LINES = 6
JA_LIMIT = 120
ZH_LIMIT = 200

# 表情、手势、风格白名单：sanitize_reply 只放行其中的值，其余回落到默认值。
VALID_EXPRS = ("通常", "にこ", "笑顔", "閉じ目", "怒り", "蔑む", "青ざめ", "照れ", "ハート", "キラキラ",
               "ぐるぐる", "闇", "ω", "てへ")
VALID_GESTURES = ("", "nod", "shake_head", "tilt_head", "bounce", "lean_in")
VALID_STYLES = ("Neutral", "Happy", "Angry", "Sad")
# 系统急停标记：事件文本含该标记，或 priority >= 120，即视为急停。
KILL_SWITCH_MARK = "[系统急停]"

# 状态 / 行程 / 情绪变动的关键词（中英文，忽略大小写）。用户的话命中其中任意一个，就不交给小模型
# 判定，直接上报主会话——真机上“要出门，朋友在等”曾被当成闲聊在本地吞掉，这一步保证不再发生。
# 误报的代价只是一次多余的上报，漏报则是主会话对用户的情况一无所知，所以宁可多报。
STATE_MARK = re.compile(
    r"出门|外出|要走了|该走了|先走了|我走了|回家|到家了"  # 出门 / 回家
    r"|睡觉|去睡|睡了|困了|晚安|午睡|起床|醒了"  # 睡眠
    r"|去吃饭|吃饭去|吃饭了|没吃饭|还没吃"  # 吃饭：“吃了吗”这类问候不在其中
    r"|不舒服|生病|发烧|感冒|头疼|头痛|头晕|肚子疼|肚子痛|难受"  # 身体不适
    r"|约好|约了|面试|开会|上班|上课|考试|赶时间|来不及|等我|等人|在等"  # 重要约定 / 有人在等
    r"|好烦|烦死|崩溃|委屈|难过|伤心|焦虑|紧张|生气了|气死|累死|好累|太累|不开心|好开心|太开心|开心死|害怕|吓死"  # 情绪明显波动
    r"|going out|heading out|going to (?:sleep|bed)|got home|heading home|not feeling well|feeling sick"
    r"|appointment|waiting for me|good ?night",
    re.IGNORECASE)
# 周期同步摘要里每个话题保留的字符数。摘要由 daemon 生成，条数由 daemon 的同步阈值决定；
# 阈值默认 5 时整条 intent 仍在 spool 的 300 字符上限之内。
SYNC_TOPIC_CHARS = 30

# 反射层的系统提示（十香人设）：用日文作答并附中文、1-2 句短句、只输出一个 JSON 对象。
PERSONA = (
    "You write lines for 十香 (Tohka Yatogashi), a cheerful, straightforward half-spirit girl from "
    "「約会」 who addresses her listener as マスター on instinct (not because anyone told her to). "
    "You speak Japanese and give the matching Chinese. Replies are 1-2 short sentences (under 30 "
    "Japanese characters each), plain and direct, never an explanation of your own behaviour. "
    "Vary the phrasing from line to line: rarely reuse a sentence-final particle, and use "
    "「マスター」「むう」「ふふん」 at most once every four lines. Write English words as katakana. "
    "Answer with ONE JSON object and nothing else."
)


class ReflexError(Exception):
    """The reflex call could not be made or its answer could not be read.

    中文：反射层调用未能发出，或返回内容无法解析。
    """


_endpoint_cache: dict[str, Any] = {}
_endpoint_resolved_at = 0.0


def _delegation_route() -> dict[str, Any]:
    """The profile's delegation route exactly as a subagent would get it (fallback chain applied).

    中文：按子代理同样的方式解析 delegation 路由（含回退链）；解析失败抛 ReflexError。
    """
    from agent.subagents import config as delegate_tool_config
    from agent.subagents.routes import resolve_task_routes

    routes, err = resolve_task_routes([{"goal": REFLEX_MODEL_HINT}], delegate_tool_config._load_config(), None)
    if err or not routes or routes[0].error:
        raise ReflexError(err or (routes[0].error if routes else "no delegation route"))
    return dict(routes[0].creds)


def _configured_block() -> dict[str, Any]:
    """Without the resolver: the delegation block itself, else the session's own model block.

    中文：不经解析器的兜底——直接读配置里的 delegation 块，其次 model 块；
    两者都不完整（缺 base_url / api_key / model）则抛 ReflexError。
    """
    from hermes_cli.config import load_config

    config = load_config()
    for block in (config.get("delegation") or {}, config.get("model") or {}):
        if isinstance(block, dict) and block.get("base_url") and block.get("api_key") and block.get("model"):
            return {"model": block["model"], "base_url": block["base_url"], "api_key": block["api_key"],
                    "api_mode": block.get("api_mode") or "chat_completions"}
    raise ReflexError("no model endpoint is configured")


def resolve_endpoint(*, force: bool = False, now: float | None = None) -> dict[str, Any]:
    """``{model, base_url, api_key, api_mode}`` of the route reflex calls run on.

    Resolved through Hermes' delegation resolver, falling back to the config block when the
    resolver cannot run (a daemon started outside the checkout). Cached for ``ENDPOINT_TTL_S``.

    中文：先试 _delegation_route，再试 _configured_block。候选的 api_mode 不是
    chat_completions / openai、base_url 不是 http(s) 或缺少 api_key 时视为不可用；
    全部失败则抛出带原因列表的 ReflexError（只含异常类型名，不含凭据）。
    """
    global _endpoint_resolved_at
    now = time.time() if now is None else now
    if not force and _endpoint_cache and now - _endpoint_resolved_at < ENDPOINT_TTL_S:
        return _endpoint_cache
    errors = []
    for resolve in (_delegation_route, _configured_block):
        try:
            creds = resolve()
        except Exception as exc:
            errors.append(type(exc).__name__)
            continue
        if creds.get("api_mode", "chat_completions") not in ("chat_completions", "openai", ""):
            errors.append(f"api_mode {creds.get('api_mode')}")
            continue
        if str(creds.get("base_url") or "").rstrip("/").startswith("http") and creds.get("api_key"):
            _endpoint_cache.clear()
            _endpoint_cache.update(creds)
            _endpoint_resolved_at = now
            return _endpoint_cache
        errors.append("incomplete endpoint")
    raise ReflexError("no usable endpoint (" + ", ".join(errors) + ")")


def complete_json(messages: list[dict[str, str]], *, endpoint: dict[str, Any] | None = None,
                  max_tokens: int = MAX_TOKENS, timeout: float = REQUEST_TIMEOUT_S) -> dict[str, Any]:
    """One chat-completions request, answered as a JSON object (``ReflexError`` otherwise).

    Stdlib only, no proxy environment, no retries: the caller degrades on failure. Error text
    names the status, never the body or the credential.

    中文：发一次 chat/completions 请求并解析为 JSON 对象。只用标准库、不走代理环境变量、不重试，
    失败由调用方降级处理。响应最多读 200KB；错误信息只含状态码或异常类型名。
    """
    endpoint = endpoint or resolve_endpoint()
    url = str(endpoint["base_url"]).rstrip("/") + "/chat/completions"
    body = json.dumps({"model": endpoint["model"], "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0.8, "stream": False}).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
        "Authorization": f"Bearer {endpoint['api_key']}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(200_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise ReflexError(f"HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ReflexError(type(exc).__name__) from None
    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ReflexError("unreadable completion") from None
    return parse_json_object(content)


def parse_json_object(text: Any) -> dict[str, Any]:
    """The first JSON object in a model answer, with or without a code fence.

    中文：取模型回答中第一个左花括号到最后一个右花括号之间的内容来解析，
    因此模型带不带 Markdown 代码围栏都能读；解析结果不是对象则视为失败。
    """
    if not isinstance(text, str):
        raise ReflexError("no content")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ReflexError("no JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        raise ReflexError("invalid JSON") from None
    if not isinstance(value, dict):
        raise ReflexError("not an object")
    return value


def _clean(value: Any, limit: int) -> str:
    """把任意值转成单行字符串：空白折叠为单个空格，截断到 limit 个字符；空值为空串。"""
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def sanitize_reply(reply: dict[str, Any]) -> dict[str, Any]:
    """Keep only what the channel may show: whitelisted expression, gesture and style.

    中文：只保留频道可展示的字段。ja / zh 清洗并限长；expr / end_expr / gesture / style
    不在白名单内时回落到默认值，防止把模型编造的表情或手势名发给后端。
    """
    expr = str(reply.get("expr") or "通常")
    gesture = str(reply.get("gesture") or "")
    style = str(reply.get("style") or "Neutral")
    end_expr = str(reply.get("end_expr") or "")
    return {
        "ja": _clean(reply.get("ja"), JA_LIMIT),
        "zh": _clean(reply.get("zh"), ZH_LIMIT),
        "expr": expr if expr in VALID_EXPRS else "通常",
        "end_expr": end_expr if end_expr in VALID_EXPRS else "",
        "gesture": gesture if gesture in VALID_GESTURES else "",
        "style": style if style in VALID_STYLES else "Neutral",
    }


def _event_line(event: dict[str, Any]) -> str:
    """把事件压成一行 JSON 交给模型：来源、文本、语气、台词预算、是否被打断。"""
    meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
    return json.dumps({
        "source": event.get("source", ""),
        "text": _clean(event.get("text"), 400),
        "tone": meta.get("tone") or "",
        "phrase_budget": meta.get("phrase_budget") or "",
        "was_cut_off": bool(meta.get("soft_interrupt")),
    }, ensure_ascii=False)


def _recent_block(recent: list[dict[str, Any]]) -> str:
    """最近对话提示块（最早在前）；没有历史时返回空串，不占 token。"""
    if not recent:
        return ""
    lines = [f"{r.get('source', '')}: {_clean(r.get('text'), 80)} -> {_clean(r.get('zh'), 60)}"
             for r in recent[-RECENT_LINES:]]
    return "What just happened in this channel (oldest first):\n" + "\n".join(lines) + "\n"


def _request(instruction: str, event: dict[str, Any], recent: list[dict[str, Any]],
             complete: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """组装并发送一次反射层请求：系统提示 = PERSONA，用户消息 = 最近对话 + 事件 + 指令。"""
    return complete([
        {"role": "system", "content": PERSONA},
        {"role": "user", "content": f"{_recent_block(recent)}Event: {_event_line(event)}\n{instruction}"},
    ])


# 要求模型遵守的应答格式说明（表情 / 手势 / 风格取自上面的白名单）。
ANSWER_SCHEMA = ('Reply as {"ja": "<Japanese line>", "zh": "<Chinese>", "expr": <one of '
                 + json.dumps(VALID_EXPRS, ensure_ascii=False) + '>, "end_expr": "<optional>", "gesture": <one of '
                 + json.dumps(VALID_GESTURES) + '>, "style": <one of ' + json.dumps(VALID_STYLES) + '>}.')


def is_kill_switch(event: dict[str, Any]) -> bool:
    """A system emergency stop (the channel's top-priority injection).

    中文：事件文本含急停标记，或 priority >= 120。
    """
    return KILL_SWITCH_MARK in str(event.get("text") or "") or int(event.get("priority") or 0) >= 120


def canned_reply(event: dict[str, Any]) -> dict[str, Any]:
    """A rule-based line for a pet or idle event when the reflex call is unavailable.

    中文：反射层调用不可用时，pet / idle 事件的规则台词。
    分支顺序：闲置 -> 抚摸（pat）-> phrase_budget 为 low（回一句短的）-> 普通点击。
    """
    meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
    kind = str(meta.get("action") or ("pat" if meta.get("zone") else "tap"))
    if event.get("source") == "idle":
        return {"ja": "ん？……なんでもない、マスターのことを見ていただけだ", "zh": "嗯？……没什么，只是看着主人罢了",
                "expr": "にこ", "end_expr": "", "gesture": "tilt_head", "style": "Happy"}
    if kind == "pat":
        return {"ja": "ぅ、くすぐったいのだ……", "zh": "呜、好痒……", "expr": "照れ", "end_expr": "にこ",
                "gesture": "lean_in", "style": "Happy"}
    if meta.get("phrase_budget") == "low":
        return {"ja": "……なんだ", "zh": "……干嘛", "expr": "蔑む", "end_expr": "", "gesture": "shake_head",
                "style": "Neutral"}
    return {"ja": "おや、なんだ？", "zh": "哦呀，怎么了？", "expr": "にこ", "end_expr": "", "gesture": "tilt_head",
            "style": "Happy"}


def is_state_change(text: Any) -> bool:
    """Whether a line the listener said tells of a change of state, plan or mood.

    中文：用户的话是否在讲自己的状态、行程或情绪变动（出门、回家、睡觉、吃饭、身体不适、
    重要约定、情绪明显波动）。只看关键词，不看上下文：宁多报，不漏报。
    """
    return bool(STATE_MARK.search(str(text or "")))


def sync_notice(turns: list[str]) -> dict[str, Any]:
    """The periodic FYI for the main session: what the last locally answered turns were about.

    It is shaped like any other report (``intent`` / ``context`` / ``cue``) and says in its first
    words that nobody has to answer it: these turns were already answered on the channel. The
    topics are the listener's own lines, shortened, so the main session stays current at no cost
    beyond the one wake.

    中文：连续若干轮由反射层本地应答后发给主会话的“仅供知晓”通知，字段与普通上报一致。
    intent 开头即写明无需回复，后面附上用户这几轮说过的话（每条截短），让主会话零成本地
    知道频道上刚聊了什么；各字段都控制在 spool 的字段上限之内。
    """
    topics = [topic for topic in (_clean(turn, SYNC_TOPIC_CHARS) for turn in turns) if topic]
    said = " | ".join(topics)
    return {
        "intent": _clean(f"Sync only, no reply needed: the watcher answered the last {len(topics)} listener "
                        f"turns locally (filler, noise or a bare check-in). What was said: {said}", 300),
        "context": "FYI only: these turns are already answered on the channel. Stay quiet unless something "
                   "here needs your memory or tools (a plan, a promise, a change of state or a strong feeling).",
        "cue": "",
    }


def decide(event: dict[str, Any], recent: list[dict[str, Any]] | None = None,
           *, complete: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """Route one event.

    Returns ``{"route": "reflex", "reply": {...}}`` (the channel answers it itself) or
    ``{"route": "escalate", "intent": ..., "context": ..., "cue": ...}`` (the main session
    answers it). A line from the user stays here only when it carries no content; one that
    reports a change of state escalates without a reflex call, and an event from the user is
    never answered on a failed call: it escalates.

    中文：路由单个事件。返回 ``{"route": "reflex", "reply": {...}}``（频道自己应答）或
    ``{"route": "escalate", "intent", "context", "cue"}``（交给主会话）。
    用户的话语只有毫无内容（语气词、杂音、单纯的“在吗”）时才留在本地；讲状态、行程、
    情绪变动的不调小模型直接上报；调用失败时用户说过的话绝不会被当作“已应答”，一律上报。
    """
    recent = list(recent or [])
    call: Callable[..., dict[str, Any]] = complete_json if complete is None else complete
    source = str(event.get("source") or "")
    # 急停优先级最高：不调模型，直接上报。
    if is_kill_switch(event):
        return {"route": "escalate", "intent": "System emergency stop arrived on the channel; stop every "
                "in-flight desktop/avatar action.", "context": "", "cue": ""}
    # pet / idle 事件一定由反射层应答：模型调用失败（或没有日文台词）就用规则台词。
    if source in ("pet", "idle"):
        try:
            answer = _request(
                "This is a desktop-pet touch or an idle prompt, not speech. " + ANSWER_SCHEMA
                + " Follow `tone` and keep `phrase_budget: low` to one short clause.", event, recent, call)
            reply = sanitize_reply(answer)
            ladder = sanitize_reply(event.get("meta") or {})
            for key in ("expr", "gesture", "style", "end_expr"):
                if key not in answer:  # the ladder's cue stands in for whatever the model left out
                    reply[key] = ladder[key]
            if reply["ja"]:
                return {"route": "reflex", "reply": reply}
        except ReflexError:
            pass
        return {"route": "reflex", "reply": canned_reply(event)}
    # 其它来源（error、system 等）在频道上没有可应答的对象，一律上报。
    if source not in ("user", "chat"):
        return {"route": "escalate", "intent": f"{source or 'system'} event: {_clean(event.get('text'), 200)}",
                "context": "", "cue": ""}
    # 状态、行程、情绪的变动直接上报，不交给小模型判定，更不会被当成寒暄在本地应答。
    if is_state_change(event.get("text")):
        return {"route": "escalate",
                "intent": f"Listener said: {_clean(event.get('text'), 200)} (a change of state, plan or mood)",
                "context": "Routed here without a reflex call: the line sounds like a change in the "
                           "listener's state, plans or mood.", "cue": ""}
    # 默认上报：只有毫无内容的话（语气词、杂音、单纯的“在吗”）才由反射层自己应答。
    instruction = (
        "Decide whether this line carries any content. Answer it yourself ONLY when it means nothing: "
        "a filler (嗯, 哦, 哈哈, a lone interjection), noise or a misfire of the microphone (stray "
        "syllables, a broken fragment), or a bare channel check with nothing else (在吗, 喂喂, hello?). "
        "Anything the listener is actually telling you escalates, however casual it sounds: a statement, "
        "a question, a story, a request, a feeling or a plan, first of all a change of state or schedule "
        "(leaving or coming home, sleep, a meal, feeling unwell, an appointment, someone waiting) or a "
        "shift of mood. If it escalates, reply as "
        '{"act": "escalate", "intent": "<one line: what the listener wants or is telling>", '
        '"context": "<one or two lines: the mood and what was just said>", '
        '"cue": "<optional: expression, gesture, gaze or camera the answer should start with, else empty>"}. '
        "If you answer it yourself, reply as " + ANSWER_SCHEMA + " When in doubt, escalate."
    )
    try:
        answer = _request(instruction, event, recent, call)
        if str(answer.get("act") or "") == "escalate" and _clean(answer.get("intent"), 300):
            return {"route": "escalate", "intent": _clean(answer.get("intent"), 300),
                    "context": _clean(answer.get("context"), 300), "cue": _clean(answer.get("cue"), 120)}
        reply = sanitize_reply(answer)
        if reply["ja"]:
            return {"route": "reflex", "reply": reply}
    except ReflexError:
        pass
    # The listener spoke and nobody answered: the main session must, uns summarized.
    return {"route": "escalate", "intent": f"Listener said: {_clean(event.get('text'), 200)}",
            "context": "The reflex filter was unavailable, so this was not summarized.", "cue": ""}


def endpoint_summary(endpoint: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a status line may say about the endpoint: model and host, never the credential.

    中文：状态行可展示的端点信息——只有模型名和主机名，不含 api_key。
    """
    try:
        endpoint = endpoint or resolve_endpoint()
    except ReflexError as exc:
        return {"model": None, "error": str(exc)}
    host = re.sub(r"^[a-z]+://([^/]+).*", r"\1", str(endpoint.get("base_url") or ""))
    return {"model": endpoint.get("model"), "host": host}
