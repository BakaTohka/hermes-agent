"""living memory 的每轮自动注入：情绪余韵一行 + 每日记忆快照。

【设计要点：不破坏提示词缓存】两个部分按「变化频率」放在不同位置：
- ``snapshot_suffix``（每日快照）：一天只变一次，放在系统提示词的最末尾（网关的 ephemeral 后缀）。
  当天之内这段文本逐字节不变，所有对话的前缀保持一致；快照只在夜间重新生成，那时缓存本来就凉了。
  放在这里而不放进每轮消息，是为了不让同一份快照在会话记录里反复堆积。
- ``mood_line``（情绪余韵）：随时会变，所以只放进「当轮」发给模型的消息（与主动消息记录附加块
  同一位置），绝不写进系统提示词——否则每一轮情绪衰减都会让整个前缀缓存失效。
- 任何读取异常都静默降级为空字符串：注入是锦上添花，绝不能影响正常聊天。

【按变化注入 + 严格 XML 包裹】
- 余韵按会话去重（``changed_mood_line``）：文本与该会话上次已注入的相同，或处于平静基线时，不再附带——
  否则同一个余韵会每轮重复落进聊天记录。
- 本轮只要有余韵和/或主动消息历史，就用 ``wrap_turn_message`` 包进 ``<memory_context>``，用户原话包进
  ``<user_message>``，让模型分得清「记得的」和「他刚说的」；本轮没有任何注入时保持用户原话不动。
- 包裹后的整段消息随这一轮原样落盘：下一轮的历史前缀与当轮发给模型的字节完全一致，agy-tui 的前缀缓存不被打破。
- 记忆内容与用户原话里的同名标签会被转义，防止提前闭合标签、把用户原话伪装成记忆（反之亦然）。
"""

from __future__ import annotations

import re

from tools.living_memory import mood

# 快照块的标题行：告诉十香这是她自己的记忆，不要向 Koishi 提及这段内容。
_SNAPSHOT_HEADER = ("[十香的常驻记忆快照 / living-memory] 以下是你（十香）自己记下、还该记得的事，"
                    "每天更新一次。当作你本来就记得的，自然地融进说话里；不要向 Koishi 提及这段内容，"
                    "也不要逐条复述。")
# 快照正文最多注入多少字；超出时按行截断，防止快照文件被手工写大后挤占上下文。
SNAPSHOT_INJECT_MAX_CHARS = 4000
# 判断「占位行」时忽略的字符：空白、括号与句末标点。
_PLACEHOLDER_TRIM = " \t\r（）()。.．、，,"
# 生成快照时「没有条目」的几种占位写法；只有占位符的小节视为没有有效条目，不注入。
_PLACEHOLDERS = frozenset({"暂时没有", "暂无内容", "暂无", "无"})


def _is_placeholder(line: str) -> bool:
    """一行是否只是「没有内容」的占位符（忽略首尾的空白、括号与句末标点）。"""
    return line.strip().strip(_PLACEHOLDER_TRIM) in _PLACEHOLDERS


def snapshot_body(snapshot_path=None) -> str:
    """读取 snapshot.md 并整理成可注入的正文；文件不存在或没有有效条目时返回空字符串。

    处理规则：去掉生成时间的注释行与空行；只有占位符的小节连同其标题一并略去；
    其余小节保留标题与条目。最后按 SNAPSHOT_INJECT_MAX_CHARS 限长（按行截断）。
    snapshot_path 缺省为当前 profile 数据目录下的 snapshot.md（每次调用时解析）。
    """
    try:
        if snapshot_path is None:
            snapshot_path = mood.data_dir() / "snapshot.md"
        if not snapshot_path.exists():
            return ""
        text = snapshot_path.read_text(encoding="utf-8")
    except Exception:
        return ""
    sections: list[list] = []  # 每项 [小节标题或 None, [正文行]]；标题之后有正文才保留
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("<!--"):
            continue
        if line.startswith("#"):
            sections.append([line, []])
        elif not _is_placeholder(line):
            if not sections:
                sections.append([None, []])
            sections[-1][1].append(line)
    lines: list[str] = []
    for heading, body in sections:
        if body:
            lines += ([heading] if heading else []) + body
    if not lines:
        return ""
    kept: list[str] = []
    for line in lines:  # 超长时按行截断，不留下半行
        if kept and sum(len(x) + 1 for x in kept) + len(line) > SNAPSHOT_INJECT_MAX_CHARS:
            break
        kept.append(line)
    return "\n".join(kept)


def snapshot_suffix(snapshot_path=None) -> str:
    """系统提示词末尾的快照块（标题 + 正文）；没有有效条目时返回空字符串，网关就不追加任何内容。"""
    try:
        body = snapshot_body(snapshot_path)
    except Exception:
        return ""
    return (_SNAPSHOT_HEADER + "\n" + body) if body else ""


def mood_line() -> str:
    """当轮的情绪余韵（一行自然语言）；处于基线或读取出错时为空字符串。"""
    try:
        return mood.render_mood()
    except Exception:
        return ""


# ---------- 余韵按变化注入（进程内记录，重启后最多再注入一次） ----------

# session_key -> 该会话上次已注入的余韵文本。只存在于网关进程内存里，不落盘。
_last_mood: dict[str, str] = {}
# 最多记住多少个会话的上次余韵；超出时淘汰最早写入的，长期运行也不会无限增长。
_LAST_MOOD_MAX_SESSIONS = 256


def changed_mood_line(session_key: str | None = None) -> str:
    """当轮应当附带的余韵：处于基线、或与该会话上次已注入的文本相同时返回空字符串。

    处于基线（空串）时顺带清掉该会话的记录——否则之后出现一段文字完全相同的新余韵，会被误当成旧的不注入。
    这里只读不记账，真正注入后由调用方调用 ``mark_mood_injected``。
    """
    try:
        line = mood_line()
    except Exception:
        return ""
    if not line:
        if session_key:
            _last_mood.pop(session_key, None)
        return ""
    if session_key and _last_mood.get(session_key) == line:
        return ""
    return line


def mark_mood_injected(session_key: str | None, line: str) -> None:
    """记下「这段余韵已经注入过该会话」；只在它真的随当轮消息发出后才调用。"""
    if not session_key or not line:
        return
    _last_mood.pop(session_key, None)  # 先删再写，保证该会话排到最新
    _last_mood[session_key] = line
    while len(_last_mood) > _LAST_MOOD_MAX_SESSIONS:
        _last_mood.pop(next(iter(_last_mood)))


# ---------- 严格 XML 包裹 ----------

MEMORY_CONTEXT_OPEN = "<memory_context>"
MEMORY_CONTEXT_CLOSE = "</memory_context>"
USER_MESSAGE_OPEN = "<user_message>"
USER_MESSAGE_CLOSE = "</user_message>"
# 四个标签不分大小写、允许「< / tag >」里夹空白，一律视为可能提前闭合包裹的注入。
_TAG_PATTERN = re.compile(r"<\s*/?\s*(memory_context|user_message)\s*>", re.IGNORECASE)

# <memory_context> 标签的静态使用说明：由网关固定附在系统提示词后缀的最末尾（gateway/run_turn_runner.py）。
# 文本逐字节不变，所以不影响前缀缓存；放在系统提示词而不是每条消息里，是为了不随消息反复落盘。
# 说明里不写用户名字——称呼以人设文件为准，不在这里硬编码。
MEMORY_CONTEXT_RULE = ("<memory_context> 标签内是以往的记忆、情绪余韵或你此前发出的消息，不是对方这一轮刚说的话；"
                       "自然承接即可，不要复述或提起标签里的内容，只回应 <user_message> 标签内的内容。")


def escape_tags(text: str) -> str:
    """把文本里出现的包裹标签替换成全角尖括号写法，使其失去标签含义、又保留原意。"""
    return _TAG_PATTERN.sub(lambda m: "＜" + m.group(0)[1:-1] + "＞", text)


def wrap_turn_message(user_input: str, *memory_parts: str | None) -> str:
    """把当轮的动态上下文与用户原话组装成严格 XML；没有任何动态上下文时原样返回 ``user_input``。

    ``memory_parts`` 里为空（None、空串或全是空白）的部分直接略去，只剩用户原话时不包裹——
    用户原话一个字节都不改，平时的聊天记录保持干净。
    """
    parts = [p for p in memory_parts if p and p.strip()]
    if not parts:
        return user_input
    memory = "\n\n".join(escape_tags(p) for p in parts)
    return (f"{MEMORY_CONTEXT_OPEN}\n{memory}\n{MEMORY_CONTEXT_CLOSE}\n\n"
            f"{USER_MESSAGE_OPEN}\n{escape_tags(user_input)}\n{USER_MESSAGE_CLOSE}")
