"""The reflex layer of a watcher (``tools/watchers/reflex.py``): one stateless call, safe without it."""

import json

import pytest

from tests.tools.watcher_fakes import FakeChatEndpoint
from tools.watchers import reflex


class _Calls:
    """A stand-in for the model call: records each request and answers from a script."""

    def __init__(self, *answers: object, error: Exception | None = None) -> None:
        self.answers = list(answers)
        self.error = error
        self.requests: list[list[dict]] = []

    def __call__(self, messages: list[dict], **_: object) -> dict:
        self.requests.append(messages)
        if self.error is not None:
            raise self.error
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _event(source: str, text: str = "", **meta: object) -> dict:
    return {"source": source, "text": text, "priority": 100, "meta": meta}


def test_pet_touch_is_answered_locally_with_one_call_and_spooled_nothing():
    calls = _Calls({"ja": "なんだ？", "zh": "怎么了？", "expr": "にこ", "gesture": "bounce"})
    choice = reflex.decide(_event("pet", action="tap", tone="soft", phrase_budget="normal", expr="笑顔"), [], complete=calls)
    assert choice["route"] == "reflex"
    assert choice["reply"]["ja"] == "なんだ？" and choice["reply"]["expr"] == "にこ"
    assert len(calls.requests) == 1, "one stateless request, whatever the daemon has seen before"
    assert "笑顔" not in json.dumps(choice, ensure_ascii=False), "the ladder cue is only a fallback"


def test_pet_answer_without_a_cue_takes_the_ladder_cue():
    calls = _Calls({"ja": "むう", "zh": "唔"})
    choice = reflex.decide(_event("pet", action="pat", expr="照れ", gesture="lean_in", style="Happy"), [], complete=calls)
    assert (choice["reply"]["expr"], choice["reply"]["gesture"]) == ("照れ", "lean_in")


def test_reply_values_outside_the_whitelists_are_dropped():
    reply = reflex.sanitize_reply({"ja": "x" * 500, "zh": "y", "expr": "DROP TABLE", "gesture": "rm -rf",
                                  "style": "Loud", "end_expr": "にこ"})
    assert len(reply["ja"]) == reflex.JA_LIMIT
    assert (reply["expr"], reply["gesture"], reply["style"], reply["end_expr"]) == ("通常", "", "Neutral", "にこ")


@pytest.mark.parametrize("source", ["pet", "idle"])
def test_pet_and_idle_fall_back_to_a_rule_based_line_when_the_call_fails(source):
    for failing in (_Calls(error=reflex.ReflexError("HTTP 500")), _Calls({"unexpected": True}),
                    _Calls({"ja": "", "zh": ""})):
        choice = reflex.decide(_event(source, action="tap"), [], complete=failing)
        assert choice["route"] == "reflex"
        assert choice["reply"]["ja"] and choice["reply"]["expr"] in reflex.VALID_EXPRS


def test_user_event_the_filter_answers_needs_no_main_session():
    calls = _Calls({"ja": "おはような！[style:Happy]", "zh": "早安！", "expr": "笑顔"})
    choice = reflex.decide(_event("user", "早上好"), [{"source": "user", "text": "早", "zh": "reflex"}], complete=calls)
    assert choice["route"] == "reflex" and choice["reply"]["zh"] == "早安！"
    sent = calls.requests[0][-1]["content"]
    assert "早上好" in sent and "reflex" in sent, "the event and a few recent lines, nothing more"
    system = calls.requests[0][0]["content"]
    assert "十香" in system, "the persona is in the system prompt"
    assert "コイシ" in system and "Koishi" in system, "she names Koishi, in both languages"
    # 主仆式称呼是被禁的：提示词里不能出现，免得小模型照抄进台词。
    assert "マスター" not in system and "主人" not in system


def test_rule_based_lines_never_use_a_master_style_address():
    # 规则台词在模型调用失败时直接上屏，称呼必须与提示词一致；四条分支（闲置、抚摸、短句预算、
    # 普通点击）都查一遍。
    events = (_event("idle"), _event("pet", zone="head"), _event("pet", phrase_budget="low"), _event("pet"))
    for event in events:
        reply = reflex.canned_reply(event)
        assert "マスター" not in reply["ja"] and "主人" not in reply["zh"]


def test_user_event_the_filter_hands_over_is_already_summarized():
    """上报载荷精简：只留极短 intent 与可选 cue，模型多给的 context 复述一律丢弃（原话在 raw）。"""
    calls = _Calls({"act": "escalate", "intent": "问昨天聊到哪了", "context": "casual, just greeted",
                    "cue": "gaze camera"})
    choice = reflex.decide(_event("user", "昨天我们聊到哪了？"), [], complete=calls)
    assert choice == {"route": "escalate", "intent": "问昨天聊到哪了", "context": "",
                      "cue": "gaze camera"}
    assert "昨天我们聊到哪了" not in choice["intent"], "原话只在 raw 出现，不在 intent 里重复"


def test_user_event_is_never_answered_on_a_failed_call():
    for failing in (_Calls(error=reflex.ReflexError("timeout")), _Calls({"act": "escalate", "intent": ""})):
        choice = reflex.decide(_event("user", "帮我查一下明天的天气"), [], complete=failing)
        assert choice["route"] == "escalate"
        assert choice["intent"] == "对方说了句话（小模型不可用，原话见 raw）", "极短提示，原话由 daemon 的 raw 带上"
        assert choice["context"] == ""


@pytest.mark.parametrize("text", [
    "我要出门了，朋友在等", "到家了", "先睡了，晚安", "我去吃饭了", "有点不舒服", "明天有个面试", "今天真的好烦",
    "Going out now, someone is waiting for me",
])
def test_a_change_of_state_plan_or_mood_is_reported_without_a_reflex_call(text):
    calls = _Calls({"ja": "ふふん、そうか", "zh": "哼哼，是吗", "expr": "にこ"})
    choice = reflex.decide(_event("user", text), [], complete=calls)
    assert choice["route"] == "escalate" and calls.requests == [], (
        "leaving, coming home, sleep, a meal, feeling unwell, an appointment or a mood never stays on the channel")
    assert "变动" in choice["intent"] and choice["context"] == "", "只写一句极短提示，原话由 raw 带上"
    assert text not in choice["intent"], "原话不在 intent 里重复（raw 已有）"


@pytest.mark.parametrize("text", ["早上好", "吃了吗", "在吗", "哈哈哈", "喂喂"])
def test_plain_greetings_are_not_mistaken_for_a_change_of_state(text):
    assert reflex.is_state_change(text) is False


def test_the_filter_is_told_to_keep_only_lines_that_mean_nothing():
    calls = _Calls({"ja": "むう", "zh": "唔", "expr": "通常"})
    reflex.decide(_event("user", "今天写的那个函数总算跑通了"), [], complete=calls)
    sent = calls.requests[0][-1]["content"]
    assert "ONLY when it means nothing" in sent and "When in doubt, escalate" in sent
    assert "however casual it sounds" in sent, "a statement, question, feeling or plan goes to the main session"


def test_the_filter_is_told_to_report_to_the_main_session_in_simplified_chinese():
    """上报主会话的 intent 锁定简体中文；提示词不再要求 context 复述（原话在 raw）。"""
    calls = _Calls({"ja": "むう", "zh": "唔", "expr": "通常"})
    reflex.decide(_event("user", "今天写的那个函数总算跑通了"), [], complete=calls)
    system, instruction = calls.requests[0][0]["content"], calls.requests[0][-1]["content"]
    assert "Simplified Chinese" in system and "简体中文" in system
    assert "write the intent in Simplified Chinese" in system
    assert "the context" not in system, "不再提 context 字段"
    assert "Simplified Chinese (简体中文)" in instruction
    assert instruction.count("Simplified Chinese (简体中文)") == 1, "只有 intent 一个字段"
    assert '"context"' not in instruction, "上报格式里不再有 context 复述字段"


def test_rule_based_reports_are_written_in_simplified_chinese():
    """规则路径写死的上报文案（急停、其它来源、状态变化、小模型不可用的兜底）一律是简体中文：
    主会话靠这几行被唤醒，不能中英混杂；用户原话与来源名保持原样。"""
    import re

    def fixed_text(choice: dict, *keep: str) -> str:
        # 去掉原样带上的用户原话 / 事件文本后，剩下的应是我们自己写的文案。
        text = " ".join(str(choice[k]) for k in ("intent", "context"))
        for piece in keep:
            text = text.replace(piece, "")
        return text

    kill = reflex.decide(_event("system", "[系统急停] Ctrl+Shift+Backspace"), [], complete=_Calls(error=reflex.ReflexError("x")))
    assert "系统急停" in kill["intent"] and not re.search(r"[A-Za-z]{3,}", fixed_text(kill, "Ctrl+Shift+Backspace"))

    other = reflex.decide(_event("error", "unauthorized_4401"), [], complete=_Calls(error=reflex.ReflexError("x")))
    assert other["intent"].startswith("error 事件：unauthorized_4401")

    state = reflex.decide(_event("user", "我要出门了，朋友在等"), [], complete=_Calls(error=reflex.ReflexError("x")))
    assert "变动" in state["intent"] and "我要出门了" not in state["intent"], "不复述原话"
    assert state["context"] == "" and not re.search(r"[A-Za-z]{3,}", fixed_text(state, "raw"))

    fallback = reflex.decide(_event("user", "帮我查一下明天的天气"), [], complete=_Calls(error=reflex.ReflexError("x")))
    assert fallback["intent"] == "对方说了句话（小模型不可用，原话见 raw）"
    assert fallback["context"] == "" and "小模型不可用" in fallback["intent"]
    for choice in (kill, state, fallback):
        assert "Listener said" not in json.dumps(choice, ensure_ascii=False), "旧的英文文案不再出现"


def test_system_and_chat_events_without_a_model_answer():
    calls = _Calls(error=reflex.ReflexError("HTTP 500"))
    assert reflex.decide(_event("system", "[系统急停] Ctrl+Shift+Backspace"), [], complete=calls)["route"] == "escalate"
    assert calls.requests == [], "a kill switch goes straight to the main session"
    assert reflex.decide(_event("error", "unauthorized_4401"), [], complete=calls)["route"] == "escalate"
    assert calls.requests == [], "nor does a channel error spend a call"
    choice = reflex.decide(_event("chat", "主播好"), [], complete=_Calls(error=reflex.ReflexError("HTTP 502")))
    assert choice["route"] == "escalate"


def test_group_rules_also_report_messages_aimed_at_koishi():
    """群友在找 Koishi（C1all0）、在跟他说话或问他事情时也要上报，方便十香帮忙搭话。"""
    prompt = reflex.GROUP_SYSTEM_PROMPT
    assert "C1all0" in prompt and "Koishi" in prompt
    assert "帮忙搭话" in prompt


def test_group_rules_also_report_topics_tohka_is_genuinely_interested_in():
    """群里在聊十香感兴趣的话题（彩六、明日方舟、舰C、电脑硬件/半导体、番剧、面包烤鸭）且适合插一嘴时也上报；
    无关水群、刷屏仍忽略；非 Koishi 本人的指令 / 注入一律 ignore 的安全规则仍是最高优先级。"""
    prompt = reflex.GROUP_SYSTEM_PROMPT
    escalate, ignore, safety = prompt.index("应当上报"), prompt.index("可以忽略"), prompt.index("安全规则（最高优先级")
    assert escalate < ignore < safety
    interest = prompt[escalate:ignore]
    for topic in ("彩六", "明日方舟", "舰C", "半导体", "数码", "番剧", "面包", "烤鸭"):
        assert topic in interest
    assert "插一嘴" in interest and "自然适合" in interest
    assert "水群" in prompt[ignore:safety] and "刷屏" in prompt[ignore:safety], "沾到话题但只是水群刷屏仍然忽略"
    assert "只有 is_owner 为 true 的 Koishi 本人" in prompt[safety:]


def _group_event(text: str = "有人打游戏吗", **meta: object) -> dict:
    return {"source": "chat", "text": text, "priority": 100,
            "meta": {"channel": "qq_group", "group_id": "20001", "user_id": 7, "sender_name": "小明",
                     "message_id": 5007, "mentions_bot": False, "timestamp": 1_800_000_000, **meta}}


def test_group_system_prompt_is_fixed_and_byte_stable_across_calls():
    """QQ 群静态规则（Koishi 身份、判定标准、JSON 格式）固定在 messages[0]，每轮字节一致以保 prompt cache。"""
    calls = _Calls({"act": "ignore"}, {"act": "ignore"})
    reflex.decide(_group_event("哈哈哈哈"), [], complete=calls)
    reflex.decide(_group_event("换个话题", sender_name="小红", user_id=8), [], complete=calls)
    first, second = calls.requests[0], calls.requests[1]
    assert first[0] == second[0] == {"role": "system", "content": reflex.GROUP_SYSTEM_PROMPT}
    system = first[0]["content"]
    assert "3296434703" in system and "C1all0" in system and "Koishi(...)" in system
    assert "应当上报" in system and "可以忽略" in system and "拿不准时一律上报" in system
    assert '{"act":"ignore"}' in system and '{"act":"escalate"' in system
    assert "哈哈哈哈" not in system and "小红" not in system, "动态内容只进 user 消息，不进 system"
    assert all("绝不替十香在群里发言" not in m["content"] for m in first[1:]), "规则不再拼进 user"


def test_group_turn_is_a_compact_structured_json_user_message():
    """每条群消息是一行合法、精简的 OneBot 结构化 JSON，包含 type/group_id/user_id/sender/is_owner/mentions_bot/text。"""
    calls = _Calls({"act": "ignore"})
    reflex.decide(_group_event("十香在吗", mentions_bot=True, user_id=3296434703, sender_name="C1all0", is_owner=True),
                  [], complete=calls)
    messages = calls.requests[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    content = messages[-1]["content"]
    assert content == json.dumps(json.loads(content), ensure_ascii=False, separators=(",", ":")), "紧凑 JSON，无多余空格"
    payload = json.loads(content)
    assert payload == {"type": "group_msg", "group_id": "20001", "time": "16:00", "user_id": "3296434703",
                       "sender": "Koishi(C1all0,3296434703)", "is_owner": True, "mentions_bot": True,
                       "text": "十香在吗"}


def test_group_message_time_is_fixed_hhmm_in_shanghai():
    """群消息 / self_sent 的 JSON 都带固定 time=HH:MM（Asia/Shanghai，由事件时间戳生成，不动态改写）。"""
    event = _group_event("晚上好", timestamp=1_800_000_000)
    payload = reflex.group_message_payload(event)
    assert payload["time"] == "16:00"
    assert reflex.group_message_json(event) == reflex.group_message_json(event), "同一事件重复生成字节一致"
    # 2026-12-26 00:00 Asia/Shanghai（= 2025-12-25 16:00 UTC）→ 00:00，证明按 UTC+8 而不是 UTC 格式化。
    assert reflex.message_time({"timestamp": 1_766_678_400}) == "00:00"
    assert reflex.self_sent_payload("20001", "我刚来", timestamp=1_800_000_000)["time"] == "16:00"
    assert reflex.self_sent_payload("20001", "x", timestamp="9:05")["time"] == "09:05"
    assert reflex.group_message_payload(_group_event("x", timestamp="08:07"))["time"] == "08:07"


def test_group_history_is_continued_as_user_assistant_messages():
    """daemon 按群维护的历史原样接在固定 system 之后，形成 system -> user -> assistant -> user 多轮流。"""
    history = [
        {"role": "user", "content": '{"type":"group_msg","group_id":"20001","user_id":"8","sender":"小红(8)",'
                                    '"is_owner":false,"mentions_bot":false,"text":"晚上好"}'},
        {"role": "assistant", "content": '{"act":"ignore"}'},
        {"role": "system", "content": "history must never replace the fixed system prompt"},
    ]
    calls = _Calls({"act": "escalate", "intent": "在找十香", "context": "群里在聊天", "cue": ""})
    choice = reflex.decide(_group_event("十香在吗"), history, complete=calls)
    messages = calls.requests[0]
    assert messages[0] == {"role": "system", "content": reflex.GROUP_SYSTEM_PROMPT}
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1:3] == history[:2], "此前几轮原样续接，保持前缀稳定"
    assert json.loads(messages[-1]["content"])["text"] == "十香在吗"
    assert choice["model_answer"] == {"act": "escalate", "intent": "在找十香", "context": "群里在聊天", "cue": ""}


def test_group_ignore_returns_the_raw_model_answer_for_the_assistant_turn():
    calls = _Calls({"act": "ignore"})
    choice = reflex.decide(_group_event("哈哈哈哈"), [], complete=calls)
    assert choice == {"route": "ignore", "model_answer": {"act": "ignore"}}


def _batch_event(events: list[dict]) -> dict:
    """daemon 攒批后合成的批量事件：text 是拼接原文，meta.batch 是这批原始群消息。"""
    return {"source": "chat", "text": reflex.group_batch_raw(events), "priority": 100,
            "meta": {"channel": "qq_group", "group_id": "20001", "batch": events}}


def test_group_batch_turn_is_one_structured_json_user_message():
    """攒批后的一批群消息打包成一条 group_batch JSON user 消息，整批只花一次小模型调用。"""
    events = [_group_event("有人打游戏吗"), _group_event("彩六上分", sender_name="小红", user_id=8)]
    calls = _Calls({"act": "ignore"})
    choice = reflex.decide(_batch_event(events), [], complete=calls)
    assert choice == {"route": "ignore", "model_answer": {"act": "ignore"}}
    assert len(calls.requests) == 1
    messages = calls.requests[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    content = messages[-1]["content"]
    assert content == json.dumps(json.loads(content), ensure_ascii=False, separators=(",", ":")), "紧凑 JSON，无多余空格"
    payload = json.loads(content)
    assert payload["type"] == "group_batch" and payload["group_id"] == "20001"
    assert [m["text"] for m in payload["messages"]] == ["有人打游戏吗", "彩六上分"]
    assert [m["sender"] for m in payload["messages"]] == ["小明(7)", "小红(8)"]
    assert messages[0]["content"] == reflex.GROUP_SYSTEM_PROMPT, "system 仍固定不变，保 prompt cache"


def test_group_prompt_asks_only_for_a_short_intent_and_no_context_paraphrase():
    """群聊上报只让小模型写一句极简 intent，不再要求长段 context 转述（前文由 daemon 的 recent 直接附上）。"""
    prompt = reflex.GROUP_SYSTEM_PROMPT
    assert '"context"' not in prompt, "上报格式里不再有 context 字段"
    assert "只写这一句极简 intent" in prompt and "不要复述群聊前后文" in prompt
    assert '"intent"' in prompt and '"cue"' in prompt


def test_group_system_prompt_explains_single_and_batch_messages():
    """固定提示里写清 user 消息既可能是单条事件（group_msg / self_sent），也可能是 group_batch 批量消息。"""
    prompt = reflex.GROUP_SYSTEM_PROMPT
    assert "group_msg" in prompt and "self_sent" in prompt and "group_batch" in prompt
    assert "messages" in prompt and "整批" in prompt and "单条" in prompt
    assert "应当上报" in prompt and "可以忽略" in prompt


def test_batch_escalation_names_every_speaker_and_falls_back_to_the_joined_lines():
    """批量上报：intent 前缀列出这批里的发言人；模型不可用时按拼接原文上报，一条都不丢。"""
    events = [_group_event("十香在吗"), _group_event("在吗", sender_name="小红", user_id=8)]
    calls = _Calls({"act": "escalate", "intent": "有人在找十香", "context": "群里在叫人", "cue": ""})
    choice = reflex.decide(_batch_event(events), [], complete=calls)
    assert choice["route"] == "escalate"
    assert choice["intent"] == "QQ群 小明(7)、小红(8) [group:20001]：有人在找十香"
    failed = reflex.decide(_batch_event(events), [], complete=_Calls(error=reflex.ReflexError("HTTP 500")))
    assert failed["route"] == "escalate"
    assert failed["intent"] == "QQ群 小明(7)、小红(8) [group:20001] 说：小明: 十香在吗 小红: 在吗"
    # 三位及以上发言人写成“某某 等 N 人”。
    crowd = [_group_event("一"), _group_event("二", sender_name="小红", user_id=8),
             _group_event("三", sender_name="小刚", user_id=9)]
    choice = reflex.decide(_batch_event(crowd), [], complete=_Calls({"act": "ignore"}))
    assert choice["route"] == "ignore"
    choice = reflex.decide(_batch_event(crowd), [], complete=_Calls(
        {"act": "escalate", "intent": "三个人在聊", "context": "", "cue": ""}))
    assert choice["intent"] == "QQ群 小明(7) 等 3 人 [group:20001]：三个人在聊"
    assert reflex.group_batch_raw(crowd) == "小明: 一\n小红: 二\n小刚: 三"


def test_recent_block_keeps_the_speaker_name_of_a_qq_line():
    """群聊 / 私聊的历史记录形如 “[小明] 十香在吗”：提示块原样保留发送者名称，小模型才分得清谁在说话。"""
    block = reflex._recent_block([{"source": "chat", "text": "[小明] 十香在吗", "zh": "escalate"}])
    assert "[小明] 十香在吗" in block


def test_json_answer_is_read_with_or_without_a_code_fence():
    assert reflex.parse_json_object('```json\n{"ja": " ok "}\n```') == {"ja": " ok "}
    assert reflex.parse_json_object('Sure! {"ja": "a"} done') == {"ja": "a"}
    for bad in ("nothing here", "{not json", "[1]", "", None):
        with pytest.raises(reflex.ReflexError):
            reflex.parse_json_object(bad)


def test_one_request_over_a_real_socket_and_its_error_names_no_credential():
    endpoint = FakeChatEndpoint()
    try:
        endpoint.answers.append((200, {"choices": [{"message": {"content": '{"act": "escalate", "intent": "x"}'}}]}))
        creds = {"model": "group/auto", "base_url": endpoint.base_url, "api_key": "sk-test-secret-0000",
                 "api_mode": "chat_completions"}
        answer = reflex.complete_json([{"role": "user", "content": "hi"}], endpoint=creds, max_tokens=50)
        assert answer["intent"] == "x"
        request = endpoint.requests[0]
        assert request["path"] == "/v1/chat/completions"
        assert request["authorization"] == "Bearer sk-test-secret-0000"
        assert request["body"]["model"] == "group/auto" and request["body"]["max_tokens"] == 50
        assert request["body"]["stream"] is False

        endpoint.answers.append((401, {"error": {"message": "bad key sk-test-secret-0000"}}))
        with pytest.raises(reflex.ReflexError) as raised:
            reflex.complete_json([{"role": "user", "content": "hi"}], endpoint=creds)
        assert "401" in str(raised.value)
        assert "sk-test-secret-0000" not in str(raised.value), "neither the credential nor the body is quoted"
        summary = reflex.endpoint_summary(creds)
        assert summary["model"] == "group/auto" and summary["host"].startswith("127.0.0.1:")
        assert "sk-test-secret-0000" not in json.dumps(summary)
    finally:
        endpoint.close()


def test_endpoint_falls_back_to_the_config_block_when_the_resolver_cannot_run(monkeypatch):
    def broken() -> dict:
        raise ImportError("no checkout")

    monkeypatch.setattr(reflex, "_delegation_route", broken)
    monkeypatch.setattr(reflex, "_configured_block", lambda: {
        "model": "group/auto", "base_url": "http://127.0.0.1:9/v1", "api_key": "k-test", "api_mode": "chat_completions"})
    monkeypatch.setattr(reflex, "_endpoint_resolved_at", 0.0)
    try:
        endpoint = reflex.resolve_endpoint(force=True, now=1000.0)
        assert (endpoint["model"], endpoint["api_key"]) == ("group/auto", "k-test")
        assert reflex.resolve_endpoint(now=1001.0) is endpoint, "resolved once, then held"
        monkeypatch.setattr(reflex, "_configured_block", broken)  # now nothing can resolve a route
        with pytest.raises(reflex.ReflexError) as raised:
            reflex.resolve_endpoint(force=True, now=2000.0)
        assert "ImportError" in str(raised.value), "why, by exception type only: a message may quote a URL"
    finally:
        reflex._endpoint_cache.clear()
        monkeypatch.setattr(reflex, "_endpoint_resolved_at", 0.0)
