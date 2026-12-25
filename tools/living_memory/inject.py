"""living memory 的每轮自动注入：情绪余韵一行 + 每日记忆快照。

【设计要点：不破坏提示词缓存】两个部分按「变化频率」放在不同位置：
- ``snapshot_suffix``（每日快照）：一天只变一次，放在系统提示词的最末尾（网关的 ephemeral 后缀）。
  当天之内这段文本逐字节不变，所有对话的前缀保持一致；快照只在夜间重新生成，那时缓存本来就凉了。
  放在这里而不放进每轮消息，是为了不让同一份快照在会话记录里反复堆积。
- ``mood_line``（情绪余韵）：随时会变，所以只放进「当轮」发给模型的消息（与主动消息记录附加块
  同一位置），绝不写进系统提示词——否则每一轮情绪衰减都会让整个前缀缓存失效。
- 任何读取异常都静默降级为空字符串：注入是锦上添花，绝不能影响正常聊天。
"""

from __future__ import annotations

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
