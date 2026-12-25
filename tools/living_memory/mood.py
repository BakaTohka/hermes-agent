#!/usr/bin/env python3
"""十香的隐式情绪余韵（设计方案 P0）。

职责：维护一个小状态文件 mood.json，记录「现在的心情、原因、大概还会持续多久」，
让十香隔了几小时说话时语气仍然接得上。纯标准库，不调用模型。

约定：
- 情绪只能取自封闭词表 TONES；强度（intensity）只用于内部判断「还剩多少」，
  渲染给十香看的文字里绝不出现任何数值。
- 自然回落：剩余强度 = intensity × 2^(-间隔小时 / 半衰期)，低于 FADE_THRESHOLD 回到 baseline。
- 事件回落优先于时间回落：set / clear 直接替换或结束当前余韵，旧余韵挪进 recent，不必等衰减。

命令行（供 cron 等外部任务调用；对话中请直接用 memory 工具的 target="mood"）：
    python3 -m tools.living_memory.mood set lonely --reason "他去晚自习了"   # 设置当前情绪
    python3 -m tools.living_memory.mood set upset --half-life 24             # 自定义回落半衰期（小时）
    python3 -m tools.living_memory.mood render                               # 输出一行可注入对话的自然语言；处于基线时输出空
    python3 -m tools.living_memory.mood ease --factor 0.7                    # 说出来了，强度小幅下降
    python3 -m tools.living_memory.mood clear                                # 事情有了结果，直接回到基线
    python3 -m tools.living_memory.mood baseline soft                        # 设置基调
    python3 -m tools.living_memory.mood show                                 # 内部状态，供排查，勿直接发给 Koishi

数据目录默认是 <HERMES_HOME>/workspace/living_memory，可用环境变量 LIVING_MEMORY_DIR 覆盖
（测试时用临时目录）。
"""
from __future__ import annotations

import argparse

# fcntl 是 Unix 独有的；Windows 上没有，write_lock 退化为不加锁（原子替换仍保证内容完整）。
try:
    import fcntl
except ImportError:  # pragma: no cover - 仅 Windows
    fcntl = None
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# 封闭情绪词表：英文键 -> (中文名, 默认回落半衰期小时)。半衰期初值取自设计稿 2.3，待拍板。
TONES = {
    "happy": ("开心", 4.0),
    "warm": ("温暖", 4.0),
    "playful": ("想闹", 3.0),
    "lonely": ("孤单想念", 8.0),
    "anxious": ("担心", 8.0),
    "upset": ("难过、刚吵过", 24.0),
    "calm": ("平静", 4.0),
}
# 平时的基调，变化很慢，是余韵退去后的回落点。
BASELINES = {"soft": "温柔", "playful": "闹腾", "quiet": "安静"}
# 写入时的三档强度；设计稿示例取 0.7，这里作为中档。
STRENGTH_LEVELS = {"high": 0.9, "medium": 0.7, "low": 0.4}
# 剩余强度低于该值即视为情绪退去、回到基调。
FADE_THRESHOLD = 0.2
# recent 列表最多保留多少条旧余韵。
RECENT_MAX = 20


def default_data_dir() -> Path:
    """默认数据目录：<HERMES_HOME>/workspace/living_memory。

    每次调用时才解析（不在导入时算）：一个进程可能同时服务多个 profile，
    HERMES_HOME 会在导入之后切换，算早了就会写到别的 profile 去。
    """
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "workspace" / "living_memory"


# ---------- 时间与文件工具 ----------

def now() -> datetime:
    """当前本地时间（带时区）。测试时不使用本函数，而是显式传入 now。"""
    return datetime.now().astimezone()


def parse_iso(value: str) -> datetime:
    """解析 ISO 时间；无时区的字符串按本地时区处理，避免跨机器时区错乱。"""
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.astimezone()


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def data_dir(override=None) -> Path:
    """数据目录：显式参数 > 环境变量 LIVING_MEMORY_DIR > 默认目录。"""
    return Path(override or os.environ.get("LIVING_MEMORY_DIR") or default_data_dir())


@contextmanager
def write_lock(path: Path):
    """写文件时用 flock 串行化，防止对话收尾与巡检任务同时写入互相覆盖。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


def atomic_write_text(path: Path, text: str) -> None:
    """先写临时文件再替换，保证读到的永远是完整内容。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------- 状态读写 ----------

def default_state() -> dict:
    return {"updated_at": None, "baseline": "soft", "current": None, "recent": []}


def load_mood(path: Path, create: bool = False) -> dict:
    """读取 mood.json；文件不存在时返回默认状态（current=None 表示处于基调）。

    create=True 时把默认状态落盘，方便首次部署时生成数据文件。
    """
    if not path.exists():
        state = default_state()
        if create:
            save_mood(path, state)
        return state
    data = json.loads(path.read_text(encoding="utf-8"))
    # 补齐缺失字段，兼容手工编辑过、字段不全的文件。
    state = default_state()
    state.update({k: v for k, v in data.items() if k in state})
    return state


def save_mood(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(state, ensure_ascii=False, indent=2) + "\n")


def _move_to_recent(state: dict, now_dt: datetime) -> None:
    """把当前余韵挪进 recent；超过上限时丢掉最旧的（只影响历史列表，不影响当前情绪）。"""
    cur = state.get("current")
    if cur:
        state["recent"].append({
            "tone": cur["tone"],
            "reason": cur.get("reason", ""),
            "started_at": cur.get("started_at"),
            "ended_at": iso(now_dt),
        })
        state["recent"] = state["recent"][-RECENT_MAX:]
    state["current"] = None


# ---------- 余韵计算（纯函数，不读写文件） ----------

def remaining_intensity(state: dict, now_dt: datetime | None = None) -> float:
    """按半衰期公式算出当前情绪还剩多少强度；处于基调时为 0。"""
    cur = state.get("current")
    if not cur:
        return 0.0
    now_dt = now_dt or now()
    hours = max(0.0, (now_dt - parse_iso(cur["started_at"])).total_seconds() / 3600.0)
    return cur["intensity"] * 2.0 ** (-hours / max(cur["half_life_hours"], 1e-6))


def settle(state: dict, now_dt: datetime | None = None) -> bool:
    """若余韵已自然退去，则回到基调并归入 recent。返回状态是否发生了变化。"""
    if state.get("current") and remaining_intensity(state, now_dt) < FADE_THRESHOLD:
        _move_to_recent(state, now_dt or now())
        return True
    return False


def set_mood(state: dict, tone: str, reason: str = "", intensity: float = 0.7,
             half_life_hours: float | None = None, now_dt: datetime | None = None) -> dict:
    """设置当前情绪。已有的余韵先挪进 recent（事件回落优先于时间回落）。

    half_life_hours 不填则用该情绪的默认半衰期；显示传入的值必须为正。
    """
    if tone not in TONES:
        raise ValueError(f"未知的情绪 {tone!r}，可选：{' / '.join(TONES)}")
    if not 0.0 < intensity <= 1.0:
        raise ValueError("intensity 必须在 (0, 1] 之间")
    half_life = TONES[tone][1] if half_life_hours is None else float(half_life_hours)
    if half_life <= 0:
        raise ValueError("half_life_hours 必须为正数")
    now_dt = now_dt or now()
    _move_to_recent(state, now_dt)
    state["current"] = {
        "tone": tone,
        "intensity": intensity,
        "reason": reason.strip(),
        "started_at": iso(now_dt),
        "half_life_hours": half_life,
    }
    state["updated_at"] = iso(now_dt)
    return state


def ease(state: dict, factor: float = 0.7, now_dt: datetime | None = None) -> dict:
    """强度小幅下降（例如主动消息已经说出口，说出来就轻一些）。factor 取 (0, 1)。"""
    if not 0.0 < factor < 1.0:
        raise ValueError("factor 必须在 (0, 1) 之间")
    now_dt = now_dt or now()
    if settle(state, now_dt):
        return state
    cur = state.get("current")
    if cur:
        cur["intensity"] *= factor
        if cur["intensity"] < FADE_THRESHOLD:
            _move_to_recent(state, now_dt)
    state["updated_at"] = iso(now_dt)
    return state


def clear(state: dict, now_dt: datetime | None = None) -> dict:
    """事件回落：Koishi 回应了、哄了、事情有了结果，直接结束当前余韵。"""
    _move_to_recent(state, now_dt or now())
    state["updated_at"] = iso((now_dt or now()))
    return state


def set_baseline(state: dict, baseline: str) -> dict:
    if baseline not in BASELINES:
        raise ValueError(f"未知的基调 {baseline!r}，可选：{' / '.join(BASELINES)}")
    state["baseline"] = baseline
    return state


# ---------- 渲染：只输出自然语言，不暴露数值 ----------

# 每种情绪按剩余强度分三档（还很明显 / 还有一点 / 已经快淡了）的说法。
_PHRASES = {
    "happy": ("你现在很开心", "你还带着点开心", "先前那阵开心已经快淡了"),
    "warm": ("你现在心里暖暖的", "你心里还留着一点暖意", "先前那份暖意已经快淡了"),
    "playful": ("你现在特别想闹腾一下", "你还有点想闹", "先前想闹的那股劲儿已经快过去了"),
    "lonely": ("你现在很孤单，一直在想他", "你还有点孤单，有点想他", "先前的孤单已经快淡了"),
    "anxious": ("你现在很担心", "你还有点担心", "先前的担心已经快淡了"),
    "upset": ("你现在还很难过", "你心里还有点闷闷的", "先前的难过已经快淡了"),
    "calm": ("你现在心情很平静", "你现在心情挺平静", "你现在心情已归于平静"),
}
# 给十香自己的提示：余韵只影响语气，不必刻意提起。
_GUIDANCE = {
    "upset": "不用主动提，但如果他问起，别装作没事。",
    "lonely": "不用主动提，顺着当下的话说就好。",
    "anxious": "不用主动提，但如果他问起，就照实说。",
    "happy": "让语气自然带着这一点就好，不用刻意说起。",
    "warm": "让语气自然带着这一点就好，不用刻意说起。",
    "playful": "让语气自然带着这一点就好，不用刻意说起。",
    "calm": "",
}


def _strength_band(remaining: float) -> int:
    if remaining >= 0.6:
        return 0
    return 1 if remaining >= 0.35 else 2


def _since_prefix(started_at: str | None, now_dt: datetime) -> str:
    """跨天的余韵点明「从什么时候起」，让下午的她知道这是几小时前的事。"""
    if not started_at:
        return ""
    days = (now_dt.date() - parse_iso(started_at).date()).days
    if days <= 0:
        return ""
    if days == 1:
        return "从昨天起，"
    if days == 2:
        return "从前天起，"
    return f"从{days}天前起，"


def render_line(state: dict, now_dt: datetime | None = None) -> str:
    """把余韵渲染成一行中文；处于基调或已自然退去时返回空字符串（不注入任何内容）。"""
    cur = state.get("current")
    if not cur:
        return ""
    now_dt = now_dt or now()
    remaining = remaining_intensity(state, now_dt)
    if remaining < FADE_THRESHOLD:
        return ""
    tone = cur["tone"]
    phrase = _PHRASES[tone][_strength_band(remaining)]
    parts = [f"[余韵] {_since_prefix(cur.get('started_at'), now_dt)}{phrase}"]
    reason = cur.get("reason", "").rstrip("。！!？? ")
    if reason:
        parts[0] += "，" + f"因为{reason}。"
    else:
        parts[-1] += "。"
    if _GUIDANCE[tone]:
        parts.append(_GUIDANCE[tone])
    return "".join(parts)


def render_mood(data_dir_override=None, now_dt: datetime | None = None) -> str:
    """读取当前余韵并渲染成一行自然语言，供网关每轮注入对话；处于基线时返回空字符串。

    只读、不写盘：对话路径上的注入绝不修改 mood.json（回落结算留给 set / ease 等写入操作）。
    文件缺失、损坏或任何读取异常都返回空字符串——注入是锦上添花，绝不能影响正常聊天。
    """
    try:
        state = load_mood(data_dir(data_dir_override) / "mood.json")
        return render_line(state, now_dt)
    except Exception:
        return ""


# ---------- 命令行 ----------

def _load_for_write(path: Path) -> dict:
    state = load_mood(path)
    # 读的时候顺手结算：已退去的余韵归入 recent，避免「早就过去了」的状态一直挂着。
    settle(state)
    return state


def main(argv=None, data_dir_override=None) -> int:
    parser = argparse.ArgumentParser(description="十香的隐式情绪余韵")
    sub = parser.add_subparsers(dest="command", required=True)

    p_set = sub.add_parser("set", help="设置当前情绪")
    p_set.add_argument("tone", choices=sorted(TONES))
    p_set.add_argument("--reason", default="", help="一句话原因，用十香自己的口吻")
    p_set.add_argument("--strength", choices=sorted(STRENGTH_LEVELS), default="medium")
    p_set.add_argument("--half-life", type=float, default=None, help="回落半衰期（小时），默认按情绪类型")

    sub.add_parser("show", help="查看内部状态（勿直接发给 Koishi）")
    sub.add_parser("render", help="输出一行可注入对话的余韵文字")
    p_ease = sub.add_parser("ease", help="说出口了，强度小幅下降")
    p_ease.add_argument("--factor", type=float, default=0.7)
    sub.add_parser("clear", help="事情有了结果，直接回到基调")
    p_base = sub.add_parser("baseline", help="设置平时的基调")
    p_base.add_argument("name", choices=sorted(BASELINES))

    args = parser.parse_args(argv)
    path = data_dir(data_dir_override) / "mood.json"

    try:
        if args.command == "show":
            state = load_mood(path, create=True)
            print(_describe(state))
            return 0
        if args.command == "render":
            print(render_line(_load_for_write(path)))
            return 0

        with write_lock(path.with_name("mood.lock")):
            state = _load_for_write(path)
            if args.command == "set":
                set_mood(state, args.tone, args.reason, STRENGTH_LEVELS[args.strength], args.half_life)
                print(f"已设为 {TONES[args.tone][0]}")
            elif args.command == "ease":
                ease(state, args.factor)
                cur = state.get("current")
                print(f"强度已下调；当前仍是 {TONES[cur['tone']][0]}" if cur else "已回到基调")
            elif args.command == "clear":
                clear(state)
                print("已回到基调")
            elif args.command == "baseline":
                set_baseline(state, args.name)
                print(f"基调已设为 {BASELINES[args.name]}")
            state["updated_at"] = iso(now())
            save_mood(path, state)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


def _describe(state: dict) -> str:
    """内部状态的可读描述，仅供排查；其中包含数值，禁止原样发给 Koishi。"""
    lines = ["余韵内部状态（含数值，勿直接发给 Koishi）",
             f"基调：{state.get('baseline')}"]
    cur = state.get("current")
    if cur:
        lines.append(
            f"当前：{cur['tone']}（{TONES.get(cur['tone'], ('?', 0))[0]}）｜剩余强度 {remaining_intensity(state):.2f}"
            f"｜半衰期 {cur['half_life_hours']}h｜始于 {cur['started_at']}")
        if cur.get("reason"):
            lines.append(f"原因：{cur['reason']}")
    else:
        lines.append("当前：处于基调")
    if state.get("recent"):
        tail = "；".join(f"{r.get('tone')}@{r.get('ended_at')}" for r in state["recent"][-5:])
        lines.append(f"最近：{tail}")
    return "\n".join(lines)


if __name__ == "__main__":
    # 按路径直接运行脚本时，把仓库根目录加进 import 路径，default_data_dir 才能导入 hermes_constants。
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
