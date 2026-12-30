#!/usr/bin/env python3
"""十香的睡眠期记忆固化（Letta 式 Sleep-Time Compute，P2）。

职责：每天夜里在 ``maintain`` 之后、``snapshot`` 之前做一次低成本的离线反思整合：
1. 读取最近 1–3 天的日记（``<HERMES_HOME>/workspace/diary/YYYY-MM-DD.md``，存在才读）
   和当前活跃的 decay 记忆（``memory.jsonl`` 中未归档条目）；
2. 通过 OpenAI 兼容小模型接口（复用 ``tools.watchers.reflex`` 的 endpoint 解析，
   默认 ``group/auto``）提炼 1–3 条高层次理解 / 模式 / 情感脉络（写入 decay 层，
   带 ``sleep-consolidation`` 标签并去重），并给出可归档的重复 / 琐碎旧条目 ID；
3. 生成 3–5 句十香第一人称的睡前沉淀笔记，落盘到
   ``<数据目录>/reflections/YYYY-MM-DD.md``；
4. 新写入的沉淀会被 ``weighted_memory.build_snapshot`` 以最多 3 行的紧凑小节带进
   每日快照，让十香第二天醒来自然带着整合后的理解。

安全边界：
- 绝不改写 ``SOUL.md`` / ``MEMORY.md`` / ``USER.md``，也绝不碰 Core 层（core.md）；
- 输出统一过滤密钥、凭据、密码、病名 / 病历等敏感内容；
- ``merge_ids`` 只归档（写 archived_at）不删除，且只接受当前活跃的 decay 条目；
- 网络 / 模型 / JSON 解析失败时静默降级，仅写 ``consolidate.log``（只记异常类型，不记内容），
  返回 ``ok=False``，不抛出异常，绝不阻断后续的 ``snapshot`` 刷新；
- ``--dry-run`` 与可注入的 ``llm`` 客户端方便离线测试。

数据流：diary + active decay entries -> prompt -> JSON {insights, merge_ids, reflection}
        -> decay add（去重）/ archive_many / reflections/*.md。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import timedelta
from pathlib import Path

try:  # 作为包导入或作为脚本直接运行都可以
    from . import mood as _mood
    from .weighted_memory import DECAY, MemoryStore, layer_of
except ImportError:  # pragma: no cover
    import mood as _mood
    from weighted_memory import DECAY, MemoryStore, layer_of

# ---------- 可调参数 ----------

CONSOLIDATION_TAG = "sleep-consolidation"
# 写入的洞察只允许这两类，其它值一律回落到 fact。
INSIGHT_KINDS = ("fact", "episode")
MAX_INSIGHTS = 3
MAX_MERGE_IDS = 10
MAX_INSIGHT_CHARS = 200
MAX_REFLECTION_SENTENCES = 5
MAX_REFLECTION_CHARS = 500
# 送进模型的输入上限，控制离线调用的 token 成本。
MAX_DIARY_CHARS = 3000
MAX_DIARY_TOTAL_CHARS = 7000
MAX_ENTRY_CHARS = 240
MAX_ENTRIES = 60
REQUEST_TIMEOUT_S = 60.0
MAX_RESPONSE_BYTES = 200_000
MAX_OUTPUT_TOKENS = 900

# 敏感内容过滤：密钥 / 凭据 / 密码类，以及病名 / 病历类。
# 命中的洞察整条丢弃，命中的反思句子单独删掉，宁缺毋滥。
SECRET_RE = re.compile(
    r"(api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd|bearer\s+\S+"
    r"|sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|密钥|令牌|密码|凭据)",
    re.IGNORECASE)
HEALTH_RE = re.compile(
    r"(病历|病史|诊断|确诊|处方|住院|手术|癌|肿瘤|白血病|艾滋|梅毒|乙肝|丙肝|结核|肺炎"
    r"|抑郁|焦虑症|双相|精神分裂|糖尿病|高血压|心脏病|尿毒症|结石|骨折|发烧|感冒|新冠)")

# 固定的系统提示词：字节稳定、简体中文、严格 JSON 输出。
SYSTEM_PROMPT = """你是十香（夜刀神十香）的睡眠期记忆整理模块，在深夜替她安静地回看最近几天。
你只输出一个 JSON 对象，不要任何解释或 Markdown 代码围栏，格式严格如下：
{"insights":[{"text":"...","kind":"fact"}],"merge_ids":["m-..."],"reflection":"..."}

规则：
1. insights 提炼 1–3 条高层次的理解、模式或情感脉络，不要复述流水账；kind 只能是 "fact" 或 "episode"。
2. merge_ids 只能从【现有记忆】给出的 id 里选，列出可归档的重复、过时或琐碎旧条目；没有就给 []。
3. reflection 写 3–5 句十香第一人称的简短睡前沉淀笔记，口吻自然、温柔、直接，像写给自己看的夜记。
4. 严禁写出任何密钥、令牌、密码、账号凭据、病名、病历诊断或露骨性描写；涉及隐私就只写模糊的感受。
5. 所有内容用简体中文；只依据输入材料，不要编造没有发生的事。"""


class ConsolidateError(Exception):
    """固化流程中可预期的失败（端点不可用、模型返回无法解析等）。"""


# ---------- 输入收集 ----------

def _diary_dir(override=None) -> Path:
    """日记目录：显式参数 > 当前 profile 的 <HERMES_HOME>/workspace/diary。"""
    if override:
        return Path(override)
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "workspace" / "diary"


def load_diaries(diary_dir: Path, now_dt, days: int = 3):
    """读取最近 days 天（含今天）的日记，返回 [(日期字符串, 内容)]；缺失的文件直接跳过。

    每篇截断到 MAX_DIARY_CHARS，总量截断到 MAX_DIARY_TOTAL_CHARS，避免日记越写越长把 token 撑爆。
    """
    days = max(1, min(3, int(days)))
    result = []
    used = 0
    for offset in range(days - 1, -1, -1):  # 从旧到新，让模型按时间顺序阅读
        day = (now_dt.date() - timedelta(days=offset)).isoformat()
        path = diary_dir / f"{day}.md"
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not text:
            continue
        remaining = MAX_DIARY_TOTAL_CHARS - used
        if remaining <= 0:
            break
        snippet = text[:min(MAX_DIARY_CHARS, remaining)]
        result.append((day, snippet))
        used += len(snippet)
    return result


def _format_entries(entries):
    """把活跃 decay 条目整理成紧凑清单：id、类型、标签、正文（截断）。"""
    lines = []
    for entry in entries[:MAX_ENTRIES]:
        text = re.sub(r"\s+", " ", entry.get("text", "")).strip()[:MAX_ENTRY_CHARS]
        tags = "、".join(entry.get("tags", []))
        tag_part = f"（标签：{tags}）" if tags else ""
        lines.append(f"- {entry['id']} [{entry.get('kind', 'episode')}] {text}{tag_part}")
    return lines or ["（没有活跃的记忆条目）"]


def build_messages(diaries, entries, now_dt):
    """拼出发给模型的 messages；只包含必要的日期、日记与活跃条目。"""
    parts = [f"【今天】{now_dt:%Y-%m-%d}"]
    if diaries:
        parts.append("【最近日记】")
        for day, text in diaries:
            parts.append(f"### {day}.md\n{text}")
    else:
        parts.append("【最近日记】（这几天没有日记）")
    parts.append("【现有记忆】（只能从这些 id 里选 merge_ids）")
    parts.extend(_format_entries(entries))
    user_prompt = "\n\n".join(parts)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}]


# ---------- 模型调用与解析 ----------

def resolve_endpoint():
    """解析 OpenAI 兼容端点：优先复用 reflex 的 delegation 路由，失败再读配置块。

    只返回 {model, base_url, api_key, api_mode}，错误信息里绝不带凭据。
    """
    try:
        from tools.watchers import reflex
        return dict(reflex.resolve_endpoint())
    except Exception as first:
        pass
    try:
        from hermes_cli.config import load_config
        config = load_config()
        for block in (config.get("delegation") or {}, config.get("model") or {}):
            if isinstance(block, dict) and block.get("base_url") and block.get("api_key") and block.get("model"):
                return {"model": block["model"], "base_url": block["base_url"],
                        "api_key": block["api_key"],
                        "api_mode": block.get("api_mode") or "chat_completions"}
    except Exception:
        pass
    raise ConsolidateError("no usable endpoint")


def complete(messages, endpoint=None, timeout: float = REQUEST_TIMEOUT_S) -> str:
    """发一次 chat/completions 请求并返回 assistant 文本。

    只用标准库、不走代理环境变量、不重试；失败只抛带状态码或异常类型名的 ConsolidateError。
    """
    endpoint = endpoint or resolve_endpoint()
    url = str(endpoint["base_url"]).rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": endpoint["model"], "messages": messages,
        "max_tokens": MAX_OUTPUT_TOKENS, "temperature": 0.3, "stream": False,
    }).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
        "Authorization": f"Bearer {endpoint['api_key']}"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise ConsolidateError(f"HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ConsolidateError(type(exc).__name__) from None
    try:
        return json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ConsolidateError("unreadable completion") from None


def parse_json_object(text):
    """解析模型回答中的 JSON 对象；允许代码围栏，取第一个 { 到最后一个 } 之间的内容。"""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        raise ConsolidateError("no content")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ConsolidateError("no JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        raise ConsolidateError("invalid JSON") from None
    if not isinstance(value, dict):
        raise ConsolidateError("not an object")
    return value


# ---------- 清洗与校验 ----------

def _norm_text(text: str) -> str:
    """归一化文本用于去重：去掉空白和标点、转小写。"""
    return re.sub(r"[\s\W_]+", "", str(text or ""), flags=re.UNICODE).lower()


def _sanitize_insight(value) -> str:
    """清洗单条洞察：折叠空白、过滤敏感内容、限长；不合格返回空串。"""
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    if len(text) < 2:
        return ""
    if SECRET_RE.search(text) or HEALTH_RE.search(text):
        return ""
    return text[:MAX_INSIGHT_CHARS]


_SENTENCE_RE = re.compile(r"[^。！？!?\n]+[。！？!?]?")


def _sanitize_reflection(value) -> str:
    """清洗反思：按句切分，删掉敏感句，最多保留 5 句并限长。"""
    if not isinstance(value, str):
        return ""
    sentences = []
    for line in value.splitlines():
        for piece in _SENTENCE_RE.findall(line):
            sentence = re.sub(r"\s+", " ", piece).strip()
            if not sentence or SECRET_RE.search(sentence) or HEALTH_RE.search(sentence):
                continue
            sentences.append(sentence)
            if len(sentences) >= MAX_REFLECTION_SENTENCES:
                break
        if len(sentences) >= MAX_REFLECTION_SENTENCES:
            break
    return "".join(sentences).strip()[:MAX_REFLECTION_CHARS]


def validate_payload(payload, active_entries):
    """把模型 JSON 校验成安全的执行计划：insights / merge_ids / reflection。

    - insights 最多 3 条，kind 仅 fact/episode，内容经过敏感过滤与去重；
    - merge_ids 只保留当前活跃且非 sleep-consolidation 的条目 id，最多 10 个；
    - reflection 经过敏感句过滤，最多 5 句。
    """
    if not isinstance(payload, dict):
        raise ConsolidateError("not an object")
    raw_insights = payload.get("insights") or []
    if not isinstance(raw_insights, list):
        raise ConsolidateError("bad insights")
    insights, seen = [], set()
    for item in raw_insights:
        if isinstance(item, str):
            text, kind = item, "fact"
        elif isinstance(item, dict):
            text, kind = item.get("text"), item.get("kind") or "fact"
        else:
            continue
        text = _sanitize_insight(text)
        if not text:
            continue
        kind = kind if kind in INSIGHT_KINDS else "fact"
        norm = _norm_text(text)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        insights.append({"text": text, "kind": kind})
        if len(insights) >= MAX_INSIGHTS:
            break

    raw_ids = payload.get("merge_ids") or []
    if not isinstance(raw_ids, list):
        raw_ids = []
    active_ids = {e["id"] for e in active_entries if CONSOLIDATION_TAG not in e.get("tags", [])}
    merge_ids = []
    for item in raw_ids:
        if isinstance(item, str) and item in active_ids and item not in merge_ids:
            merge_ids.append(item)
            if len(merge_ids) >= MAX_MERGE_IDS:
                break

    reflection = _sanitize_reflection(payload.get("reflection"))
    if not insights and not merge_ids and not reflection:
        raise ConsolidateError("empty consolidation")
    return {"insights": insights, "merge_ids": merge_ids, "reflection": reflection}


def _is_duplicate(text: str, existing_norms) -> bool:
    """判断候选文本是否与已有记忆重复：归一化后相同，或较长文本互相包含。"""
    norm = _norm_text(text)
    if not norm:
        return True
    for old in existing_norms:
        if not old:
            continue
        if norm == old:
            return True
        if len(norm) >= 8 and (norm in old or old in norm):
            return True
    return False


# ---------- 落盘 ----------

def write_reflection(data_dir: Path, text: str, now_dt) -> Path:
    """把睡前沉淀写到 reflections/YYYY-MM-DD.md（原子替换，锁与记忆共用）。"""
    path = Path(data_dir) / "reflections" / f"{now_dt:%Y-%m-%d}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (f"<!-- sleep-consolidation | generated_at: {_mood.iso(now_dt)} -->\n"
            f"# {now_dt:%Y-%m-%d} 睡前沉淀\n\n{text.strip()}\n")
    with _mood.write_lock(Path(data_dir) / "memory.lock"):
        _mood.atomic_write_text(path, body)
    return path


def _log(data_dir: Path, message: str) -> None:
    """记录降级日志；只写异常类型或简短原因，绝不写模型内容或凭据。"""
    try:
        with _mood.write_lock(Path(data_dir) / "consolidate.lock"):
            with (Path(data_dir) / "consolidate.log").open("a", encoding="utf-8") as f:
                f.write(f"{_mood.iso(_mood.now())} {message}\n")
    except Exception:
        pass


# ---------- 主流程 ----------

def run(*, data_dir=None, diary_dir=None, days: int = 3, now_dt=None, dry_run: bool = False, llm=None):
    """执行一次夜间记忆固化，返回结果字典；所有外部失败都降级为 ok=False，不抛异常。

    llm 为可注入的客户端：接收 messages 列表，返回模型文本或已解析的 dict；
    缺省走 complete()（OpenAI 兼容接口）。dry_run=True 时只计算计划，不写任何文件。
    """
    now_dt = now_dt or _mood.now()
    store = MemoryStore(data_dir)
    try:
        entries = store.load()
        active = [e for e in entries if layer_of(e) == DECAY]
        diaries = load_diaries(_diary_dir(diary_dir), now_dt, days)
        if not diaries and not active:
            return {"ok": True, "skipped": "no-input", "added": [], "archived": [],
                    "reflection_path": None, "insights": [], "merge_ids": [], "reflection": ""}

        messages = build_messages(diaries, active, now_dt)
        client = llm or complete
        try:
            raw = client(messages)
            payload = parse_json_object(raw)
            plan = validate_payload(payload, active)
        except Exception as exc:
            _log(store.dir, f"skipped: {type(exc).__name__}")
            return {"ok": False, "error": type(exc).__name__, "added": [], "archived": [],
                    "reflection_path": None, "insights": [], "merge_ids": [], "reflection": ""}

        if dry_run:
            return {"ok": True, "dry_run": True, "added": [], "archived": [],
                    "reflection_path": None, **plan}

        # 写入洞察：与全部已有条目（含归档）按归一化文本去重，防止重复运行重复写入。
        existing_norms = [_norm_text(e.get("text", "")) for e in store.load()]
        added_ids = []
        sources = [f"diary:{day}" for day, _ in diaries] + ["sleep-consolidation"]
        for insight in plan["insights"]:
            if _is_duplicate(insight["text"], existing_norms):
                continue
            try:
                entry = store.add(insight["text"], kind=insight["kind"], importance="high",
                                  emotion="medium", tags=[CONSOLIDATION_TAG],
                                  sources=sources, now_dt=now_dt)
            except ValueError:
                continue  # 并发下被别的写入抢先，按重复处理
            added_ids.append(entry["id"])
            existing_norms.append(_norm_text(entry["text"]))

        # 归档模型点名的重复 / 琐碎旧条目：只写 archived_at，不物理删除。
        archived_ids = store.archive_many(plan["merge_ids"], now_dt) if plan["merge_ids"] else []

        reflection_path = None
        if plan["reflection"]:
            reflection_path = write_reflection(store.dir, plan["reflection"], now_dt)

        return {"ok": True, "added": added_ids, "archived": archived_ids,
                "reflection_path": str(reflection_path) if reflection_path else None,
                "insights": plan["insights"], "merge_ids": plan["merge_ids"],
                "reflection": plan["reflection"]}
    except Exception as exc:  # 兜底：读盘等意外错误也不能中断夜间任务
        _log(store.dir, f"failed: {type(exc).__name__}")
        return {"ok": False, "error": type(exc).__name__, "added": [], "archived": [],
                "reflection_path": None, "insights": [], "merge_ids": [], "reflection": ""}


# ---------- 命令行 ----------

def main(argv=None, data_dir_override=None, diary_dir_override=None, llm=None) -> int:
    parser = argparse.ArgumentParser(description="十香的睡眠期记忆固化")
    parser.add_argument("--days", type=int, choices=(1, 2, 3), default=3,
                        help="读取最近几天的日记（含今天，默认 3）")
    parser.add_argument("--dry-run", action="store_true", help="只计算并展示计划，不写任何文件")
    args = parser.parse_args(argv)

    result = run(data_dir=data_dir_override, diary_dir=diary_dir_override, days=args.days,
                 dry_run=args.dry_run, llm=llm)
    if result.get("ok"):
        if result.get("skipped"):
            print(f"夜间沉淀：跳过（{result['skipped']}）")
        elif result.get("dry_run"):
            print(f"夜间沉淀预演：{len(result['insights'])} 条洞察，"
                  f"{len(result['merge_ids'])} 条待归档，反思{'有' if result['reflection'] else '无'}")
        else:
            print(f"夜间沉淀：新增 {len(result['added'])} 条，归档 {len(result['archived'])} 条，"
                  f"反思{'已写' if result['reflection_path'] else '未写'}")
    else:
        print(f"夜间沉淀已跳过（{result.get('error')}），不影响后续快照", file=sys.stderr)
    return 0  # 静默降级：无论成功失败都以 0 退出，避免阻断夜间脚本


if __name__ == "__main__":
    # 按路径直接运行脚本时，把仓库根目录加进 import 路径，hermes_constants 才能导入。
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
