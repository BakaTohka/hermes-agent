"""Execute a multi-entry ``tool_call`` batch as ONE bridge call with ONE merged result.

Site patch (tool-call-batch-1to1): the model emitted one ``tool_call``, so Hermes must
persist that one assistant tool_call and write exactly one tool result for it. Upstream
``agent.tool_call_batches.expand_local_tool_batches`` split it into N assistant tool_calls
with minted ``call_<hex>`` ids; that mismatched agy-tui parked-turn tracking (one pending
call expected), reopened the session and reset the prompt cache to 0%.

Each child entry still goes through the ordinary single-entry ``tool_call`` path, so
session scope, schema validation, hooks, approval and tool_request/tool_execution
middleware stay per-entry. The parent keeps its original id and gets one merged result.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import Any

from tools.registry import tool_error

LOCAL_BATCH_SENTINEL = "__local_tool_call_batch__"


def dispatch_local_bridge_batch(
    calls: list[dict[str, Any]],
    ids: Any,
    *,
    user_task: str | None = None,
    enabled_tools: list[str] | None = None,
    middleware_trace: list[dict[str, Any]] | None = None,
    enabled_toolsets: list[str] | None = None,
    disabled_toolsets: list[str] | None = None,
) -> str:
    """Run every entry and return one JSON result for the parent ``tool_call``."""
    from tools.calls import handle_function_call, suppress_post_tool_call_hook
    from tools.connectors.gateway.config import MAX_CALLS_PER_DISPATCH
    from tools.context import is_interrupted
    from tools.tool_search_catalog import TOOL_CALL_NAME

    if len(calls) > MAX_CALLS_PER_DISPATCH:
        return tool_error(
            f"too many calls: {len(calls)} > max {MAX_CALLS_PER_DISPATCH}. "
            "Retry with fewer calls per batch."
        )

    results: list[dict[str, Any]] = []
    for position, entry in enumerate(calls):
        result: dict[str, Any] = {"index": position, "name": entry["name"]}
        if is_interrupted():
            result["error"] = {
                "code": "INTERRUPTED",
                "message": "Stopped by the user before this call was made.",
            }
            results.append(result)
            continue
        # Observers see each entry as its own call (<parent id>#<position>) even though
        # the conversation history keeps one tool_call / one tool result.
        entry_ids = replace(ids, tool_call_id=f"{ids.tool_call_id}#{position}") if ids.tool_call_id else ids
        with suppress_post_tool_call_hook(False):
            payload = handle_function_call(
                TOOL_CALL_NAME, {"calls": [entry]}, **asdict(entry_ids),
                user_task=user_task, enabled_tools=enabled_tools,
                tool_request_middleware_trace=list(middleware_trace or []),
                skip_pre_tool_call_hook=False, skip_tool_request_middleware=False,
                skip_tool_execution_middleware=False,
                enabled_toolsets=enabled_toolsets, disabled_toolsets=disabled_toolsets,
            )
        try:
            value = json.loads(payload) if isinstance(payload, str) else payload
        except (TypeError, ValueError):
            value = payload
        if isinstance(value, dict) and "error" in value:
            error = value["error"]
            result["error"] = error if isinstance(error, dict) else {
                "code": "TOOL_ERROR", "message": str(error),
            }
        else:
            result["result"] = value
        results.append(result)
    return json.dumps({"results": results}, ensure_ascii=False)
