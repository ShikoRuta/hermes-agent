"""Recall protection over the request a real AIAgent sends (astra-169946-bf67cef5-r7).

The whole lifecycle runs: ``run_conversation`` (prologue, memory prefetch, ``pre_llm_call`` plugin context), the real
``assemble_api_request`` (prefills, the thinking-only drop and adjacent-user merge, sanitizers) and the Codex Responses
transport with the native gate's own ``context_management``; the provider answers with a native checkpoint, so the
continuation request must cut the pre-checkpoint user item to the 64,000-token retention budget.

The oracle is main's original composition (``[lead][block]["\\n\\n" + plugin]``, the block before the plugin context) cut
by main's own retention functions under the same budget: the request must keep exactly the same characters (so the same
cost), the same plugin prefix and the whole recall block wherever the original keeps it, with the recall last (the
newest fence). Merged prefills, historical rows (live, reloaded), a merge of two turns, changed or absent plugin context,
plugin and user imitations, genuine overflow and the threshold either side of it.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from agent.compaction.native_compaction import _text_within_budget, _truncate_input_text_parts, prune_pre_checkpoint_items
from agent.memory_context import build_memory_context_block

CODEX = "https://chatgpt.com/backend-api/codex"
BUDGET = 64_000
C149, C36 = "- channel 149", "- channel 36"
PLUGIN = ("Plugin context: router-7 telemetry. " + "uptime nominal; " * 30)[:400]
LEAD = "CURRENT ASK: "
_FENCE = re.compile(r"<memory-context>\n.*?\n\n(.*?)\n</memory-context>", re.DOTALL)


def _ask(size: int) -> str:
    return LEAD + "A" * (size - len(LEAD))


def _provider(recall: str) -> Any:
    from agent.memory_provider import MemoryProvider

    class Scripted(MemoryProvider):
        name = "scripted"  # type: ignore[assignment]

        def is_available(self):
            return True

        def initialize(self, session_id, **kwargs):
            pass

        def get_tool_schemas(self):
            return []

        def prefetch(self, query, *, session_id=""):
            return recall

    return Scripted()


def _agent(home: Any, recall: str, prefill: str = "") -> Any:
    from agent.memory_manager import MemoryManager
    import run_agent

    (home / "config.yaml").write_text("compression:\n  codex_responses_native: true\n  codex_responses_compact_threshold: 2048\n")
    with patch("tools.schemas.get_tool_definitions", lambda **kw: []), patch("tools.schemas.check_toolset_requirements", dict):
        agent = run_agent.AIAgent(model="gpt-5.6-codex", provider="openai-codex", api_mode="codex_responses", base_url=CODEX,
                                  api_key="test-key", quiet_mode=True, skip_context_files=True, skip_memory=True,
                                  enabled_toolsets=[], max_iterations=6)
    agent._cleanup_task_resources = lambda task_id: None
    agent._save_trajectory = lambda *a, **k: None
    agent.context_compressor.threshold_tokens = 10 ** 9
    with patch("hermes_cli.config.load_config", return_value={"memory": {}}):
        agent._memory_manager = MemoryManager()
        agent._memory_manager.add_provider(_provider(recall))
    if prefill:
        agent.prefill_messages = [{"role": "user", "content": prefill}]
    return agent


def _checkpoint() -> Any:
    return SimpleNamespace(output=[SimpleNamespace(type="compaction", encrypted_content="cp")], status="completed",
                           usage=SimpleNamespace(input_tokens=9, output_tokens=1, total_tokens=10), model="gpt-5.6-codex")


def _message(text: str) -> Any:
    return SimpleNamespace(output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)])],
                           usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8), status="completed",
                           model="gpt-5.6-codex")


def _run(agent: Any, user: Any, history: Any, plugin: str, responses: list) -> tuple[dict, list[dict]]:
    sent: list[dict] = []

    def call(kwargs):
        sent.append(copy.deepcopy(kwargs))
        return responses.pop(0)

    with patch.object(agent, "_interruptible_api_call", call), \
            patch("agent.turn_context._collect_pre_llm_call_context", lambda *a, **k: plugin):
        result = agent.run_conversation(user, conversation_history=copy.deepcopy(history) if history is not None else None)
    return result, sent


def _texts(item: dict) -> list[str]:
    c = item.get("content")
    return [c] if isinstance(c, str) else [p.get("text", "") for p in c or []]


def _target(request: dict) -> list[str]:
    """The texts of the user item carrying the big ask in what the provider received."""
    users = [i for i in request["input"] if i.get("role") == "user"]
    return next(_texts(u) for u in users if any(LEAD in t for t in _texts(u)))


def _plugin_kept(plugin: str, text: str) -> int:
    lo, hi = 0, len(plugin)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if plugin[:mid] in text else (lo, mid - 1)
    return lo


def _like_original(sent: list[str], original: list[str], recall: str, plugin: str) -> None:
    """``sent`` keeps what main's ``original`` keeps: per part the same characters, the same plugin prefix, and the whole
    genuine block, last, wherever the original keeps it whole."""
    assert [sorted(t) for t in sent] == [sorted(t) for t in original]
    flat, ctl = "".join(sent), "".join(original)
    if plugin:
        assert _plugin_kept(plugin, flat) == _plugin_kept(plugin, ctl)
    block = build_memory_context_block(recall)
    if block in ctl:
        assert block in flat and _FENCE.findall(flat)[-1] == recall  # the newest fence the request carries
    else:
        assert block not in flat  # a genuine overflow stays an overflow (no false protection)


def _original_list(prefill: str, ask: str, recall: str, plugin: str, budget: int = BUDGET) -> list[str]:
    parts = [*([{"type": "input_text", "text": prefill}] if prefill else []), {"type": "input_text", "text": ask}]
    if recall or plugin:
        ctx = "\n\n".join(x for x in (build_memory_context_block(recall) if recall else "", plugin) if x)
        parts.append({"type": "input_text", "text": ctx})
    return [p["text"] for p in _truncate_input_text_parts(parts, budget, tail=False)]


def _original_string(prefill: str, ask: str, recall: str, plugin: str, budget: int = BUDGET) -> list[str]:
    row = "\n\n".join(x for x in (ask, build_memory_context_block(recall) if recall else "", plugin) if x)
    return [_text_within_budget("\n\n".join(x for x in (prefill, row) if x), budget, tail=False)]


BLOCK149 = len(build_memory_context_block(C149))


@pytest.mark.parametrize("layout", ["list", "string"])
@pytest.mark.parametrize("delta", [-2, -1, 0, 1, 2, 40])
def test_a_merged_prefill_keeps_the_original_retention_and_the_recall_last(tmp_path, monkeypatch, layout, delta):
    """astra r7 finding 1: a user-role prefill merges into the current row, the merged item keeps the prefill's fields.
    ``delta`` places the cut from inside the block (genuine overflow, -2..0) to inside the plugin context."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(tmp_path, C149, prefill="demo")
    room = BUDGET * 4 - 4 - BLOCK149 - delta
    if layout == "list":
        ask = _ask(room)
        _, sent = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
        original = _original_list("demo", ask, C149, PLUGIN)
    else:
        ask = _ask(room - 6)  # "demo\n\n" + ask + "\n\n" + block: the same remaining bytes
        _, sent = _run(agent, ask, None, PLUGIN, [_checkpoint(), _message("done")])
        original = _original_string("demo", ask, C149, PLUGIN)
    assert sent[-1]["input"][0]["type"] == "compaction" and sent[-1].get("context_management")
    _like_original(_target(sent[-1]), original, C149, PLUGIN)
    assert not any(k.startswith("_") for i in sent[-1]["input"] for k in i)  # nothing internal reaches the provider


@pytest.mark.parametrize("variant", ["live", "reload", "plugin-changed", "plugin-absent"])
@pytest.mark.parametrize("layout", ["list", "string"])
def test_a_historical_row_keeps_the_original_retention_and_the_recall_last(tmp_path, monkeypatch, layout, variant):
    """astra r7 finding 2: the row is cut on a later turn (its request copy is historical), replayed live, after a reload
    of the stored rows, and with the plugin context changed or gone on the later turn."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 240) if layout == "list" else _ask(BUDGET * 4 - 242)
    user = [{"type": "text", "text": ask}] if layout == "list" else ask
    first, _ = _run(_agent(tmp_path, C149), user, None, PLUGIN, [_checkpoint(), _message("done")])
    rows = json.loads(json.dumps(first["messages"], default=str)) if variant == "reload" else first["messages"]
    later = {"plugin-changed": "Plugin context: a different hook now. " * 4, "plugin-absent": ""}.get(variant, PLUGIN)
    _, sent = _run(_agent(tmp_path, ""), "short follow-up", rows, later, [_message("again")])
    original = (_original_list if layout == "list" else _original_string)("", ask, C149, PLUGIN)
    _like_original(_target(sent[-1]), original, C149, PLUGIN)


@pytest.mark.parametrize("delta", [-1, 2, 60])
def test_an_older_turn_cut_at_the_boundary_keeps_the_original_retention(tmp_path, monkeypatch, delta):
    """Multi-turn: the current row fits and the budget left runs out inside the older turn's injection, so the older row
    (historical, its own recall and plugin) is the cut one."""
    from agent.compaction.native_compaction import _approx_tokens

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    older = "OLDER ASK: router-7 drops on 5 GHz"
    first, _ = _run(_agent(tmp_path, C36), older, None, PLUGIN, [_message("noted")])
    head = "\n\n".join([older, build_memory_context_block(C36)])
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 2 - len(PLUGIN) - len(head) - delta - 8)
    _, sent = _run(_agent(tmp_path, C149), [{"type": "text", "text": ask}], first["messages"], PLUGIN,
                   [_checkpoint(), _message("done")])
    users = [i for i in sent[-1]["input"] if i.get("role") == "user"]
    current = _target(sent[-1])
    assert current == [ask, PLUGIN + "\n\n" + build_memory_context_block(C149)]  # retained whole, in the request's order
    left = BUDGET - sum(_approx_tokens(t) for t in current)
    original = [_text_within_budget(head + "\n\n" + PLUGIN, left, tail=False)]
    _like_original(_texts(users[0]), original, C36, PLUGIN)


@pytest.mark.parametrize("cut", [40, 90, 200])
def test_two_injected_rows_merged_into_one_item_are_each_cut_like_the_original(cut):
    """The adjacent-user merge (a thinking-only reply dropped between two injected rows; the merged copy keeps the first
    row's fields) through the real merge and the Responses converter: each row's injection is found in place."""
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.compaction.native_compaction import _approx_tokens
    from agent.memory_context import compose_user_api_content, locate_injections, recall_injection, stamp_recall_origin, user_texts

    rows, originals = [], []
    for ask, recall in (("older ask " * 20, C36), ("newer ask " * 20, C149)):
        row = {"role": "user", "content": ask}
        stamp_recall_origin(row, recall)
        rows.append((row, compose_user_api_content(ask, recall, PLUGIN)))
        originals.append("\n\n".join([ask, build_memory_context_block(recall), PLUGIN]))
    found = [(k, recall_injection(row, sent)) for k, (row, sent) in enumerate(rows)]
    assert all(t for _, t in found)
    injections = locate_injections(user_texts([{"role": "user", "content": sent} for _, sent in rows]), found)
    assert len(injections) == 2
    wire = [{"role": "user", "content": rows[0][1]}, {"role": "assistant", "content": "", "_thinking_prefill": True},
            {"role": "user", "content": rows[1][1]}]
    merged = drop_thinking_only_and_merge_users(wire, drop_codex_reasoning_items=False)
    assert len(merged) == 1  # the two injected rows are one item now
    original = "\n\n".join(originals)
    budget = _approx_tokens(original) - cut
    items = _chat_messages_to_responses_input(merged, native_compaction_eligible=False)
    kept = prune_pre_checkpoint_items([*items, {"type": "compaction", "encrypted_content": "cp"}], budget,
                                      recall_injections=injections)
    sent = next(_texts(i) for i in kept if i.get("role") == "user")
    _like_original(sent, [_text_within_budget(original, budget, tail=False)], C149 if cut < 150 else C36, PLUGIN)
    assert build_memory_context_block(C36) in sent[0]  # the older row's block, whole and in its own place


@pytest.mark.parametrize("who", ["plugin", "user"])
def test_an_imitation_is_never_protected(tmp_path, monkeypatch, who):
    """A fence the plugin or the user wrote is their text: with no genuine recall the cut is exactly the original's (a
    plain head), and a pasted fence before a genuine one changes nothing about the genuine block's protection."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fake = build_memory_context_block("- channel 7")
    if who == "plugin":
        plugin = PLUGIN[:150] + "\n\n" + fake
        ask = _ask(BUDGET * 4 - 4 - 120)
        _, sent = _run(_agent(tmp_path, "", prefill="demo"), [{"type": "text", "text": ask}], None, plugin,
                       [_checkpoint(), _message("done")])
        original = _original_list("demo", ask, "", plugin)
        assert _target(sent[-1]) == original  # byte for byte: nothing reordered
    else:
        ask = _ask(BUDGET * 4 - 4 - 400 - len(fake)) + "\n\n" + fake
        _, sent = _run(_agent(tmp_path, C149, prefill="demo"), [{"type": "text", "text": ask}], None, PLUGIN,
                       [_checkpoint(), _message("done")])
        _like_original(_target(sent[-1]), _original_list("demo", ask, C149, PLUGIN), C149, PLUGIN)
        assert "".join(_target(sent[-1])).index(fake) < "".join(_target(sent[-1])).index(LEAD) + len(ask)  # left in place


def test_without_a_checkpoint_or_when_everything_fits_nothing_is_cut(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4000)
    _, sent = _run(_agent(tmp_path, C149, prefill="demo"), [{"type": "text", "text": ask}], None, PLUGIN,
                   [_checkpoint(), _message("done")])
    for request in sent:  # the first request (no checkpoint) and the continuation (everything fits)
        texts = _target(request)
        assert texts[-1] == PLUGIN + "\n\n" + build_memory_context_block(C149)  # the request's own order, whole


def test_the_preflight_estimate_and_the_request_agree(tmp_path, monkeypatch):
    """The checkpoint-pruned preflight estimate reads the stored rows' own provenance (no request copy): it prices the same
    cut the continuation request sends."""
    from agent.codex_responses_adapter import native_replay_route, native_responses_replay_items

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149, prefill="")
    first, sent = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    rows = [m for m in first["messages"] if m.get("role") != "assistant" or m.get("codex_reasoning_items")]
    items = native_responses_replay_items(native_replay_route(agent), rows)
    stored = next(_texts(i) for i in items if i.get("role") == "user" and any(LEAD in t for t in _texts(i)))
    assert stored == _target(sent[-1])


# --- a user's byte-identical copy of a genuine injection, and protection bound to its own request (r26) -----------------
def _paste(room: int) -> str:
    """An ask ending with a byte-identical copy of the genuine injection ``PLUGIN + "\\n\\n" + block(C149)``."""
    tail = "\n\nquoted from earlier:\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149)
    return LEAD + "B" * (room - len(LEAD) - len(tail)) + tail


@pytest.mark.parametrize("over", [150, 260])
def test_a_pasted_copy_after_the_genuine_row_is_cut_like_the_users_own_text(tmp_path, monkeypatch, over):
    """Row A carries the genuine injection; the later row B ends with the user's byte-identical copy and is the cut row. B
    has no injection of its own, so the original's cut is a plain head of B's bytes: the copy is never reordered."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, _ = _run(_agent(tmp_path, C149), "OLDER ASK: router-7 drops on 5 GHz", None, PLUGIN, [_message("noted")])
    ask = _paste(BUDGET * 4 + over)
    _, sent = _run(_agent(tmp_path, ""), ask, first["messages"], "", [_checkpoint(), _message("done")])
    assert _target(sent[-1]) == [_text_within_budget(ask, BUDGET, tail=False)]


def test_a_pasted_copy_before_the_genuine_row_is_cut_like_the_users_own_text(tmp_path, monkeypatch):
    """B (the copy) is cut; the genuine row A comes after the checkpoint, so its injection is outside the cut region."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _paste(BUDGET * 4 + 150)
    first, _ = _run(_agent(tmp_path, ""), ask, None, "", [_checkpoint(), _message("done")])
    _, sent = _run(_agent(tmp_path, C149), "short follow-up about channel 149", first["messages"], PLUGIN, [_message("again")])
    assert _target(sent[-1]) == [_text_within_budget(ask, BUDGET, tail=False)]
    users = [i for i in sent[-1]["input"] if i.get("role") == "user"]
    assert _texts(users[-1])[0].endswith(PLUGIN + "\n\n" + build_memory_context_block(C149))  # A's own row, untouched


@pytest.mark.parametrize("order", ["genuine-first", "copy-first"])
def test_in_one_merged_item_only_the_genuine_occurrence_is_protected(order):
    """The real adjacent-user merge puts A's genuine injection and B's byte-identical copy in one item: the request's
    protection names A's occurrence, never the copy, in either order."""
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.compaction.native_compaction import _approx_tokens
    from agent.memory_context import compose_user_api_content, request_recall_injections, stamp_recall_origin

    genuine = {"role": "user", "content": "genuine ask"}
    stamp_recall_origin(genuine, C149)
    genuine["api_content"] = compose_user_api_content("genuine ask", C149, PLUGIN)
    copy_row = {"role": "user", "content": "x" * 2000 + "\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149)}
    rows = [genuine, copy_row] if order == "genuine-first" else [copy_row, genuine]
    injections = request_recall_injections(rows)  # the stored rows' own provenance (a preflight-style derivation)
    assert len(injections) == 1 and injections[0].total == 2
    wire = [{"role": "user", "content": r.get("api_content") or r["content"]} for r in rows]
    merged = drop_thinking_only_and_merge_users([wire[0], {"role": "assistant", "content": "", "_thinking_prefill": True}, wire[1]],
                                                drop_codex_reasoning_items=False)
    assert len(merged) == 1
    whole = merged[0]["content"]
    genuine_text = genuine["api_content"]
    original = whole.replace(genuine_text, "\n\n".join(["genuine ask", build_memory_context_block(C149), PLUGIN]))
    items = _chat_messages_to_responses_input(merged, native_compaction_eligible=False)
    for cut in (40, 120, 300):
        budget = _approx_tokens(whole) - cut
        kept = prune_pre_checkpoint_items([*items, {"type": "compaction", "encrypted_content": "cp"}], budget,
                                          recall_injections=injections)
        sent = next(_texts(i) for i in kept if i.get("role") == "user")[0]
        ctl = _text_within_budget(original, budget, tail=False)
        assert sorted(sent) == sorted(ctl)  # the original's characters, so its cost
        if order == "copy-first":  # the copy is left as typed wherever the cut lands; A is cut like the original
            n = min(len(sent), len(copy_row["content"]))
            assert sent[:n] == ctl[:n] == whole[:n]
            if build_memory_context_block(C149) in ctl[len(copy_row["content"]):]:
                assert sent.endswith(build_memory_context_block(C149))  # A's block whole and last
            else:
                assert sent == ctl  # A's block not kept whole (or A not reached): the original's own head
        else:  # the cut lands in B's copy: a plain head of B's bytes after A's whole row
            assert sent == _text_within_budget(whole, budget, tail=False).replace(
                genuine_text, "genuine ask\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149))


def test_the_protection_is_bound_to_the_request_it_was_derived_for(tmp_path, monkeypatch):
    """The real assembly binds its protection to its final request; the same agent converting other rows (another request)
    reads none, and the request itself reads it on every attempt."""
    from agent.memory_context import request_protection
    from agent.turn_request_assembly import assemble_api_request

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    rows = first["messages"]
    agent._current_turn_timestamp = 0.0
    asm = assemble_api_request(agent, messages=rows, current_turn_user_idx=0, _ext_prefetch_cache="", _plugin_user_context="",
                               active_system_prompt="", pending_moa_prepared_request=None,
                               request_logger=logging.getLogger(__name__))
    assert request_protection(agent, asm.api_messages)               # this request, every attempt
    assert request_protection(agent, copy.deepcopy(asm.api_messages))
    other = copy.deepcopy(asm.api_messages)
    at = next(i for i, m in enumerate(other) if m.get("role") == "user") + 1  # right after A: B is the newest, cut first
    other.insert(at, {"role": "user", "content": "x" * 300_000 + "\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149)})
    assert request_protection(agent, other) == ()                    # another request reads none
    kwargs = agent._build_api_kwargs(other)
    cut = next(_texts(i) for i in kwargs["input"] if i.get("role") == "user")
    assert cut == [_text_within_budget(other[at]["content"], BUDGET, tail=False)]  # the copy is cut as typed


def test_manual_native_compaction_protects_the_stored_rows_by_their_own_provenance(tmp_path, monkeypatch):
    """Manual /compress sends the stored rows through the transport with no request protection: the converter names the
    genuine injections from the rows' own provenance, so the retained row keeps what the original keeps."""
    native = pytest.importorskip("agent.compaction.native_compaction")
    if not hasattr(native, "try_native_manual_compaction"):
        pytest.skip("main's manual native compaction is not on this base")
    from agent.transports.codex import ResponsesApiTransport

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    captured: dict = {}
    real = ResponsesApiTransport.build_kwargs

    def spy(self, *args, **kwargs):
        captured["input"] = real(self, *args, **kwargs).get("input")
        raise RuntimeError("stop before the network")

    with patch.object(ResponsesApiTransport, "build_kwargs", spy):
        native.try_native_manual_compaction(agent, first["messages"], system_message="sys", force=True, focus_topic=None)
    assert captured, "the manual compaction payload was not built"
    _like_original(_target({"input": captured["input"]}), _original_list("", ask, C149, PLUGIN), C149, PLUGIN)


def test_a_prefill_carrying_a_copy_is_never_protected(tmp_path, monkeypatch):
    """A configured user-role prefill ending with a byte-identical copy of this turn's genuine injection is inserted after
    the protection is derived and merged into the row: its copy is cut as written (the protection no longer matches the
    request and is dropped, failing safe), exactly as the original cuts it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    copy_text = PLUGIN + "\n\n" + build_memory_context_block(C149)
    prefill = "x" * (BUDGET * 4 - 300) + "\n\n" + copy_text  # the retention cut lands inside the prefill's copy
    agent = _agent(tmp_path, C149, prefill=prefill)
    _, sent = _run(agent, [{"type": "text", "text": _ask(2000)}], None, PLUGIN, [_checkpoint(), _message("done")])
    item = next(i for i in sent[-1]["input"] if i.get("role") == "user" and "x" * 100 in "".join(_texts(i)))
    assert _texts(item) == [_text_within_budget(prefill, BUDGET, tail=False)]
