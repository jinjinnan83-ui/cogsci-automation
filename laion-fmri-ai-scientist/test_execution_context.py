"""Execution-request folding: watermarks, tool pairing, resume cursor, identifier gate."""
from __future__ import annotations

import json

import pytest

from primitives import atomic_json, sha256_file
from reproduce_agent import (
    EXEC_CACHE_TTL_FOLD_SECONDS,
    EXEC_FOLD_LOG_CHARS,
    EXEC_PROMPT_HIGH,
    EXEC_PROMPT_LOW,
    TOOL_TEXT_CHARS,
    ToolPairingError,
    advance_folded_until,
    assert_tool_pairing,
    billing_equivalent,
    cached_prompt_tokens,
    complete_turn_count,
    estimate_prompt_tokens,
    execution_view,
    fold_arguments,
    fold_through,
    fold_tool_content,
    fold_turn,
    main,
    message_byte_size,
    record_request_usage,
    request_messages,
    validate_plan,
)
from test_primitives import _executor_fixture, _executor_reply, read_json


def _turn(call_id, name, arguments, result, reasoning="keep-me"):
    return {
        "reply": {
            "role": "assistant",
            "content": None,
            "reasoning_content": reasoning,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }],
        },
        "results": [{
            "role": "tool",
            "tool_call_id": call_id,
            "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
        }],
    }


def _prefix():
    return [
        {"role": "system", "content": "execution rules"},
        {"role": "user", "content": "{\"plan\":true}"},
    ]


def _dumps(messages) -> bytes:
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_prefix_is_byte_identical_below_the_high_watermark():
    prefix = _prefix()
    turns = [
        _turn(str(i), "list_files", json.dumps({"path": ""}), {"entries": [f"f{i}.py"]})
        for i in range(4)
    ]
    cursor = advance_folded_until(
        prefix, turns, 0,
        measured_tokens=1_000, measured_bytes=4_000,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW,
    )
    assert cursor == 0
    first = execution_view(prefix, turns[:2], cursor)
    second = execution_view(prefix, turns[:3], cursor)
    assert _dumps(second[:len(first)]) == _dumps(first)
    assert b"Folded " not in _dumps(second)


def test_execute_prefix_stays_byte_identical_and_records_both_costs(tmp_path, monkeypatch):
    _ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 3
    run.args.prompt_high = 10**9
    seen = []

    def model(client, messages, **kwargs):
        seen.append(messages)
        client.last_usage = {
            "prompt_tokens": 1000 + len(seen),
            "prompt_tokens_details": {"cached_tokens": 400},
        }
        if len(seen) < 3:
            return _executor_reply(("list_files", {"path": ""}))
        return {"role": "assistant", "content": "stop"}

    monkeypatch.setattr(run, "model", model)
    monkeypatch.setattr(run, "dispatch", lambda name, args, plan: {"entries": ["reproduce.py"]})
    with pytest.raises(RuntimeError, match="turn budget"):
        run.execute({"data_access": {"data": []}})
    assert _dumps(seen[1][:len(seen[0])]) == _dumps(seen[0])
    assert _dumps(seen[2][:len(seen[1])]) == _dumps(seen[1])
    assert b"Folded " not in _dumps(seen[-1])
    totals = read_json(run.work / "transcript.json")["usage_totals"]
    assert totals["requests"] == 3
    assert totals["prompt_tokens"] == 1001 + 1002 + 1003
    assert totals["cached_tokens"] == 1200
    assert totals["billing_equivalent"] == sum(billing_equivalent(n, 400) for n in (1001, 1002, 1003))
    assert totals["cache_unreported"] == 0


def test_high_watermark_folds_to_low_and_passes_invariant_d():
    prefix = _prefix()
    heavy = {"path": "reproduce.py", "start": 1, "end": 200, "text": "H" * 8000, "truncated": True}
    turns = [
        _turn(
            str(i), "read_file",
            json.dumps({"path": "reproduce.py", "start": 1, "end": 200}),
            heavy, reasoning=f"think-{i}",
        )
        for i in range(6)
    ]
    turns.append(_turn("last", "list_files", json.dumps({"path": ""}), {"entries": ["reproduce.py"]}))
    raw = execution_view(prefix, turns, 0)
    raw_bytes = message_byte_size(raw)
    cursor = advance_folded_until(
        prefix, turns, 0,
        measured_tokens=100_000, measured_bytes=raw_bytes,
        high=40_000, low=15_000,
    )
    view = execution_view(prefix, turns, cursor)
    assert 0 < cursor < len(turns)
    assert estimate_prompt_tokens(view, 100_000, raw_bytes) <= 15_000
    assert_tool_pairing(view)
    folded = execution_view(prefix, turns[:cursor], cursor)
    assert "H" * 50 not in json.dumps(folded, ensure_ascii=False)
    assert any(message.get("reasoning_content", "").startswith("think-")
               for message in folded if message.get("role") == "assistant")
    again = execution_view(prefix, turns, cursor)
    assert _dumps(again[:len(view)]) == _dumps(view)
    further = advance_folded_until(
        prefix, turns, cursor,
        measured_tokens=100_000, measured_bytes=raw_bytes,
        high=40_000, low=15_000,
    )
    assert further == cursor


def test_long_tool_arguments_and_results_fold_to_valid_json():
    raw_args = json.dumps({"path": "candidate/reproduce.py", "old": "x" * 2000, "new": "y"})
    folded_args = fold_arguments(raw_args)
    parsed = json.loads(folded_args)
    assert parsed == {"path": "candidate/reproduce.py", "_folded_chars": len(raw_args)}
    short = json.dumps({"path": "a.py"})
    assert fold_arguments(short) == short
    assert json.loads(fold_arguments("z" * 1100))["path"] == ""

    read = json.dumps({"path": "reproduce.py", "start": 3, "end": 40, "text": "T" * 5000})
    summary = json.loads(fold_tool_content("read_file", read))
    assert summary["path"] == "reproduce.py"
    assert summary["range"] == [3, 40]
    assert summary["_folded_chars"] == len(read)
    assert "T" * 50 not in fold_tool_content("read_file", read)
    assert "\n" not in fold_tool_content("read_file", read)

    run = json.dumps({"exit_code": 1, "log": "bwrap.log", "tail": "E" * 3000})
    folded_run = json.loads(fold_tool_content("run_experiment", run))
    assert folded_run["exit_code"] == 1
    assert folded_run["log"] == "bwrap.log"
    assert len(folded_run["tail_excerpt"]) <= EXEC_FOLD_LOG_CHARS
    assert "E" * 2000 not in fold_tool_content("run_experiment", run)

    turn = _turn("id-9", "edit_file", raw_args, {"edited": "candidate/reproduce.py"}, reasoning="because")
    view = fold_turn(turn)
    assert view[0]["reasoning_content"] == "because"
    assert view[0]["tool_calls"][0]["id"] == "id-9"
    assert view[1]["tool_call_id"] == "id-9"
    json.loads(view[0]["tool_calls"][0]["function"]["arguments"])
    assert_tool_pairing([{"role": "system", "content": "s"}, *view])


def test_context_limit_folds_and_resends_without_touching_the_raw_transcript(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 2
    body = "UNIQUE_SOURCE_MARKER " + ("word " * 3000)
    seen = []

    def model(client, messages, **kwargs):
        seen.append(messages)
        if len(seen) == 1:
            return _executor_reply(("write_file", {"path": "large.py", "content": body}))
        if len(seen) == 2:
            raise ra.LLMContextLimit("input too long")
        return {"role": "assistant", "content": "continue"}

    monkeypatch.setattr(run, "model", model)
    with pytest.raises(RuntimeError, match="turn budget"):
        run.execute({"data_access": {}})
    assert len(seen) == 3
    assert "UNIQUE_SOURCE_MARKER" in json.dumps(seen[1], ensure_ascii=False)
    resent = json.dumps(seen[2], ensure_ascii=False)
    assert "UNIQUE_SOURCE_MARKER" not in resent
    assert "_folded_chars" in resent
    assert_tool_pairing(seen[2])
    stored = read_json(run.work / "transcript.json")
    assert "UNIQUE_SOURCE_MARKER" in json.dumps(stored["turns"][0]["reply"], ensure_ascii=False)
    assert stored["folded_until"] >= 1


def test_resume_restores_the_fold_cursor(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 4
    run.args.prompt_high = 10**9
    calls = {"n": 0}

    def model(client, messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _executor_reply(("read_file", {"path": "f.py", "start": 1, "end": 2}))
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "model", model)
    monkeypatch.setattr(
        run, "dispatch",
        lambda name, args, plan: {"path": "f.py", "start": 1, "end": 2, "text": "RAWTEXT" + "Z" * 3000},
    )
    with pytest.raises(KeyboardInterrupt):
        run.execute({"data_access": {"data": []}})
    state = read_json(run.work / "transcript.json")
    assert "RAWTEXT" in json.dumps(state["turns"], ensure_ascii=False)
    state["folded_until"] = 1
    atomic_json(run.work / "transcript.json", state)

    resumed = ra.Reproduction(run.args)
    seen = []

    def model2(client, messages, **kwargs):
        seen.append(messages)
        raise RuntimeError("stop-after-request")

    monkeypatch.setattr(resumed, "model", model2)
    with pytest.raises(RuntimeError, match="stop-after-request"):
        resumed.execute({"data_access": {"data": []}})
    blob = json.dumps(seen[0], ensure_ascii=False)
    assert "RAWTEXT" not in blob
    assert "_folded_chars" in blob
    assert_tool_pairing(seen[0])
    restored = read_json(resumed.work / "transcript.json")
    assert restored["folded_until"] == 1
    assert "RAWTEXT" in json.dumps(restored["turns"][0]["results"], ensure_ascii=False)


def test_invariant_d_rejects_an_orphan_tool_message():
    with pytest.raises(ToolPairingError, match="orphan"):
        assert_tool_pairing([
            {"role": "assistant", "content": "hi"},
            {"role": "tool", "tool_call_id": "a", "content": "{}"},
        ])
    assistant = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
        ],
    }
    assert_tool_pairing([
        assistant,
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
        {"role": "tool", "tool_call_id": "b", "content": "{}"},
    ])
    with pytest.raises(ToolPairingError):
        assert_tool_pairing([
            assistant,
            {"role": "tool", "tool_call_id": "b", "content": "{}"},
            {"role": "tool", "tool_call_id": "a", "content": "{}"},
        ])


def test_incomplete_turn_is_excluded_from_the_request_view():
    prefix = _prefix()
    done = _turn("d", "list_files", "{}", {"entries": []})
    partial = {
        "reply": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "p1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
                {"id": "p2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
            ],
        },
        "results": [{"role": "tool", "tool_call_id": "p1", "content": "{}"}],
    }
    assert complete_turn_count([done, partial]) == 1
    messages, cursor = request_messages(prefix, [done, partial], 9)
    assert cursor == 1
    assert_tool_pairing(messages)
    assert "p2" not in json.dumps(messages)
    with pytest.raises(ToolPairingError):
        assert_tool_pairing(fold_turn(partial))


def test_ttl_fold_is_a_threshold_and_leaves_the_latest_turn_raw():
    prefix = _prefix()
    turns = [
        _turn("0", "read_file", "{}", {"path": "a.py", "start": 1, "end": 1, "text": "OLD" * 500}),
        _turn("1", "read_file", "{}", {"path": "b.py", "start": 1, "end": 1, "text": "NEW" * 500}),
    ]
    held = advance_folded_until(
        prefix, turns, 0, measured_tokens=100, measured_bytes=10_000,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW, force=False,
    )
    assert held == 0
    forced = advance_folded_until(
        prefix, turns, 0, measured_tokens=100, measured_bytes=10_000,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW, force=True,
    )
    assert forced == 1
    view = execution_view(prefix, turns, forced)
    dumped = json.dumps(view, ensure_ascii=False)
    assert "OLD" * 20 not in dumped
    assert "NEW" * 20 in dumped
    assert_tool_pairing(view)
    assert EXEC_CACHE_TTL_FOLD_SECONDS == 280


def test_execute_folds_after_a_long_tool_without_rewriting_the_latest_result(tmp_path, monkeypatch):
    _ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 3
    run.args.prompt_high = 10**9
    run.args.cache_ttl_fold_seconds = 0
    seen = []
    seq = {"n": 0}

    def model(client, messages, **kwargs):
        seen.append(messages)
        client.last_usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}
        if len(seen) <= 2:
            return _executor_reply(("read_file", {"path": "f.py", "start": 1, "end": 2}))
        return {"role": "assistant", "content": "stop"}

    def dispatch(name, args, plan):
        seq["n"] += 1
        return {"path": "f.py", "start": 1, "end": 2, "text": f"MARK{seq['n']}" + "Q" * 2000}

    monkeypatch.setattr(run, "model", model)
    monkeypatch.setattr(run, "dispatch", dispatch)
    with pytest.raises(RuntimeError, match="turn budget"):
        run.execute({"data_access": {}})
    third = json.dumps(seen[2], ensure_ascii=False)
    assert "MARK1" not in third
    assert "MARK2" in third
    assert_tool_pairing(seen[2])
    assert read_json(run.work / "transcript.json")["folded_until"] == 1


def test_locked_plan_reload_rejects_prose_identifiers_unless_opt_in(tmp_path, monkeypatch):
    _ra, run = _executor_fixture(tmp_path, monkeypatch)
    plan = {
        "response_source": "none",
        "rois": [],
        "conditions": [],
        "preprocessing_chain": [],
        "paper_code_conflicts": [],
        "undisclosed_assumptions": [],
        "claims": [{
            "id": "c1",
            "source": "Methods",
            "prediction": "Held-out correlation",
            "primary_metric": "Held-out Pearson correlation",
        }],
        "checks": ["check alignment"],
        "data_access": {"data": []},
    }
    with pytest.raises(ValueError, match="identifiers"):
        validate_plan(plan)
    validate_plan(plan, legacy_identifiers=True)
    atomic_json(run.root / "plan.locked.json", plan)
    atomic_json(run.root / "audit.json", {
        "plan_sha256": sha256_file(run.root / "plan.locked.json"),
        "verdict": "PASS",
    })
    with pytest.raises(ValueError, match="identifiers"):
        run.plan_and_audit()
    run.args.legacy_identifiers = True
    loaded, preflight = run.plan_and_audit()
    assert loaded["claims"][0]["primary_metric"] == "Held-out Pearson correlation"
    assert preflight["blocking_issues"] == []


def test_cache_fields_and_billing_equivalent_stay_separate():
    assert billing_equivalent(1_000, 800) == 280
    assert cached_prompt_tokens({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 4}}) == 4
    assert cached_prompt_tokens({"prompt_cache_hit_tokens": 7}) == 7
    assert cached_prompt_tokens({"prompt_tokens_details": {"cache_read_input_tokens": 3}}) == 3
    assert cached_prompt_tokens({"prompt_tokens": 443, "prompt_tokens_details": {"cache_write_tokens": 256}}) is None
    state = {}
    recorded = record_request_usage(
        state,
        {"prompt_tokens": 1_000, "prompt_tokens_details": {"cached_tokens": 800}},
        100,
    )
    assert recorded["billing_equivalent"] == 280
    assert state["usage_totals"]["prompt_tokens"] == 1_000
    assert state["usage_totals"]["cached_tokens"] == 800
    record_request_usage(state, {"prompt_tokens": 50, "prompt_tokens_details": {"cache_write_tokens": 256}}, 20)
    assert state["usage_totals"]["cache_unreported"] == 1
    assert state["usage_totals"]["cached_tokens"] == 800
    assert state["usage_totals"]["billing_equivalent"] == 280 + 50


def test_outgoing_view_over_high_folds_even_if_the_previous_request_was_small():
    """Review 18 A6: the view about to be sent, not the previous prompt_tokens alone."""
    prefix = _prefix()
    huge = "W" * 200_000
    turns = [
        _turn("0", "write_file", json.dumps({"path": "big.py", "content": huge}), {"written": "big.py"}),
        _turn("1", "list_files", json.dumps({"path": ""}), {"entries": ["big.py"]}),
    ]
    raw = execution_view(prefix, turns, 0)
    assert message_byte_size(raw) > 200_000
    measured_tokens, measured_bytes = 1_000, 4_000
    assert estimate_prompt_tokens(raw, measured_tokens, measured_bytes) >= EXEC_PROMPT_HIGH
    cursor = advance_folded_until(
        prefix, turns, 0,
        measured_tokens=measured_tokens, measured_bytes=measured_bytes,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW,
    )
    assert cursor == 1
    view = execution_view(prefix, turns, cursor)
    assert "W" * 50 not in json.dumps(view, ensure_ascii=False)
    assert_tool_pairing(view)


def test_low_watermark_can_stay_above_the_target_when_reasoning_is_unfolded():
    """Review 18 A7: folding stops with only the latest turn raw, and need not reach LOW."""
    prefix = _prefix()
    turns = [
        _turn(str(i), "list_files", json.dumps({"path": ""}), {"entries": ["a.py"]}, reasoning="R" * 80_000)
        for i in range(4)
    ]
    raw_bytes = message_byte_size(execution_view(prefix, turns, 0))
    cursor = advance_folded_until(
        prefix, turns, 0,
        measured_tokens=100_000, measured_bytes=raw_bytes,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW,
    )
    view = execution_view(prefix, turns, cursor)
    estimate = estimate_prompt_tokens(view, 100_000, raw_bytes)
    assert cursor == 3
    assert estimate > EXEC_PROMPT_LOW
    assert "R" * 80 in json.dumps(view, ensure_ascii=False)


def test_missing_prompt_tokens_falls_back_to_bytes_and_is_counted():
    prefix = _prefix()
    turns = [
        _turn("0", "write_file", json.dumps({"path": "big.py", "content": "Q" * 200_000}), {"written": "big.py"}),
        _turn("1", "list_files", "{}", {"entries": []}),
    ]
    cursor = advance_folded_until(
        prefix, turns, 0,
        measured_tokens=None, measured_bytes=None,
        high=EXEC_PROMPT_HIGH, low=EXEC_PROMPT_LOW,
    )
    assert cursor == 1
    state = {}
    recorded = record_request_usage(state, {}, 12)
    assert recorded["prompt_tokens_missing"] is True
    assert state["usage_totals"]["prompt_tokens_missing"] == 1
    assert state["usage_totals"]["requests"] == 1
    assert "last_prompt_tokens" not in state
    record_request_usage(state, {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}, 12)
    assert state["usage_totals"]["prompt_tokens_missing"] == 1
    assert state["last_prompt_tokens"] == 10


def test_write_and_edit_arguments_share_the_read_file_text_cap(tmp_path, monkeypatch):
    _ra, run = _executor_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="8000"):
        run.dispatch("write_file", {"path": "big.py", "content": "x" * (TOOL_TEXT_CHARS + 1)}, {})
    assert not (run.code / "big.py").exists()
    written = run.dispatch("write_file", {"path": "ok.py", "content": "x" * TOOL_TEXT_CHARS}, {})
    assert written == {"written": "ok.py"}
    with pytest.raises(ValueError, match="8000"):
        run.dispatch("edit_file", {"path": "ok.py", "old": "y" * (TOOL_TEXT_CHARS + 1), "new": "z"}, {})
    with pytest.raises(ValueError, match="8000"):
        run.dispatch("edit_file", {"path": "ok.py", "old": "x", "new": "z" * (TOOL_TEXT_CHARS + 1)}, {})


def test_emergency_fold_keeps_the_latest_turn_raw_first():
    prefix = _prefix()
    turns = [
        _turn("0", "read_file", "{}", {"path": "a.py", "start": 1, "end": 1, "text": "OLDTEXT" + "Z" * 2000}),
        _turn("1", "list_files", "{}", {"entries": ["mid"]}),
        _turn("2", "list_files", "{}", {"entries": ["mid2"]}),
        _turn("3", "read_file", "{}", {"path": "b.py", "start": 1, "end": 1, "text": "NEWTEXT" + "Y" * 2000}),
    ]
    assert fold_through(prefix, turns, 0) == 3
    kept = execution_view(prefix, turns, 3)
    blob = json.dumps(kept, ensure_ascii=False)
    assert "OLDTEXT" not in blob
    assert "NEWTEXT" in blob
    assert_tool_pairing(kept)
    assert fold_through(prefix, turns, 3) == 4


def test_two_tool_durations_sum_past_the_ttl_and_fold_older_turns(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    run.args.turns = 3
    run.args.seconds = 10**9
    run.args.prompt_high = 10**9
    clock = {"t": 0.0}
    monkeypatch.setattr(ra.time, "monotonic", lambda: clock["t"])
    seen = []
    calls = {"n": 0}

    def model(client, messages, **kwargs):
        seen.append(messages)
        client.last_usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}
        if len(seen) == 1:
            return _executor_reply(("read_file", {"path": "old.py", "start": 1, "end": 2}))
        if len(seen) == 2:
            return _executor_reply(
                ("read_file", {"path": "a.py", "start": 1, "end": 2}),
                ("read_file", {"path": "b.py", "start": 1, "end": 2}),
            )
        return {"role": "assistant", "content": "stop"}

    def dispatch(name, args, plan):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"path": "old.py", "start": 1, "end": 2, "text": "MARK1" + "Z" * 2000}
        clock["t"] += 150
        return {"path": args["path"], "start": 1, "end": 2, "text": "MARK2"}

    monkeypatch.setattr(run, "model", model)
    monkeypatch.setattr(run, "dispatch", dispatch)
    with pytest.raises(RuntimeError, match="turn budget"):
        run.execute({"data_access": {}})
    third = json.dumps(seen[2], ensure_ascii=False)
    assert "MARK1" not in third
    assert "MARK2" in third
    stored = read_json(run.work / "transcript.json")
    assert stored["turns"][1]["tool_seconds_sum"] >= EXEC_CACHE_TTL_FOLD_SECONDS
    assert stored["folded_until"] == 1
    assert_tool_pairing(seen[2])


def test_verify_exception_order_checks_llm_error_before_runtime_error():
    import inspect

    from llm import LLMError

    source = inspect.getsource(main)
    llm_at = source.find("except LLMError:")
    runtime_at = source.find("except (RuntimeError, ValueError)")
    assert llm_at != -1 and runtime_at != -1
    assert llm_at < runtime_at
    assert issubclass(LLMError, RuntimeError)


def test_repair_model_must_differ_from_the_reviewer(tmp_path, monkeypatch):
    ra, run = _executor_fixture(tmp_path, monkeypatch)
    assert run.repairer.model != run.reviewer.model
    monkeypatch.setenv("DEEPSEEK_MODEL", run.repairer.model)
    run.args.output = tmp_path / "same-model"
    with pytest.raises(ValueError, match="different models"):
        ra.Reproduction(run.args)
