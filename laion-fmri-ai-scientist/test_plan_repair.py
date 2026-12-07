"""Focused checks for bounded planning repairs."""

import copy
import json

import pytest

from reproduce_agent import Reproduction, apply_plan_edits, repair_context, repair_paths, validate_plan


def base_plan():
    return {
        "claims": [{"id": "c1", "source": "paper p.2", "prediction": "response differs",
                    "primary_metric": "response_difference"}],
        "rois": [], "conditions": ["A", "B"], "preprocessing_chain": ["train_only_scaling"],
        "paper_code_conflicts": [], "undisclosed_assumptions": [],
        "response_source": "none", "statistics": [], "data_access": {}, "checks": [],
    }


def fake_run(tmp_path, replies):
    paper = tmp_path / "paper.md"
    paper.write_text("PAGE 1\nMethods: compare A and B.\n", encoding="utf-8")
    run = Reproduction.__new__(Reproduction)
    run.root = tmp_path
    run.paper_path = paper
    run.figure_paths = []
    run.assets = {}
    run.laion_vision = None
    run.spec = "PROJECT RULES"
    run.plan_checklist = "CHECK PLAN"
    run.kimi, run.repairer, run.reviewer = object(), object(), object()
    run.retry_count = 0
    calls = []

    def model(client, messages, **kwargs):
        calls.append((client, messages))
        expected, answer = replies.pop(0)
        assert client is expected(run)
        return {"content": json.dumps(answer)}

    run.model = model
    return run, calls


def test_schema_error_uses_small_model_and_local_edit(tmp_path):
    invalid = base_plan()
    invalid["checks"] = ["invalid name"]
    replies = [
        (lambda run: run.kimi, invalid),
        (lambda run: run.repairer, {"instruction": "Rename checks to valid identifiers"}),
        (lambda run: run.kimi, {"edits": [{"path": ["checks"], "value": ["valid_name"]}]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    plan, _ = run.plan_and_audit()
    assert plan["checks"] == ["valid_name"]
    assert "invalid name" in calls[1][1][1]["content"]
    assert "Paper:" not in calls[2][1][1]["content"]
    assert "response_difference" not in calls[2][1][1]["content"]
    assert calls[2][1][1]["content"].count("invalid name") >= 1
    assert not replies


def test_review_returns_only_located_issues_for_local_edit(tmp_path):
    initial = base_plan()
    replies = [
        (lambda run: run.kimi, copy.deepcopy(initial)),
        (lambda run: run.reviewer, {"verdict": "REVISE", "blocking_issues": [{
            "issue": "Scale before splitting", "paths": ["preprocessing_chain"],
            "why": "leaks test information", "fix": "Fit scaler on training data",
            "evidence_ref": "paper p.2",
        }]}),
        (lambda run: run.kimi, {"edits": [{"path": ["preprocessing_chain"],
                                           "value": ["split_first", "train_only_scaling"]}]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    plan, _ = run.plan_and_audit()
    assert plan["preprocessing_chain"] == ["split_first", "train_only_scaling"]
    request = json.loads(calls[2][1][1]["content"])
    assert request["allowed_fields"] == [{"path": ["preprocessing_chain"],
                                          "value": ["train_only_scaling"]}]
    assert request["issues"][0]["fix"] == "Fit scaler on training data"
    assert "paper p.2" in request["issues"][0]["evidence_ref"]
    assert not replies


def test_repair_rejects_changes_outside_reviewed_fields():
    plan = base_plan()
    assert repair_paths("statistics[0].alternative is invalid", {"statistics": [{}]}) == [["statistics", 0]]
    plan["claims"][0]["id"] = "C1_encoding"
    assert repair_paths("Claim C1_encoding: invalid metric", plan) == [["claims", 0]]
    with pytest.raises(ValueError, match="outside reviewed fields"):
        apply_plan_edits(plan, [{"path": ["claims", 0, "prediction"], "value": "changed"}],
                         [["checks"]])


def test_ten_claim_review_keeps_eight_accepted_claims(tmp_path):
    initial = base_plan()
    initial["claims"] = [
        {"id": f"c{i}", "source": f"paper p.{i}", "prediction": f"prediction {i}",
         "primary_metric": f"metric_{i}"} for i in range(10)
    ]
    before = copy.deepcopy(initial)
    replies = [
        (lambda run: run.kimi, initial),
        (lambda run: run.reviewer, {"verdict": "REVISE", "blocking_issues": [
            {"issue": "First error", "paths": ["claims[1]"], "fix": "Revise claim one"},
            {"issue": "Second error", "paths": ["claims[7]"], "fix": "Revise claim seven"},
        ]}),
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims", 1, "prediction"], "value": "revised one"},
            {"path": ["claims", 7, "prediction"], "value": "revised seven"},
        ]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    plan, _ = run.plan_and_audit()
    assert len(plan["claims"]) == 10
    assert [plan["claims"][i] for i in range(10) if i not in (1, 7)] == [
        before["claims"][i] for i in range(10) if i not in (1, 7)]
    assert plan["claims"][1]["prediction"] == "revised one"
    assert plan["claims"][7]["prediction"] == "revised seven"
    request = json.loads(calls[2][1][1]["content"])
    assert [field["path"] for field in request["allowed_fields"]] == [["claims", 1], ["claims", 7]]
    assert not replies


def test_interrupted_review_resumes_from_the_ten_claim_draft(tmp_path):
    initial = base_plan()
    initial["claims"] = [
        {"id": f"c{i}", "source": "paper", "prediction": f"original {i}",
         "primary_metric": f"metric_{i}"} for i in range(10)
    ]
    review = {"verdict": "REVISE", "blocking_issues": [
        {"issue": "Revise two claims", "paths": ["claims[1]", "claims[7]"],
         "fix": "Correct their predictions"}]}
    first, _ = fake_run(tmp_path, [
        (lambda run: run.kimi, copy.deepcopy(initial)),
        (lambda run: run.reviewer, review),
    ])
    with pytest.raises(IndexError):
        first.plan_and_audit()
    checkpoint = json.loads((tmp_path / "planning.state.json").read_text())
    assert checkpoint["plan"]["claims"] == initial["claims"]
    assert checkpoint["feedback"]["paths"] == [["claims", 1], ["claims", 7]]

    second, calls = fake_run(tmp_path, [
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims", 1, "prediction"], "value": "fixed one"},
            {"path": ["claims", 7, "prediction"], "value": "fixed seven"},
        ]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ])
    result, _ = second.plan_and_audit()
    assert len(result["claims"]) == 10
    assert [result["claims"][i] for i in range(10) if i not in (1, 7)] == [
        initial["claims"][i] for i in range(10) if i not in (1, 7)]
    assert result["claims"][1]["prediction"] == "fixed one"
    assert result["claims"][7]["prediction"] == "fixed seven"
    assert calls[0][0] is second.kimi
    assert not (tmp_path / "planning.state.json").exists()


def test_revision_of_locked_plan_starts_from_all_existing_claims(tmp_path):
    initial = base_plan()
    initial["claims"] = [
        {"id": f"c{i}", "source": "paper", "prediction": f"original {i}",
         "primary_metric": f"metric_{i}"} for i in range(10)
    ]
    first, _ = fake_run(tmp_path, [
        (lambda run: run.kimi, copy.deepcopy(initial)),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ])
    first.plan_and_audit()
    second, calls = fake_run(tmp_path, [
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims", 1, "prediction"], "value": "fixed one"}]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ])
    result, _ = second.plan_and_audit("claims[1].prediction needs correction")
    assert len(result["claims"]) == 10
    assert [result["claims"][i] for i in range(10) if i != 1] == [
        initial["claims"][i] for i in range(10) if i != 1]
    assert result["claims"][1]["prediction"] == "fixed one"
    assert calls[0][0] is second.kimi


def test_root_claim_edit_can_append_but_cannot_rewrite_accepted_claims():
    plan = base_plan()
    plan["claims"] = [
        {"id": f"c{i}", "source": "paper", "prediction": f"prediction {i}",
         "primary_metric": f"metric_{i}"} for i in range(10)
    ]
    new_claim = {"id": "c10", "source": "paper", "prediction": "new prediction",
                 "primary_metric": "metric_10"}
    updated = apply_plan_edits(plan, [{"path": ["claims"], "append": [new_claim]}], [["claims"]])
    assert updated["claims"][:10] == plan["claims"]
    assert updated["claims"][10] == new_claim
    assert repair_context(plan, [["claims"]])[0]["value"] == {
        "existing_claim_ids": [f"c{i}" for i in range(10)], "count": 10,
    }
    rewritten = copy.deepcopy(updated["claims"])
    rewritten[0]["prediction"] = "silent change"
    with pytest.raises(ValueError, match="unreviewed claim c0"):
        apply_plan_edits(plan, [{"path": ["claims"], "value": rewritten}], [["claims"]])


def test_untracked_untestable_claims_cannot_pass_plan_validation():
    plan = base_plan()
    plan["untestable_claims"] = [{"id": "u1", "reason_not_testable": "no voxel data"}]
    with pytest.raises(ValueError, match="outside the results contract"):
        validate_plan(plan)
    assert repair_paths("plan.untestable_claims must move into plan.claims", plan) == [
        ["untestable_claims"], ["claims"]]


def test_untracked_claim_is_appended_without_rewriting_existing_claim(tmp_path):
    initial = base_plan()
    initial["untestable_claims"] = [{"id": "u1", "source": "paper figure 2",
                                     "claim": "voxel map", "reason_not_testable": "no voxels"}]
    existing = copy.deepcopy(initial["claims"][0])
    replies = [
        (lambda run: run.kimi, initial),
        (lambda run: run.repairer, {"instruction": "Append u1 to claims and clear untestable_claims"}),
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims"], "append": [{"id": "u1", "source": "paper figure 2",
                "prediction": "Voxel map needs unavailable voxel data.",
                "primary_metric": "voxel_map_result"}]},
            {"path": ["untestable_claims"], "value": []},
        ]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    result, _ = run.plan_and_audit()
    assert result["claims"] == [existing, {"id": "u1", "source": "paper figure 2",
        "prediction": "Voxel map needs unavailable voxel data.",
        "primary_metric": "voxel_map_result"}]
    assert result["untestable_claims"] == []
    request = json.loads(calls[2][1][1]["content"])
    assert request["allowed_fields"][1]["value"]["existing_claim_ids"] == ["c1"]
    assert not replies


def test_planning_can_repair_beyond_three_submissions(tmp_path):
    invalid = base_plan()
    invalid["checks"] = ["bad name"]
    replies = [(lambda run: run.kimi, invalid)]
    for value in ("still bad", "again bad", "valid_name"):
        replies.extend([
            (lambda run: run.repairer, {"instruction": "Use a valid check identifier"}),
            (lambda run: run.kimi, {"edits": [{"path": ["checks"], "value": [value]}]}),
        ])
    replies.append((lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}))

    run, calls = fake_run(tmp_path, replies)
    plan, _ = run.plan_and_audit()

    assert plan["checks"] == ["valid_name"]
    assert sum(client is run.kimi for client, _ in calls) == 4
    assert (tmp_path / "plan.invalid-3.json").is_file()
    assert (tmp_path / "audit.attempt-4.json").is_file()
    assert not replies


def test_per_item_local_repairs_then_full_review_without_reinvoking_small_model(tmp_path):
    draft = base_plan()
    draft.pop("seeds", None)
    draft["conditions"] = {"subjects": ["sub-01"], "rois": ["V1v"]}
    draft["claims"] = [{
        "id": "C1_encoding", "source": "paper p.2",
        "prediction": "CLIP outperforms ResNet50.",
        "primary_metric": "Mean high-level R2 difference across subjects.",
    }]
    draft["untestable_claims"] = [
        {"id": "U1_voxels", "source": "Fig. 1c", "claim": "79% voxelwise R2",
         "reason_not_testable": "Only ROI means are mounted."},
    ]
    replies = [
        (lambda run: run.kimi, draft),
        # 1) conditions dict -> list via small model + local edit
        (lambda run: run.repairer, {"instruction": "Wrap conditions dict in a list"}),
        (lambda run: run.kimi, {"edits": [
            {"path": ["conditions"], "value": [{"subjects": ["sub-01"], "rois": ["V1v"]}]},
        ]}),
        # 2) prose primary_metric -> short identifier via small model + local edit
        (lambda run: run.repairer, {"instruction": "Use a short metric identifier for C1_encoding"}),
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims", 0, "prediction"],
             "value": "CLIP outperforms ResNet50. Metric mean_hl_r2_diff: mean high-level R2 diff."},
            {"path": ["claims", 0, "primary_metric"], "value": "mean_hl_r2_diff"},
        ]}),
        # 3) untestable_claims -> appended to claims via small model + local edit
        (lambda run: run.repairer, {"instruction": "Append U1_voxels to claims and clear untestable_claims"}),
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims"], "append": [{
                "id": "U1_voxels", "source": "Fig. 1c",
                "prediction": "Not testable: 79% voxelwise R2 requires unavailable voxel data.",
                "primary_metric": "voxelwise_max_r2",
            }]},
            {"path": ["untestable_claims"], "value": []},
        ]}),
        # All items now pass Python validation -> goes straight to full Reviewer (NOT small model!)
        (lambda run: run.reviewer, {"verdict": "REVISE", "blocking_issues": [{
            "issue": "Missing Fig. 1b cross-model embedding similarity claim",
            "paths": ["claims", "seeds.pair_sampling"],
            "why": "Executable feature-only claim omitted",
            "fix": "Append c8_embedding_similarity to claims and declare seeds.pair_sampling",
            "evidence_ref": "Fig. 1b",
        }]}),
        # Reviewer REVISE goes directly to Kimi (no small model call)
        (lambda run: run.kimi, {"edits": [
            {"path": ["claims"], "append": [{
                "id": "c8_embedding_similarity", "source": "Fig. 1b",
                "prediction": "CLIP and ResNet50 pairwise image similarities correlate positively.",
                "primary_metric": "pair_similarity_pearson_r",
            }]},
            {"path": ["seeds", "pair_sampling"], "value": 20231114},
        ]}),
        # Passes Python validation -> full Reviewer returns PASS -> locked!
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    locked, _ = run.plan_and_audit()
    assert [c["id"] for c in locked["claims"]] == [
        "C1_encoding", "U1_voxels", "c8_embedding_similarity",
    ]
    assert locked["claims"][0]["primary_metric"] == "mean_hl_r2_diff"
    assert locked["seeds"] == {"pair_sampling": 20231114}
    assert locked["untestable_claims"] == []
    assert sum(client is run.repairer for client, _ in calls) == 3
    assert sum(client is run.reviewer for client, _ in calls) == 2
    assert (tmp_path / "plan.locked.json").is_file()
    assert not (tmp_path / "planning.state.json").exists()
    assert not replies


def test_repair_paths_claim_id_brackets_custom_roots_and_bounded_edit_errors(tmp_path):
    plan = base_plan()
    plan["claims"] = [
        {"id": "C1_encoding", "source": "p1", "prediction": "pred1", "primary_metric": "m1"},
        {"id": "C2_variance", "source": "p2", "prediction": "pred2", "primary_metric": "m2"},
    ]
    plan["split_rule"] = "random 80/20"
    assert repair_paths("claims[C2_variance].prediction", plan) == [["claims", 1]]
    assert repair_paths("claims.C1_encoding", plan) == [["claims", 0]]
    assert repair_paths("split_rule", plan) == [["split_rule"]]

    bad_nt = copy.deepcopy(plan)
    bad_nt["claims"][1]["primary_metric"] = "not_testable"
    with pytest.raises(ValueError, match="do not set primary_metric.*not_testable"):
        validate_plan(bad_nt)

    empty_claims = copy.deepcopy(plan)
    empty_claims["claims"] = []
    with pytest.raises(ValueError) as info:
        validate_plan(empty_claims)
    assert repair_paths(str(info.value), empty_claims) == [["claims"]]

    # Repeated bad edits do not accumulate unbounded duplicate error items
    invalid = base_plan()
    invalid["checks"] = ["bad check"]
    replies = [
        (lambda run: run.kimi, invalid),
        (lambda run: run.repairer, {"instruction": "Fix check identifier"}),
        (lambda run: run.kimi, {"edits": []}),
        (lambda run: run.kimi, {"edits": [{"path": ["claims", 0, "prediction"], "value": "illegal"}]}),
        (lambda run: run.kimi, {"edits": [{"path": ["checks"], "value": ["good_check"]}]}),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    result, _ = run.plan_and_audit()
    assert result["checks"] == ["good_check"]
    retry_payload = json.loads(calls[4][1][1]["content"])
    assert len(retry_payload["issues"]) == 2
    assert not replies


def test_planning_prompt_declares_list_types_and_repair_edge_cases(tmp_path):
    # 1) Planning system prompt explicitly declares array/list types for conditions/statistics/etc.
    initial = base_plan()
    replies = [
        (lambda run: run.kimi, copy.deepcopy(initial)),
        (lambda run: run.reviewer, {"verdict": "PASS", "blocking_issues": []}),
    ]
    run, calls = fake_run(tmp_path, replies)
    run.plan_and_audit()
    planner_system = calls[0][1][0]["content"]
    assert "conditions [str|object]" in planner_system
    assert "preprocessing_chain [str]" in planner_system
    assert "Optional statistics" in planner_system and "JSON list of objects" in planner_system

    # 2) repair_paths handles hyphenated claim IDs cleanly
    hyphen_plan = base_plan()
    hyphen_plan["claims"][0]["id"] = "c1-clip-encoding"
    assert repair_paths("claims[c1-clip-encoding].prediction", hyphen_plan) == [["claims", 0]]
    assert repair_paths("Claim c1-clip-encoding: invalid metric", hyphen_plan) == [["claims", 0]]

    # 3) apply_plan_edits raises ValueError (not AttributeError) when appending to non-list claims
    bad_claims = base_plan()
    bad_claims["claims"] = {"c1": "not a list"}
    with pytest.raises(ValueError, match="not a list"):
        apply_plan_edits(bad_claims, [{"path": ["claims"], "append": [{"id": "c2"}]}], [["claims"]])

    # 4) legacy execute accepts FitStageFailure object without JSON/concat TypeError
    from reproduce_agent import FitStageFailure

    legacy = Reproduction.__new__(Reproduction)
    legacy.root = tmp_path / "legacy_run"
    legacy.work = legacy.root / "execution"
    legacy.code = legacy.root / "candidate"
    legacy.work.mkdir(parents=True)
    legacy.code.mkdir(parents=True)
    legacy.execution_mode = "legacy"
    legacy.assets = {}
    legacy.inputs = {}
    legacy.laion_vision = None
    legacy.spec = "SPEC"
    legacy.retry_count = 0
    legacy.args = type("Args", (), {"turns": 1, "context_bytes": 96_000})()
    legacy.kimi = type("K", (), {"last_usage": {}})()
    captured = {}

    def fake_model(_client, messages, **_kwargs):
        captured["user"] = messages[1]["content"]
        raise RuntimeError("stop after prompt build")

    legacy.model = fake_model
    with pytest.raises(RuntimeError, match="stop after prompt build"):
        legacy.execute(initial, repair_note=FitStageFailure("fit stage boom"))
    assert "fit stage boom" in captured["user"]

    # 5) dispatch rejects non-dict arguments and non-string/non-int parameter types cleanly
    with pytest.raises(ValueError, match="Unknown tool or incorrect arguments"):
        legacy.dispatch("write_file", ["not", "a", "dict"], initial)
    with pytest.raises(ValueError, match="write_file.content must be a string"):
        legacy.dispatch("write_file", {"path": "a.py", "content": {"bad": 1}}, initial)
    with pytest.raises(ValueError, match="read_file.start must be an integer"):
        legacy.dispatch("read_file", {"path": "a.py", "start": True, "end": 5}, initial)
