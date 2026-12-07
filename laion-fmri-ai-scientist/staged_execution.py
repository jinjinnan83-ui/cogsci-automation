"""Host orchestration of the fit and dependent analysis tasks."""

import fcntl
import json

from beads_host import open_host_beads
from llm import LLMContextLimit
from repo_contract import lock_repo_contract
from reproduce_agent import (STAGED_EXECUTION_CONTEXT_BYTES, FitStageFailure, atomic_json, execution_messages,
                             file_map, read_json, sha256_file, verify_statistical_events)
from stage_review import ModelEndpoint, invalidate_task_and_propagate_stale, review_promote_and_freeze, resume_staged_transactions
from task_staging import prepare_scheduled_task_session


_READ_ONLY_TOOLS = frozenset({"read_file", "search_code"})
_MAX_READONLY_STREAK = 4


def _coder_client(run):
    if getattr(run, "stage_coder", None) is not None:
        return run.stage_coder
    return run.reviewer if getattr(run, "staged_coder", "deepseek") == "deepseek" else run.kimi


def _reviewer_client(run):
    if getattr(run, "stage_reviewer", None) is not None:
        return run.stage_reviewer
    return run.kimi if getattr(run, "staged_coder", "deepseek") == "deepseek" else run.reviewer


def task_graph(plan):
    claims = [claim["id"] for claim in plan["claims"]]
    slices = [{"source": "plan", "selector": "claim:" + cid} for cid in claims]
    return {"tasks": [
        {"id": "fit", "kind": "fit_artifacts", "title": "Fit models and freeze intermediate data",
         "claims": [], "checks": [], "depends_on": [], "contract_slices": slices,
         "owned_files": ["fit/reproduce.sh", "fit/model.py", "fit/helpers.py"]},
        {"id": "analysis", "title": "Verify statistics and produce result tables and figures",
         "claims": claims, "checks": plan.get("checks", []), "depends_on": ["fit"], "contract_slices": slices,
         "owned_files": ["reproduce.sh", "analysis.py", "figures.py"]},
    ]}


def promote(run, store, lease):
    coder = _coder_client(run)
    rev = _reviewer_client(run)
    executor = ModelEndpoint(role="executor", hostname=coder.hostname, model=coder.model)
    reviewer = ModelEndpoint(role="reviewer", hostname=rev.hostname, model=rev.model)

    def review(endpoint, messages):
        header = dict(messages[0])
        header["content"] += (
            f"\nReviewer identity: reviewer_host={endpoint.hostname!r}, reviewer_model={endpoint.model!r}. "
            "Return reviewer_host, reviewer_model, and bound_hashes verbatim in your JSON reply. "
            "Fit is an intermediate artifact review; "
            "analysis owns the complete smoke table, checks and figures."
        )
        return run.model(rev, [header, *messages[1:]], json_output=True)

    return review_promote_and_freeze(run.root, lease, executor=executor, reviewer=reviewer,
                                     beads_store=store, assets=run.assets, complete_fn=review)


def implement(run, store, plan, task, feedback):
    tid = task["id"]

    def runner(code, output, shards, mode, *, read_only):
        if tid == "fit":
            return run.run_container(code / "fit", output, shards, mode, read_only=True)
        frozen = read_json(run.work / "freeze_manifest.json")["files"]["fit/reproduce.sh"]
        report = run.work / "leases" / (frozen["lease_id"] + ".test_report.json")
        if sha256_file(report) != frozen["bound_hashes"]["test_report_sha256"]:
            raise ValueError("Frozen fit check report changed")
        execution = read_json(report)["execution"]
        fit_out = run.root / execution["out_dir"]
        if file_map(fit_out) != execution["out_artifacts"]:
            raise ValueError("Frozen fit check artifacts changed")
        result = run.run_analysis(code, output, shards, mode, fit_out)
        if not result["exit_code"]:
            verify_statistical_events(output / "guards.json", plan)
        return result

    instruction = (
        "You are the coding agent for this stage; the coordinator/reviewer will inspect your patch after you submit. "
        "Your newly owned files start absent in staging—do NOT probe nonexistent owned files or /support/primitives.py "
        "with read_file (use the primitives list in the spec below). Single-file write cap is 64 KB; split helper "
        "code across your owned files (e.g., fit/helpers.py for fit) if a script approaches 50 KB. "
        "Workflow: write your files with stage_write_file/stage_edit_blocks -> run stage_run_check ONCE to execute "
        "static guards and the isolated sandbox `check` run and inspect real output/errors -> fix any error -> "
        "as soon as stage_run_check returns CHECK_PASSED, immediately call submit_stage_patch (do NOT loop read_file "
        "to desk-check). "
        "Both stages accept check and full. fit/reproduce.sh runs from the fit directory mounted at /code. "
        "It writes reusable fit evidence (per subject, ROI, model, split and provenance) to /out. "
        "For check use cheap fixtures compatible with the same downstream statistics (keep the locked number "
        "of statistical units such as all n subjects/ROIs required by plan.statistics; speed up check by "
        "subsampling images/folds/alpha grid rather than dropping subjects). Use supported loaders in both "
        "modes to register guards. Do NOT call primitives.record_analysis_check in fit; leave all named "
        "analysis checks to analysis.py, exporting any evidence they need. "
        "Downstream reproduce.sh reads fit evidence at /fit, verifies and records every declared plan.checks "
        "item with an explicit literal string call primitives.record_analysis_check('<check_name>', passed) "
        "(no dynamic loop over variable names), and writes /out/smoke.csv or /out/results.csv "
        "(claim_id,metric,value) and required figures. "
        "If any row uses metric='not_testable', also write /out/not_testable_evidence.json with "
        "{\"claims\": {\"<claim_id>\": {\"kind\": \"missing_asset_path\"|\"unmounted_asset\"|\"missing_contract_feature\", "
        "\"asset\": \"<asset_name>\", \"target\": \"<relative_path_or_feature>\"}}} (omit target only for unmounted_asset). "
        "Exercise locked statistics in both modes, including paired_inference for exact_sign_flip. "
        "Owned files: " + json.dumps(task["owned_files"]) + "\n" + run.spec
        + "\nEnvironment: " + json.dumps(run.environment_note(plan), ensure_ascii=False)
        + "\nLocked plan: " + json.dumps({k: v for k, v in plan.items() if k != "claims"}, ensure_ascii=False) + "\n" + feedback
    )
    reads = [f"inputs/{asset}" for asset, paths in plan.get("data_access", {}).items() if paths]
    if tid == "analysis":
        reads.append("fit/")
    session = prepare_scheduled_task_session(
        run.root, beads_store=store, task_id=tid, objective=task["title"],
        dynamic_instruction=instruction, read_set=reads,
        allow_overwrite=task["owned_files"], assets=run.assets, container_runner=runner,
    )
    prefix = session["prompt"]["messages"]
    turns = []
    lease = session["lease"].lease_id
    log = run.work / (lease + ".turns.json")
    budget = run.work / "staged_turns.json"
    used = read_json(budget)["used"] if budget.exists() else 0
    raw_ctx = getattr(run.args, "context_bytes", None)
    context = raw_ctx if isinstance(raw_ctx, int) and raw_ctx > 0 else STAGED_EXECUTION_CONTEXT_BYTES
    coder = _coder_client(run)
    readonly_streak = 0
    for number in range(used, run.args.turns):
        atomic_json(budget, {"used": number + 1})
        for attempt in range(3):
            messages = execution_messages(
                prefix,
                turns,
                context,
                nudge="Call tools (stage_write_file, stage_run_check, or submit_stage_patch) until promoted and frozen.",
            )
            if readonly_streak >= _MAX_READONLY_STREAK:
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            f"You spent {readonly_streak} consecutive turns only reading/searching without "
                            "writing, running stage_run_check, or submitting. Stop re-reading files: "
                            "immediately write/edit your staged code, call stage_run_check to run a real check, "
                            "or call submit_stage_patch."
                        ),
                    },
                ]
            try:
                reply = run.model(coder, messages, tools=session["tools"])
                break
            except LLMContextLimit:
                if attempt == 2 or messages == prefix:
                    raise
                context = max(len(json.dumps(prefix, ensure_ascii=False).encode()) + 256, context // 2)
        results = []
        turns.append({"reply": reply, "results": results})
        atomic_json(log, turns)
        calls = reply.get("tool_calls") or []
        turn_tool_names = [call["function"]["name"] for call in calls if isinstance(call, dict) and isinstance(call.get("function"), dict)]
        if turn_tool_names and all(name in _READ_ONLY_TOOLS for name in turn_tool_names):
            readonly_streak += 1
        else:
            readonly_streak = 0
        for call in calls:
            try:
                raw_args = call["function"]["arguments"]
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                result = session["gateway"].dispatch(call["function"]["name"], parsed_args)
                if result.get("stage_status") == "VALIDATED_AWAITING_REVIEW":
                    result = promote(run, store, lease)
            except (KeyError, ValueError, PermissionError, OSError, TypeError, IndexError) as exc:
                result = {"error": str(exc)}
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
            atomic_json(log, turns)
            if result.get("status") == "promoted_frozen":
                return

    raise RuntimeError(f"Task {tid} exhausted its execution turn budget")


def execute_stages(run, plan, repair_note=""):
    with (run.work / "scheduler.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _execute_stages(run, plan, repair_note)


def _execute_stages(run, plan, repair_note):
    lock_repo_contract(run.root, assets=run.assets, plan=plan)
    graph = task_graph(plan)
    store = open_host_beads(run.root)
    store.import_initial_code_plan(plan, graph)
    for lease in resume_staged_transactions(run.root, store):
        result = promote(run, store, lease)
        if not result["ok"]:
            raise RuntimeError(f"Could not finish pending promotion: {result}")
    view = store.read_only_view()
    done = run.root / "execution.done.json"
    for attempt in range(3):
        if repair_note and view.get_task("analysis")["status"] == "frozen":
            target = "fit" if isinstance(repair_note, FitStageFailure) else "analysis"
            invalidate_task_and_propagate_stale(run.root, target, beads_store=store, reason=str(repair_note))
            done.unlink(missing_ok=True)
        for task in graph["tasks"]:
            tid = task["id"]
            status = view.get_task(tid)["status"]
            if status == "frozen":
                continue
            if status in {"stale", "blocked"}:
                store.transition_task(tid, "open", note="Repair after invalidation")
            implement(run, store, plan, task, str(repair_note))
        code = file_map(run.code)
        manifest = read_json(run.work / "freeze_manifest.json")["files"]
        if code != {path: entry["sha256"] for path, entry in manifest.items()}:
            raise ValueError("Candidate contains code outside the reviewed freeze manifest")
        if done.exists() and read_json(done).get("code") == code:
            return
        run.known_code = code
        try:
            result = run.dispatch("run_experiment", {}, plan)
            if result["exit_code"]:
                raise ValueError(result["tail"])
            return
        except ValueError as exc:
            repair_note = exc
            if attempt == 2:
                raise
