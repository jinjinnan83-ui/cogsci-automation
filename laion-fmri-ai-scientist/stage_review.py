"""T04-C review packet, heterogeneous review, directory promotion, and freeze.

Reuses the existing final-review checklist and `clean_verify` evidence keys
(`plan`, `design_resolution`, `rows`, `guards`, `frozen_source`). Diff text is
host `difflib` output kept as audit evidence. Promotion copies the staged directory;
it does not replay the diff. Only the host Beads store can freeze a task.
"""
from __future__ import annotations

import collections
import contextlib
import copy
import datetime
import difflib
import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from beads_host import BeadsPermissionError, HostBeadsStore, finalize_pending_split
from llm import LLMError
from repo_contract import (
    ROOT,
    atomic_json,
    canonical_sha256,
    read_json,
    sha256_file,
)
from stage_validation import (
    _load_reproduce_agent_module,
    _local_file_map,
    compute_task_contract_slices_hash,
    evaluate_ready_for_full,
    verify_objective_not_testable_evidence,
    verify_submission_evidence_hashes,
)

FOUR_HASH_KEYS = (
    "candidate_tree_sha256",
    "diff_sha256",
    "test_report_sha256",
    "contract_slices_sha256",
)
TECHNICAL_DECISIONS = frozenset({
    "implementation_error",
    "interface_error",
    "parse_failure",
    "contract_misread",
    "timeout",
    "guess",
    "technical_failure",
})
_SUMMARY_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+|%)")
_SOURCE_SUFFIXES = {".py", ".sh", ".r", ".R", ".jl", ".m"}
_SOURCE_CHAR_BUDGET = 240_000
_OPEN_TXN_STATES = frozenset({"prepared", "backed_up", "installed"})

# Appended to the existing FINAL_REVIEW checklist. It does not replace that contract.
BINDING_ADDENDUM = """
# 宿主绑定（T04-C）
PASS 必须在 JSON 里包含 `bound_hashes`，四项与证据包完全一致：`candidate_tree_sha256`、`diff_sha256`、`test_report_sha256`、`contract_slices_sha256`。缺任何一项，或与证据包不一致，宿主都拒绝这次 PASS。
同时返回 `reviewer_host` 与 `reviewer_model`，填你自己的审查端身份。执行端不能给自己的产物签发 PASS。
若 `rows` 里有 `metric` 为 `not_testable` 的主张，必须逐条给出 `not_testable_confirmations`（`claim_id`、`decision`、`kind`、`asset`、`target`、`evidence_sha256`）。只有证据包里的客观资产缺失或不匹配成立时，`decision` 才能是 `objective_data_boundary`。不能用整个任务的一句 PASS 代替逐条确认。
代码写错、接口调错、解析失败、未理解契约、超时或猜测时，`decision` 分别使用 `implementation_error`、`interface_error`、`parse_failure`、`contract_misread`、`timeout`、`guess`。宿主会记为 `technical_failure`，不会晋升。
`grade` 与 `summary` 仍遵守终审词表；`summary` 不得手写数字。
"""


class ReviewRejected(Exception):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status: str = "rejected",
        issues: Sequence[str] | None = None,
        bound_hashes: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.status = status
        self.issues = [str(item).strip() for item in (issues or []) if str(item).strip()]
        self.bound_hashes = dict(bound_hashes) if isinstance(bound_hashes, dict) else None


class ReviewerUnavailable(RuntimeError):
    """DeepSeek could not review. The host must not substitute the executor."""


class FreezeViolation(PermissionError):
    """A frozen accepted path was opened for modification."""


class PromotionError(Exception):
    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class PromotionInterrupted(Exception):
    """Test seam: the process stops after a durable journal write. Recovery replays it."""


class ModelEndpoint:
    """Identity of one side of the Kimi / DeepSeek split. Not a Beads capability."""

    def __init__(self, *, role: str, hostname: str, model: str) -> None:
        if not isinstance(role, str) or not isinstance(hostname, str) or not isinstance(model, str):
            raise ValueError("Model endpoint role, hostname, and model must be strings")
        self.role = role.strip().lower()
        self.hostname = hostname.strip().lower()
        self.model = model.strip()
        if not self.role or not self.hostname or not self.model:
            raise ValueError("Model endpoint role, hostname, and model must be non-empty")

    def as_dict(self) -> dict:
        return {"role": self.role, "hostname": self.hostname, "model": self.model}


def _provider_family(endpoint: ModelEndpoint) -> str:
    model = endpoint.model.lower()
    host = endpoint.hostname.lower()
    if "kimi" in model or "moonshot" in model:
        return "kimi"
    if "deepseek" in model:
        return "deepseek"
    if "kimi" in host or "moonshot" in host:
        return "kimi"
    if "deepseek" in host:
        return "deepseek"
    return "other"


def assert_heterogeneous_review(executor: ModelEndpoint, reviewer: ModelEndpoint | None) -> None:
    """Require strict cross-provider heterogeneous review (Kimi <-> DeepSeek). Self-review is forbidden."""
    if not isinstance(executor, ModelEndpoint):
        raise ReviewRejected("SELF_REVIEW_FORBIDDEN", "Executor endpoint is missing")
    if reviewer is None:
        raise ReviewRejected(
            "REVIEWER_UNAVAILABLE",
            "Heterogeneous reviewer is unavailable; silent self-review is forbidden",
        )
    if not isinstance(reviewer, ModelEndpoint):
        raise ReviewRejected("SELF_REVIEW_FORBIDDEN", "Reviewer endpoint is not a model identity")
    exec_family = _provider_family(executor)
    rev_family = _provider_family(reviewer)
    if executor.role != "executor" or exec_family not in {"kimi", "deepseek"}:
        raise ReviewRejected("SELF_REVIEW_FORBIDDEN", "Executor must be a valid Kimi or DeepSeek execution endpoint")
    if reviewer.role != "reviewer" or rev_family not in {"kimi", "deepseek"}:
        raise ReviewRejected(
            "SELF_REVIEW_FORBIDDEN",
            "Reviewer must be a valid heterogeneous review endpoint; the executor cannot PASS its own work",
        )
    if exec_family == rev_family:
        raise ReviewRejected(
            "SELF_REVIEW_FORBIDDEN",
            "Generation and review require distinct provider families (Kimi <-> DeepSeek)",
        )
    if executor.hostname == reviewer.hostname or executor.model.lower() == reviewer.model.lower():
        raise ReviewRejected(
            "SELF_REVIEW_FORBIDDEN",
            "Generation and review require distinct provider hosts and model families",
        )


def deepseek_complete(client):
    """Adapt the existing DeepSeek `LLMClient.complete` JSON call. Refuses the executor role."""

    def _call(endpoint: ModelEndpoint, messages: list) -> dict:
        if not isinstance(endpoint, ModelEndpoint) or endpoint.role != "reviewer":
            raise ReviewRejected(
                "SELF_REVIEW_FORBIDDEN",
                "Refusing to ask the executor to PASS its own staged tree",
            )
        return _load_reproduce_agent_module().json_object(client.complete(messages, json_output=True))

    return _call


def render_host_unified_diff(
    candidate_dir: Path,
    staging_dir: Path,
    touched: Sequence[str],
) -> str:
    """Same host `difflib` bytes `submit_stage_patch` persists. Audit only; never applied."""
    chunks: list[str] = []
    for rel_p in touched:
        new_text = (staging_dir / rel_p).read_text(encoding="utf-8")
        base_file = candidate_dir / rel_p
        if base_file.is_file():
            old_raw = base_file.read_text(encoding="utf-8")
            old_lines = [ln if ln.endswith("\n") else ln + "\n" for ln in old_raw.splitlines(keepends=True)]
            fromfile = f"a/{rel_p}"
        else:
            old_lines = []
            fromfile = "/dev/null"
        new_lines = [ln if ln.endswith("\n") else ln + "\n" for ln in new_text.splitlines(keepends=True)]
        chunks.append("".join(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=f"b/{rel_p}")))
    return "\n".join(chunk.rstrip("\n") for chunk in chunks if chunk).rstrip("\n") + "\n"


def _tree_hash(root: Path) -> str:
    if not root.exists():
        return canonical_sha256({})
    return canonical_sha256(_local_file_map(root))


def _leases_dir(run_root: Path) -> Path:
    return run_root / "execution" / "leases"


def _submission_path(run_root: Path, lease_id: str) -> Path:
    return _leases_dir(run_root) / f"{lease_id}.submission.json"


def _review_path(run_root: Path, lease_id: str) -> Path:
    return _leases_dir(run_root) / f"{lease_id}.review.json"


def _packet_path(run_root: Path, lease_id: str) -> Path:
    return _leases_dir(run_root) / f"{lease_id}.review_packet.json"


def _journal_dir(run_root: Path) -> Path:
    return run_root / "execution" / "promotion"


def _journal_path(run_root: Path, lease_id: str) -> Path:
    return _journal_dir(run_root) / f"{lease_id}.txn.json"


def _freeze_manifest_path(run_root: Path) -> Path:
    return run_root / "execution" / "freeze_manifest.json"


def _stale_events_path(run_root: Path) -> Path:
    return run_root / "execution" / "stale_events.json"


def _stale_transaction_path(run_root: Path) -> Path:
    return run_root / "execution" / "stale_invalidation.txn.json"


def _pending_stale_transaction(run_root: Path) -> dict | None:
    path = _stale_transaction_path(run_root)
    if path.is_symlink():
        raise FreezeViolation("Stale invalidation journal is a symlink")
    if not path.is_file():
        return None
    transaction = read_json(path)
    if not isinstance(transaction, dict) or transaction.get("state") not in {"pending", "committed"}:
        raise FreezeViolation("Stale invalidation journal is invalid")
    return transaction if transaction["state"] == "pending" else None


def _load_submission(run_root: Path, lease_id: str) -> tuple[Path, dict, dict]:
    sub_path = _submission_path(run_root, lease_id)
    if not sub_path.is_file():
        raise ReviewRejected("SUBMISSION_MISSING", f"No submission manifest for lease {lease_id}")
    sub = read_json(sub_path)
    if sub.get("lease_id") != lease_id:
        raise ReviewRejected("SUBMISSION_MISSING", "Submission lease_id does not match the requested lease")
    lease_doc = read_json(_leases_dir(run_root) / f"{lease_id}.json")
    return sub_path, sub, lease_doc


def _four_from_verified(verified: Mapping[str, str]) -> dict[str, str]:
    return {
        "candidate_tree_sha256": verified["staged_tree_hash"],
        "diff_sha256": verified["diff_sha256"],
        "test_report_sha256": verified["test_report_sha256"],
        "contract_slices_sha256": verified["contract_slices_sha256"],
    }


def _verify_four_before_promotion(run_root: Path, lease_id: str) -> dict[str, str]:
    try:
        verified = verify_submission_evidence_hashes(_submission_path(run_root, lease_id))
    except (OSError, ValueError, KeyError) as exc:
        raise ReviewRejected("HASH_BINDING_REJECTED", str(exc)) from exc
    if not verified.get("verified"):
        raise ReviewRejected("HASH_BINDING_REJECTED", "Host could not recompute the submission hashes")
    return _four_from_verified(verified)


def _checklist() -> str:
    text = (ROOT / "prompts" / "expert_checklist.md").read_text(encoding="utf-8")
    _plan_part, final_part = _load_reproduce_agent_module().split_checklist(text)
    return final_part + "\n" + BINDING_ADDENDUM.strip() + "\n"


def _source_map(
    staging_dir: Path,
    *,
    priority_files: Sequence[str] | None = None,
) -> tuple[dict[str, str], dict[str, dict]]:
    candidates: list[tuple[str, Path, int]] = []
    for path in sorted(staging_dir.rglob("*")):
        if not path.is_file() or path.suffix not in _SOURCE_SUFFIXES:
            continue
        rel = path.relative_to(staging_dir).as_posix()
        candidates.append((rel, path, path.stat().st_size))

    if priority_files is None:
        files: dict[str, str] = {}
        total = 0
        for rel, path, size in candidates:
            if total + size > _SOURCE_CHAR_BUDGET:
                raise ReviewRejected(
                    "SOURCE_TOO_LARGE",
                    f"Staged analysis source exceeds the {_SOURCE_CHAR_BUDGET // 1000} KB review limit",
                )
            files[rel] = path.read_text(encoding="utf-8")
            total += size
        return files, {}

    priority_set = {Path(p).as_posix() for p in priority_files}
    primary = [item for item in candidates if item[0] in priority_set]
    secondary = [item for item in candidates if item[0] not in priority_set]

    files = {}
    omitted: dict[str, dict] = {}
    total = 0
    for rel, path, size in primary:
        if total + size > _SOURCE_CHAR_BUDGET:
            raise ReviewRejected(
                "SOURCE_TOO_LARGE",
                f"Staged task source exceeds the {_SOURCE_CHAR_BUDGET // 1000} KB review limit",
            )
        files[rel] = path.read_text(encoding="utf-8")
        total += size

    for rel, path, size in secondary:
        if total + size > _SOURCE_CHAR_BUDGET:
            omitted[rel] = {"bytes": size, "sha256": sha256_file(path)}
            continue
        files[rel] = path.read_text(encoding="utf-8")
        total += size

    return files, omitted


def _evidence_records(out_dir: Path, claim_ids: Sequence[str]) -> list[dict]:
    ev_path = out_dir / "not_testable_evidence.json"
    if not ev_path.is_file():
        return []
    document = read_json(ev_path)
    claims = document.get("claims") if isinstance(document, dict) else None
    if not isinstance(claims, dict):
        return []
    records = []
    for claim_id in claim_ids:
        spec = claims.get(claim_id)
        if not isinstance(spec, dict):
            continue
        records.append({
            "claim_id": claim_id,
            "kind": spec.get("kind"),
            "asset": spec.get("asset"),
            "target": spec.get("target"),
            "evidence_sha256": canonical_sha256(spec),
        })
    return records


def build_stage_review_packet(
    run_root: Path | str,
    lease_id: str,
    *,
    assets: Mapping[str, Path | str] | None = None,
    task_checks: Sequence[str] | None = None,
) -> dict:
    """Build the DeepSeek packet from the same evidence keys `clean_verify` already sends."""
    root = Path(run_root).resolve()
    _sub_path, sub, lease_doc = _load_submission(root, lease_id)
    four = _verify_four_before_promotion(root, lease_id)
    staging_dir = Path(lease_doc["staging_dir"])
    plan = read_json(root / "plan.locked.json")
    report = read_json(_leases_dir(root) / sub["test_report_artifact"])
    out_dir = root / report["execution"]["out_dir"]
    ra_checks = list(task_checks) if task_checks is not None else list(plan.get("checks") or [])
    scoped = copy.deepcopy(plan)
    scoped["checks"] = ra_checks
    from stage_validation import get_intermediate_stage_info
    stage_info = get_intermediate_stage_info(root, sub["task_id"])
    inter_stage = stage_info is not None and not stage_info["legacy_fit"]
    ra = _load_guard_module()
    try:
        guards = ra.verify_guards(
            out_dir / "guards.json", scoped, full=False, code_dir=staging_dir, intermediate_stage=inter_stage
        )
    except (OSError, ValueError) as exc:
        raise ReviewRejected("GUARD_RECHECK_FAILED", str(exc)) from exc
    smoke_path = out_dir / "smoke.csv"
    if smoke_path.is_file():
        try:
            rows = ra.load_results(smoke_path, plan, full=False)
        except (OSError, ValueError) as exc:
            raise ReviewRejected("OUTPUT_TABLE_SCHEMA_FAILED", str(exc)) from exc
    else:
        rows = []
    nt_ids = [row["claim_id"] for row in rows if row.get("metric") == "not_testable"]
    touched = sorted(set(sub.get("added_files") or []) | set(sub.get("modified_files") or []))
    priority_files = sorted(set(lease_doc.get("write_set") or []) | set(touched))
    frozen_source, omitted_sources = _source_map(staging_dir, priority_files=priority_files)
    diff_text = (_leases_dir(root) / sub["diff_artifact"]).read_text(encoding="utf-8")
    packet = {
        "plan": plan,
        "design_resolution": [],
        "rows": rows,
        "guards": guards,
        "frozen_source": frozen_source,
        "diff_text": diff_text,
        "candidate_tree_role": "staged_tree_pending_promotion",
        "bound_hashes": four,
        "not_testable_evidence": _evidence_records(out_dir, nt_ids),
        "touched_files": touched,
    }
    if omitted_sources:
        packet["omitted_frozen_sources"] = omitted_sources
    if stage_info is not None:
        packet["task_scope"] = "upstream_fit" if stage_info["legacy_fit"] else f"artifact_stage:{sub['task_id']}"
        packet["stage_dir"] = stage_info["stage_dir"]
        packet["intermediate_artifacts"] = {}
        for name, digest in report["execution"]["out_artifacts"].items():
            if name in {"guards.json", "smoke.csv"}:
                continue
            path = out_dir / name
            artifact = {"sha256": digest, "bytes": path.stat().st_size}
            if len(packet["intermediate_artifacts"]) < 12 and path.suffix.lower() in {".csv", ".json", ".tsv", ".txt"}:
                with path.open("rb") as handle:
                    artifact["preview"] = handle.read(1024).decode("utf-8", errors="replace")
            packet["intermediate_artifacts"][name] = artifact
    # `assets` is a host input for the objective check below, not a second packet schema.
    packet["objective_not_testable"] = verify_objective_not_testable_evidence(
        rows,
        out_dir=out_dir,
        plan=plan,
        assets={key: Path(value) for key, value in (assets or {}).items()},
        run_root=root,
    )
    return packet


def _load_guard_module():
    return _load_reproduce_agent_module()


def review_messages(packet: Mapping[str, object]) -> list[dict]:
    return [
        {"role": "system", "content": _checklist()},
        {"role": "user", "content": json_object_text(packet)},
    ]


def json_object_text(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _coerce_reply(raw: object) -> dict:
    if isinstance(raw, dict) and "verdict" in raw:
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("content"), str):
        return _load_reproduce_agent_module().json_object(raw)
    raise ReviewRejected("REVIEW_CONTRACT_REJECTED", "Reviewer reply is not the final-review JSON object")


def _require_bound_hashes(reply: Mapping[str, object], expected: Mapping[str, str]) -> None:
    raw = reply.get("bound_hashes")
    if not isinstance(raw, dict):
        raise ReviewRejected(
            "HASH_BINDING_REJECTED",
            "PASS is missing bound_hashes; a verdict alone cannot authorize promotion",
        )
    for key in FOUR_HASH_KEYS:
        if key not in raw:
            raise ReviewRejected("HASH_BINDING_REJECTED", f"PASS is missing bound hash {key}")
        if raw[key] != expected[key]:
            raise ReviewRejected(
                "HASH_BINDING_REJECTED",
                f"PASS bound {key} does not match the host recomputation",
            )


def _require_reply_identity(reply: Mapping[str, object], reviewer: ModelEndpoint, executor: ModelEndpoint) -> None:
    host = str(reply.get("reviewer_host") or "").strip().lower()
    model = str(reply.get("reviewer_model") or "").strip()
    if host != reviewer.hostname or model.lower() != reviewer.model.lower():
        raise ReviewRejected(
            "REVIEW_IDENTITY_UNBOUND",
            "PASS reviewer identity does not match the designated heterogeneous reviewer endpoint",
        )
    if host == executor.hostname or model.lower() == executor.model.lower():
        raise ReviewRejected("SELF_REVIEW_FORBIDDEN", "PASS names the executor as its own reviewer")


def final_review_shape_error(reply: Mapping[str, object], rows: Sequence[Mapping[str, object]], plan: Mapping[str, object]) -> str | None:
    """Same qualitative PASS constraints `Reproduction.clean_verify` applies to DeepSeek."""
    if reply.get("verdict") != "PASS":
        return "verdict is not PASS"
    grade = reply.get("grade")
    summary = reply.get("summary")
    not_testable = sum(row.get("metric") == "not_testable" for row in rows)
    claim_count = len(plan.get("claims") or [])
    if grade not in _load_reproduce_agent_module().VERDICTS:
        return "grade is outside the final-review vocabulary"
    if not_testable and grade == "fully":
        return "not_testable rows cannot be graded fully"
    if not_testable >= claim_count and grade != "unclear":
        return "every locked claim is not_testable, so grade must be unclear"
    if not isinstance(summary, str) or not summary.strip():
        return "summary is empty"
    if _SUMMARY_NUMBER_RE.search(summary):
        return "summary contains a handwritten number"
    return None


def adjudicate_not_testable(
    *,
    rows: Sequence[Mapping[str, object]],
    out_dir: Path,
    plan: Mapping[str, object],
    assets: Mapping[str, Path] | None,
    run_root: Path,
    confirmations: object,
) -> dict:
    """Δ7: objective asset evidence and a claim-bound DeepSeek confirmation. Neither one is enough."""
    audit = verify_objective_not_testable_evidence(
        rows, out_dir=out_dir, plan=plan, assets=assets, run_root=run_root,
    )
    items = confirmations if isinstance(confirmations, list) else None
    if not audit["has_not_testable"]:
        if items:
            raise ReviewRejected(
                "DELTA7_UNEXPECTED_CONFIRMATION",
                "Reviewer confirmed not_testable for a task whose rows do not use that metric",
            )
        return {
            "has_not_testable": False,
            "objective_evidence_verified": True,
            "accepted": True,
            "confirmed_claims": [],
        }
    by_id: dict[str, dict] = {}
    if items is None:
        by_id = {}
    else:
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("claim_id"), str):
                raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "not_testable confirmation is missing claim_id")
            if item["claim_id"] in by_id:
                raise ReviewRejected("DELTA7_UNBOUND_CLAIM", f"Duplicate confirmation for {item['claim_id']}")
            by_id[item["claim_id"]] = item
    nt_ids = [row["claim_id"] for row in rows if row.get("metric") == "not_testable"]
    for claim_id, item in by_id.items():
        if claim_id not in nt_ids:
            raise ReviewRejected(
                "DELTA7_UNBOUND_CLAIM",
                f"Confirmation for {claim_id} does not match a not_testable row",
            )
        if item.get("decision") in TECHNICAL_DECISIONS:
            raise ReviewRejected(
                "TECHNICAL_FAILURE",
                f"Claim {claim_id} is {item.get('decision')}; not_testable is refused and the task is a technical_failure",
                status="technical_failure",
            )
    if not audit["objective_evidence_verified"]:
        raise ReviewRejected(
            "DELTA7_OBJECTIVE_EVIDENCE_FAILED",
            "Objective asset evidence failed; a DeepSeek PASS cannot create not_testable: "
            + "; ".join(audit["issues"]),
        )
    records = {record["claim_id"]: record for record in _evidence_records(out_dir, nt_ids)}
    if set(by_id) != set(nt_ids):
        raise ReviewRejected(
            "DELTA7_UNBOUND_CLAIM",
            f"PASS did not bind every not_testable claim; expected {sorted(nt_ids)}, got {sorted(by_id)}",
        )
    for claim_id in nt_ids:
        item = by_id[claim_id]
        record = records.get(claim_id)
        if record is None:
            raise ReviewRejected("DELTA7_UNBOUND_CLAIM", f"Claim {claim_id} has no hashed asset evidence")
        if item.get("decision") != "objective_data_boundary":
            raise ReviewRejected(
                "DELTA7_UNBOUND_CLAIM",
                f"Claim {claim_id} decision {item.get('decision')!r} is not a bound objective data boundary",
            )
        for field in ("kind", "asset", "target", "evidence_sha256"):
            if item.get(field) != record[field]:
                raise ReviewRejected(
                    "DELTA7_UNBOUND_CLAIM",
                    f"Claim {claim_id} field {field} does not match the host asset evidence",
                )
    return {
        "has_not_testable": True,
        "objective_evidence_verified": True,
        "accepted": True,
        "confirmed_claims": list(nt_ids),
    }


def assert_path_mutable(run_root: Path | str, rel_path: str) -> None:
    path = _freeze_manifest_path(Path(run_root))
    if not path.exists():
        return
    try:
        document = read_json(path)
    except (OSError, ValueError) as exc:
        raise FreezeViolation(f"Freeze manifest unreadable; refusing mutation of {rel_path!r}") from exc
    files = document.get("files") if isinstance(document, dict) else None
    if not isinstance(files, dict):
        raise FreezeViolation("Freeze manifest is invalid; refusing mutation")
    if rel_path in files:
        raise FreezeViolation(f"Frozen path {rel_path!r} cannot be modified after acceptance")


def _read_manifest(run_root: Path) -> dict:
    path = _freeze_manifest_path(run_root)
    if not path.is_file():
        return {"version": 1, "files": {}}
    document = read_json(path)
    if not isinstance(document, dict) or not isinstance(document.get("files"), dict):
        raise FreezeViolation("Freeze manifest is invalid")
    return document


def _write_freeze(
    run_root: Path,
    *,
    task_id: str,
    lease_id: str,
    file_hashes: Mapping[str, str],
    bound_hashes: Mapping[str, str],
) -> None:
    document = _read_manifest(run_root)
    for rel_path, digest in file_hashes.items():
        current = document["files"].get(rel_path)
        if isinstance(current, dict) and current.get("sha256") not in {None, digest}:
            raise FreezeViolation(f"Frozen path {rel_path!r} already holds a different accepted hash")
        document["files"][rel_path] = {
            "sha256": digest,
            "task_id": task_id,
            "lease_id": lease_id,
            "bound_hashes": dict(bound_hashes),
        }
    atomic_json(_freeze_manifest_path(run_root), document)


def _drop_freeze_lease(run_root: Path, lease_id: str) -> None:
    path = _freeze_manifest_path(run_root)
    if not path.is_file():
        return
    document = _read_manifest(run_root)
    document["files"] = {
        rel: meta
        for rel, meta in document["files"].items()
        if not (isinstance(meta, dict) and meta.get("lease_id") == lease_id)
    }
    atomic_json(path, document)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_journal(run_root: Path, journal: dict) -> None:
    path = _journal_path(run_root, journal["lease_id"])
    atomic_json(path, journal)
    _fsync_dir(path.parent)


def _load_journal(run_root: Path, lease_id: str) -> dict | None:
    path = _journal_path(run_root, lease_id)
    if not path.is_file():
        return None
    return read_json(path)


def _iter_journals(run_root: Path) -> list[dict]:
    directory = _journal_dir(run_root)
    if not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.txn.json")):
        found.append(read_json(path))
    return found


def _remove_tree(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _rename_onto_absent(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        raise PromotionError(
            "DIRECTORY_REPLACE_REFUSED",
            f"Refusing os.replace onto existing path {dst}; a non-empty directory is not an atomic overwrite",
        )
    os.replace(src, dst)
    _fsync_dir(dst.parent)


def _assert_same_device(left: Path, right: Path) -> None:
    if left.stat().st_dev != right.stat().st_dev:
        raise PromotionError(
            "NOT_SAME_FILESYSTEM",
            "Promotion requires the incoming tree and candidate parent on the same filesystem",
        )


def _assert_no_symlinks(root: Path) -> None:
    if root.is_symlink():
        raise PromotionError("SYMLINK_REJECTED", f"Refusing symlink promotion root {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise PromotionError("SYMLINK_REJECTED", f"Refusing symlink inside promotion tree: {path}")


def _rollback_journal(run_root: Path, journal: dict) -> dict:
    candidate = Path(journal["candidate_dir"])
    incoming = Path(journal["incoming_dir"])
    backup = Path(journal["backup_dir"])
    previous = journal["previous_tree_hash"]
    had_previous = bool(journal["had_previous"])
    if backup.exists():
        if candidate.exists() or candidate.is_symlink():
            _remove_tree(candidate)
        _rename_onto_absent(backup, candidate)
    elif not had_previous and (candidate.exists() or candidate.is_symlink()):
        _remove_tree(candidate)
    elif had_previous and (not candidate.exists() or _tree_hash(candidate) != previous):
        raise PromotionError(
            "PROMOTION_UNRECOVERABLE",
            "Candidate backup is missing and the live tree is not the pre-promotion tree",
        )
    _remove_tree(incoming)
    journal["state"] = "aborted"
    _save_journal(run_root, journal)
    return journal


def _recover_journal(run_root: Path, journal: dict) -> dict:
    state = journal.get("state")
    if state in {"committed", "aborted"}:
        return journal
    candidate = Path(journal["candidate_dir"])
    incoming = Path(journal["incoming_dir"])
    backup = Path(journal["backup_dir"])
    expected = journal["expected_tree_hash"]
    previous = journal["previous_tree_hash"]
    if state == "prepared":
        backup_ready = backup.exists() and _tree_hash(backup) == previous and not candidate.exists()
        if backup_ready:
            journal["state"] = "backed_up"
            _save_journal(run_root, journal)
            state = "backed_up"
        elif (not journal["had_previous"] and not candidate.exists()) or _tree_hash(candidate) == previous:
            return _rollback_journal(run_root, journal)
        else:
            return _rollback_journal(run_root, journal)
    if state == "backed_up":
        # os.replace(incoming, candidate) is durable before the journal moves to `installed`.
        # A crash in that window leaves the reviewed tree in place and no incoming directory.
        if candidate.exists() and _tree_hash(candidate) == expected:
            if incoming.exists() or incoming.is_symlink():
                if _tree_hash(incoming) != expected:
                    raise PromotionError(
                        "PROMOTION_UNRECOVERABLE",
                        "Candidate already matches the reviewed tree but incoming differs",
                    )
                _remove_tree(incoming)
            journal["state"] = "installed"
            _save_journal(run_root, journal)
            return journal
        incoming_ready = incoming.exists() and _tree_hash(incoming) == expected and not candidate.exists()
        if incoming_ready:
            _rename_onto_absent(incoming, candidate)
            if _tree_hash(candidate) != expected:
                return _rollback_journal(run_root, journal)
            journal["state"] = "installed"
            _save_journal(run_root, journal)
            return journal
        return _rollback_journal(run_root, journal)
    if state == "installed":
        if candidate.exists() and _tree_hash(candidate) == expected:
            return journal
        return _rollback_journal(run_root, journal)
    raise PromotionError("PROMOTION_UNRECOVERABLE", f"Unknown promotion state {state!r}")


def _recover_unlocked(run_root: Path) -> list[dict]:
    if _pending_stale_transaction(run_root):
        raise PromotionError("STALE_INVALIDATION_PENDING", "Finish the pending host stale invalidation before promotion recovery")
    recovered = []
    for journal in _iter_journals(run_root):
        lease_path = _leases_dir(run_root) / f"{journal['lease_id']}.json"
        lease = read_json(lease_path) if lease_path.is_file() else {}
        if lease.get("stale") and journal.get("state") in _OPEN_TXN_STATES:
            recovered.append(_rollback_journal(run_root, journal))
        else:
            recovered.append(_recover_journal(run_root, journal))
    return recovered


def _recover_orphaned_in_progress_tasks_unlocked(
    root: Path,
    store: HostBeadsStore,
    *,
    pending_promotion_tasks: set[str],
    preserved_attempt_leases: Mapping[str, str] | None = None,
) -> None:
    """Reopen in_progress tasks whose worker died before submitting/promoting a lease.

    Preserves leases belonging to verified resumable attempts (`preserved_attempt_leases`)
    while still reopening `in_progress` tasks to `open` so scheduling can resume cleanly.
    """
    leases_dir = _leases_dir(root)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    preserved_map = dict(preserved_attempt_leases or {})
    for issue in store.read_only_view().list_tasks():
        tid = issue["id"]
        if issue.get("status") != "in_progress" or tid in pending_promotion_tasks:
            continue
        keep_lease_id = preserved_map.get(tid)
        if leases_dir.is_dir():
            for lease_path in sorted(leases_dir.glob("*.json")):
                if "." in lease_path.stem or lease_path.is_symlink():
                    continue
                try:
                    doc = read_json(lease_path)
                except (OSError, ValueError):
                    continue
                if (
                    isinstance(doc, dict)
                    and doc.get("lease_id")
                    and doc.get("task_id") == tid
                    and doc.get("lease_id") != keep_lease_id
                    and not doc.get("stale")
                ):
                    doc["stale"] = True
                    doc["stale_reason"] = "orphaned_in_progress_recovery"
                    doc["recovered_at"] = now_iso
                    atomic_json(lease_path, doc)
        store.transition_task(
            tid,
            "open",
            note=(
                f"Recovered in_progress task with active attempt {keep_lease_id}"
                if keep_lease_id
                else "Recovered orphaned in_progress task after restart"
            ),
            actor="host",
        )


def resume_staged_transactions(root: Path, store: HostBeadsStore) -> list[str]:
    """Return installed leases whose review must finish before issuing new leases."""
    root = root.resolve()
    _require_host("host", store, root)
    with _serial_lock(root):
        finalize_pending_split(root, store)
        _resume_stale_invalidation_unlocked(root, store)
        journals = _recover_unlocked(root)
        _finish_pending_frozen_promotions(root, store, skip_lease_id="")
        live_tasks = {t["id"]: t for t in store.read_only_view().list_tasks()}
        pending_leases = [
            j["lease_id"]
            for j in journals
            if j["state"] == "installed"
            and j["task_id"] in live_tasks
            and live_tasks[j["task_id"]]["status"] != "frozen"
        ]
        pending_promotion_tasks = {
            j["task_id"]
            for j in journals
            if j["lease_id"] in pending_leases
        }
        from host_execution import reconcile_host_state_unlocked

        reconciled = reconcile_host_state_unlocked(
            root, store, pending_promotion_tasks=pending_promotion_tasks
        )
        _recover_orphaned_in_progress_tasks_unlocked(
            root,
            store,
            pending_promotion_tasks=pending_promotion_tasks,
            preserved_attempt_leases=reconciled["preserved_leases"],
        )
        return pending_leases


def recover_incomplete_promotions(run_root: Path | str) -> list[dict]:
    """Restart hook: finish a backed-up install or roll an incomplete copy back to the old candidate."""
    root = Path(run_root).resolve()
    with _serial_lock(root):
        return _recover_unlocked(root)


@contextlib.contextmanager
def _serial_lock(run_root: Path) -> Iterator[None]:
    directory = _journal_dir(run_root)
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "serial.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _paths_for(candidate: Path, lease_id: str) -> tuple[Path, Path]:
    parent = candidate.parent
    return parent / f".candidate-incoming-{lease_id}", parent / f".candidate-backup-{lease_id}"


def _promote_unlocked(
    *,
    run_root: Path,
    candidate_dir: Path,
    staging_dir: Path,
    lease_id: str,
    task_id: str,
    expected_tree_hash: str,
    fault_at: str | None,
) -> dict:
    lease_path = _leases_dir(run_root) / f"{lease_id}.json"
    if lease_path.is_file():
        lease = read_json(lease_path)
        if lease.get("stale") or lease.get("stage_status") == "STALE_INVALIDATED":
            raise PromotionError("STALE_INVALIDATED", f"Lease {lease_id} was invalidated")
    own = _load_journal(run_root, lease_id)
    if own and own.get("state") == "committed" and _tree_hash(candidate_dir) == expected_tree_hash:
        return {"state": "committed", "candidate_tree_sha256": expected_tree_hash, "resumed": True}
    if own and own.get("state") == "installed" and _tree_hash(candidate_dir) == expected_tree_hash:
        return {"state": "installed", "candidate_tree_sha256": expected_tree_hash, "resumed": True}
    for other in _iter_journals(run_root):
        if other.get("lease_id") != lease_id and other.get("state") in _OPEN_TXN_STATES:
            raise PromotionError(
                "PROMOTION_BUSY",
                f"Directory promotion for {other.get('lease_id')} is still open; MVP runs one task at a time",
            )
    if own and own.get("state") in _OPEN_TXN_STATES:
        raise PromotionError("PROMOTION_BUSY", f"Lease {lease_id} already has an open promotion journal")

    _assert_no_symlinks(staging_dir)
    if _tree_hash(staging_dir) != expected_tree_hash:
        raise PromotionError("HASH_BINDING_REJECTED", "Staging tree hash changed before promotion")
    incoming, backup = _paths_for(candidate_dir, lease_id)
    if incoming.exists() or backup.exists():
        raise PromotionError("PROMOTION_BUSY", "A promotion sibling path is already present")
    _assert_same_device(staging_dir, candidate_dir.parent)
    had_previous = candidate_dir.exists()
    journal = {
        "version": 1,
        "state": "prepared",
        "lease_id": lease_id,
        "task_id": task_id,
        "candidate_dir": str(candidate_dir),
        "incoming_dir": str(incoming),
        "backup_dir": str(backup),
        "expected_tree_hash": expected_tree_hash,
        "previous_tree_hash": _tree_hash(candidate_dir),
        "had_previous": had_previous,
    }
    try:
        _save_journal(run_root, journal)
        if fault_at == "after_prepared_before_copy":
            raise PromotionInterrupted(fault_at)
        shutil.copytree(staging_dir, incoming, symlinks=False, copy_function=shutil.copy2)
        _assert_no_symlinks(incoming)
        _assert_same_device(incoming, candidate_dir.parent)
        if _tree_hash(incoming) != expected_tree_hash:
            raise PromotionError("HASH_BINDING_REJECTED", "Incoming copy does not match the reviewed tree hash")
        if fault_at == "after_prepared":
            raise PromotionInterrupted(fault_at)
        if had_previous:
            _rename_onto_absent(candidate_dir, backup)
        journal["state"] = "backed_up"
        _save_journal(run_root, journal)
        if fault_at == "after_backed_up":
            raise PromotionInterrupted(fault_at)
        if candidate_dir.exists() or candidate_dir.is_symlink():
            raise PromotionError(
                "DIRECTORY_REPLACE_REFUSED",
                "Candidate path is still present after backup; refusing to overwrite a directory",
            )
        _rename_onto_absent(incoming, candidate_dir)
        if _tree_hash(candidate_dir) != expected_tree_hash:
            raise PromotionError("HASH_BINDING_REJECTED", "Installed candidate tree hash mismatch")
        journal["state"] = "installed"
        _save_journal(run_root, journal)
        if fault_at == "after_installed":
            raise PromotionInterrupted(fault_at)
    except PromotionInterrupted:
        raise
    except Exception:
        current = _load_journal(run_root, lease_id)
        if current and current.get("state") not in {"committed", "aborted"}:
            _rollback_journal(run_root, current)
        raise
    return {"state": "installed", "candidate_tree_sha256": expected_tree_hash, "resumed": False}


def _finalize_unlocked(run_root: Path, lease_id: str) -> dict:
    journal = _load_journal(run_root, lease_id)
    if journal is None:
        raise PromotionError("PROMOTION_UNRECOVERABLE", "Missing promotion journal at finalize")
    if journal["state"] == "committed":
        return journal
    if journal["state"] != "installed":
        raise PromotionError("PROMOTION_UNRECOVERABLE", f"Cannot finalize promotion state {journal['state']}")
    candidate = Path(journal["candidate_dir"])
    if _tree_hash(candidate) != journal["expected_tree_hash"]:
        raise PromotionError("HASH_BINDING_REJECTED", "Refusing to commit a candidate tree whose hash drifted")
    backup = Path(journal["backup_dir"])
    if backup.exists():
        _remove_tree(backup)
        _fsync_dir(backup.parent)
    journal["state"] = "committed"
    _save_journal(run_root, journal)
    return journal


def promote_candidate_directory(
    *,
    run_root: Path | str,
    candidate_dir: Path | str,
    staging_dir: Path | str,
    lease_id: str,
    task_id: str,
    expected_tree_hash: str,
    finalize: bool = True,
    fault_at: str | None = None,
) -> dict:
    """Directory transaction on one filesystem: journal, backup, install, optional commit."""
    root = Path(run_root).resolve()
    with _serial_lock(root):
        _recover_unlocked(root)
        result = _promote_unlocked(
            run_root=root,
            candidate_dir=Path(candidate_dir),
            staging_dir=Path(staging_dir),
            lease_id=lease_id,
            task_id=task_id,
            expected_tree_hash=expected_tree_hash,
            fault_at=fault_at,
        )
        if finalize and result["state"] == "installed":
            _finalize_unlocked(root, lease_id)
            result["state"] = "committed"
        return result


def finalize_promotion(run_root: Path | str, lease_id: str) -> dict:
    root = Path(run_root).resolve()
    with _serial_lock(root):
        if _pending_stale_transaction(root):
            raise PromotionError(
                "STALE_INVALIDATION_PENDING",
                "Finish the pending host stale invalidation before promotion finalization",
            )
        return _finalize_unlocked(root, lease_id)


def _truncate(text: str, limit: int = 800) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 15] + "...[truncated]"


def _result(ok: bool, *, promoted: bool, frozen: bool, status: str, error_code: str | None = None, summary: str = "", extra: dict | None = None) -> dict:
    body = {
        "ok": ok,
        "promoted": promoted,
        "frozen": frozen,
        "status": status,
        "stage_status": "PROMOTED_FROZEN" if ok else status.upper(),
    }
    if error_code:
        body["error_code"] = error_code
    if summary:
        body["failure_summary"] = _truncate(summary)
    if extra:
        body.update(extra)
    return body


def _write_review_record(run_root: Path, lease_id: str, record: dict) -> None:
    atomic_json(_review_path(run_root, lease_id), record)


def _mark_submission(run_root: Path, sub_path: Path, sub: dict, *, promoted: bool, frozen: bool) -> None:
    updated = dict(sub)
    updated["promoted"] = promoted
    updated["frozen"] = frozen
    if promoted and frozen:
        updated["stage_status"] = "PROMOTED_FROZEN"
        updated["pending_gates"] = []
    atomic_json(sub_path, updated)


def _reviewed_delta7_records(root: Path, lease_id: str, prior: Mapping[str, object]) -> dict[str, dict]:
    delta7 = prior.get("delta7")
    if not isinstance(delta7, dict) or not delta7.get("accepted") or not delta7.get("confirmed_claims"):
        return {}
    packet_path = _packet_path(root, lease_id)
    if packet_path.is_symlink():
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Refusing symlinked review packet")
    packet_bytes = packet_path.read_bytes()
    if hashlib.sha256(packet_bytes).hexdigest() != prior.get("packet_sha256"):
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Review packet changed before Δ7 publication")
    packet = json.loads(packet_bytes)
    reviewed = {item["claim_id"]: item for item in packet.get("not_testable_evidence", [])}
    claim_ids = delta7["confirmed_claims"]
    if any(claim_id not in reviewed for claim_id in claim_ids):
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Confirmed claim is missing from the review packet")
    return {claim_id: reviewed[claim_id] for claim_id in claim_ids}


def _preflight_delta7(
    root: Path, lease_id: str, sub: Mapping[str, object], prior: Mapping[str, object],
) -> dict[str, dict]:
    if _delta7_confirmation_path(root).is_symlink():
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Refusing symlinked delta7_confirmations.json")
    reviewed = _reviewed_delta7_records(root, lease_id, prior)
    if reviewed:
        out_dir = _report_out_dir(root, sub)
        live = {item["claim_id"]: item for item in _evidence_records(out_dir, list(reviewed))}
        if live != reviewed:
            raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Objective evidence changed after review")
    return reviewed


def _finish_frozen_promotion(
    root: Path,
    lease_id: str,
    sub_path: Path,
    sub: dict,
    prior: dict,
    four: Mapping[str, str],
) -> None:
    """Finish idempotent records after Beads has made the freeze irrevocable."""
    reviewed = _reviewed_delta7_records(root, lease_id, prior)
    records = prior.get("delta7_records")
    if records is None:
        records = reviewed
    elif records != reviewed:
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Saved Δ7 evidence does not match the review packet")
    _publish_delta7_records(
        root, records=records, candidate_tree_sha256=four["candidate_tree_sha256"], lease_id=lease_id,
    )
    updated = dict(prior)
    updated.update(promoted=True, frozen=True, status="promoted_frozen")
    _write_review_record(root, lease_id, updated)
    _mark_submission(root, sub_path, sub, promoted=True, frozen=True)
    journal = _load_journal(root, lease_id)
    if journal and journal.get("state") == "installed":
        _finalize_unlocked(root, lease_id)


def _pending_frozen_result(exc: Exception, four: Mapping[str, str], task_id: str) -> dict:
    return _result(
        False, promoted=True, frozen=True, status="commit_pending",
        error_code=("PROMOTION_IO_ERROR" if isinstance(exc, OSError)
                    else getattr(exc, "error_code", "PROMOTION_COMPLETION_ERROR")),
        summary=str(exc),
        extra={"bound_hashes": dict(four), "task_id": task_id},
    )


def _finish_pending_frozen_promotions(
    root: Path, beads_store: HostBeadsStore, *, skip_lease_id: str,
) -> None:
    """Clear installed journals whose Beads freeze already committed."""
    for journal in _iter_journals(root):
        if journal.get("state") != "installed" or journal.get("lease_id") == skip_lease_id:
            continue
        task_id = journal["task_id"]
        if beads_store.read_only_view().get_task(task_id)["status"] != "frozen":
            continue
        lease_id = journal["lease_id"]
        sub_path, sub, lease_doc = _load_submission(root, lease_id)
        prior_path = _review_path(root, lease_id)
        prior = read_json(prior_path) if prior_path.is_file() else None
        four = prior.get("bound_hashes") if isinstance(prior, dict) else None
        if (
            not isinstance(prior, dict)
            or not prior.get("accepted")
            or not isinstance(four, dict)
            or sub.get("task_id") != task_id
            or sub.get("staged_tree_hash") != journal["expected_tree_hash"]
            or four.get("candidate_tree_sha256") != journal["expected_tree_hash"]
            or _tree_hash(Path(lease_doc["candidate_dir"])) != journal["expected_tree_hash"]
        ):
            raise PromotionError("PROMOTION_UNRECOVERABLE", f"Frozen promotion {lease_id} has inconsistent evidence")
        if (
            sub.get("diff_sha256") != four.get("diff_sha256")
            or sub.get("test_report_sha256") != four.get("test_report_sha256")
            or sub.get("contract_slices_sha256") != four.get("contract_slices_sha256")
            or sha256_file(_leases_dir(root) / sub["diff_artifact"]) != four["diff_sha256"]
            or sha256_file(_leases_dir(root) / sub["test_report_artifact"]) != four["test_report_sha256"]
        ):
            raise PromotionError("HASH_BINDING_REJECTED", f"Frozen promotion {lease_id} evidence drifted")
        _slice_rows, live_slices = compute_task_contract_slices_hash(
            root, task_id, lease_doc.get("contract_hashes") or {},
        )
        if live_slices != four["contract_slices_sha256"]:
            raise PromotionError("HASH_BINDING_REJECTED", f"Frozen promotion {lease_id} contract drifted")
        _finish_frozen_promotion(root, lease_id, sub_path, sub, prior, four)


def _require_host(actor: str, beads_store: object, run_root: Path) -> None:
    if not isinstance(actor, str) or actor.strip().lower() != "host":
        raise BeadsPermissionError(
            f"Actor {actor!r} cannot review, promote, or freeze; only the host writes Beads"
        )
    if not isinstance(beads_store, HostBeadsStore):
        raise BeadsPermissionError("Review and freeze require the host Beads store, not a model-held handle")
    if beads_store.run_root != run_root:
        raise BeadsPermissionError("Host Beads store belongs to a different run_root")


def _task_checks(beads_store: HostBeadsStore, task_id: str) -> list[str]:
    task = beads_store.read_only_view().get_task(task_id)
    return list((task.get("metadata") or {}).get("checks") or [])


def _delta7_confirmation_path(run_root: Path) -> Path:
    return run_root / "execution" / "delta7_confirmations.json"


def _report_out_dir(root: Path, sub: Mapping[str, object]) -> Path:
    report = read_json(_leases_dir(root) / str(sub["test_report_artifact"]))
    return root / report["execution"]["out_dir"]


def publish_verified_delta7(
    run_root: Path,
    *,
    out_dir: Path,
    claim_ids: Sequence[str],
    candidate_tree_sha256: str,
    lease_id: str,
) -> None:
    """Persist claim-bound Δ7 confirmations for `evaluate_ready_for_full` to read.

    Only claims that already passed `adjudicate_not_testable` are written. The record repeats
    the evidence hash and the reviewed tree hash so a later full-experiment check can reject
    a stale or rewritten file.
    """
    if not claim_ids:
        return
    records = {item["claim_id"]: item for item in _evidence_records(out_dir, claim_ids)}
    for claim_id in claim_ids:
        if claim_id not in records:
            raise ReviewRejected("DELTA7_UNBOUND_CLAIM", f"Claim {claim_id} has no evidence record to publish")
    _publish_delta7_records(
        run_root, records=records, candidate_tree_sha256=candidate_tree_sha256, lease_id=lease_id,
    )


def _publish_delta7_records(
    run_root: Path,
    *,
    records: Mapping[str, dict],
    candidate_tree_sha256: str,
    lease_id: str,
) -> None:
    if not records:
        return
    path = _delta7_confirmation_path(run_root)
    if path.is_symlink():
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Refusing symlinked delta7_confirmations.json")
    document = {"version": 1, "claims": {}}
    if path.is_file():
        current = read_json(path)
        if isinstance(current, dict) and isinstance(current.get("claims"), dict):
            document = dict(current)
            document["claims"] = dict(current["claims"])
    for claim_id, record in records.items():
        document["claims"][claim_id] = {
            "claim_id": claim_id,
            "decision": "objective_data_boundary",
            "kind": record.get("kind"),
            "asset": record.get("asset"),
            "target": record.get("target"),
            "evidence_sha256": record.get("evidence_sha256"),
            "candidate_tree_sha256": candidate_tree_sha256,
            "lease_id": lease_id,
        }
    atomic_json(path, document)


def _require_ready_for_full(
    root: Path,
    sub: Mapping[str, object],
    code_dir: Path,
    assets: Mapping[str, Path],
    delta7: Mapping[str, object],
) -> dict:
    """Review PASS does not promote a smoke-only tree. Evaluate the T04-B gate before committing."""
    out_dir = _report_out_dir(root, sub)
    from stage_validation import (
        GuardValidationError,
        _resolve_check_scope_files,
        _verify_stage_checks_static_and_runtime,
        get_intermediate_stage_info,
        get_stage_task_spec,
        resolve_dag_check_assignments,
    )

    lease_path = _leases_dir(root) / f"{sub.get('lease_id', '')}.json"
    check_scope_files: list[str] | None = None
    if lease_path.is_file():
        lease_doc = read_json(lease_path)
        if isinstance(lease_doc, dict) and isinstance(lease_doc.get("write_set"), list):
            check_scope_files = [str(p) for p in lease_doc["write_set"]]

    stage_info = get_intermediate_stage_info(root, sub["task_id"])
    if stage_info is not None:
        artifacts = _local_file_map(out_dir)
        if not (artifacts.keys() - {"guards.json", "smoke.csv"}):
            raise ReviewRejected(
                "MISSING_FIT_ARTIFACT",
                f"Stage {sub['task_id']!r} check produced no intermediate data",
            )
        if not stage_info["legacy_fit"]:
            spec = get_stage_task_spec(root, str(sub["task_id"]))
            stage_checks = list((spec or {}).get("checks") or [])
            plan_doc = read_json(root / "plan.locked.json")
            owner_map = None
            try:
                assignments = resolve_dag_check_assignments(root, plan_doc)
                if assignments is not None:
                    owner_map = assignments["owner_by_check"]
            except GuardValidationError:
                owner_map = None
            try:
                _verify_stage_checks_static_and_runtime(
                    code_dir=code_dir,
                    guards_path=out_dir / "guards.json",
                    guards_code_dir=code_dir / stage_info["stage_dir"],
                    plan=plan_doc,
                    task_id=str(sub["task_id"]),
                    stage_checks=stage_checks,
                    scope_files=check_scope_files,
                    intermediate_stage=True,
                    full=False,
                    owner_by_check=owner_map,
                )
            except (GuardValidationError, ValueError, OSError) as exc:
                raise ReviewRejected(
                    "MISSING_STAGE_CHECK_EVIDENCE",
                    f"Stage {sub['task_id']!r} failed assigned check verification: {exc}",
                ) from exc
        return {"ready": False, "fit_artifacts_verified": True, "stage_artifacts_verified": True}
    confirmed_claims = (
        list(delta7["confirmed_claims"])
        if delta7.get("accepted") and delta7.get("confirmed_claims")
        else []
    )
    effective_scope = _resolve_check_scope_files(
        root, code_dir, str(sub["task_id"]), check_scope_files
    )
    ready = evaluate_ready_for_full(
        code_dir=code_dir,
        out_dir=out_dir,
        plan=read_json(root / "plan.locked.json"),
        assets=assets,
        run_root=root,
        verified_delta7_claims=confirmed_claims,
        check_scope_files=effective_scope,
        task_id=str(sub["task_id"]),
        lease_id=str(sub.get("lease_id") or "") or None,
    )
    if not ready["ready"]:
        raise ReviewRejected(
            "NOT_READY_FOR_FULL",
            "Review PASS is not acceptance; ready_for_full is false: "
            + "; ".join(ready["blocking_reasons"]),
        )
    return ready


def _touched_hashes(candidate_dir: Path, sub: Mapping[str, object]) -> dict[str, str]:
    live = _local_file_map(candidate_dir)
    names = sorted(set(sub.get("added_files") or []) | set(sub.get("modified_files") or []))
    missing = [name for name in names if name not in live]
    if missing:
        raise PromotionError("HASH_BINDING_REJECTED", f"Promoted tree is missing reviewed files {missing}")
    return {name: live[name] for name in names}


def review_promote_and_freeze(
    run_root: Path | str,
    lease_id: str,
    *,
    executor: ModelEndpoint,
    reviewer: ModelEndpoint | None,
    complete_fn: Callable | None,
    beads_store: HostBeadsStore,
    assets: Mapping[str, Path | str] | None = None,
    actor: str = "host",
    fault_at: str | None = None,
) -> dict:
    """Host gate after `VALIDATED_AWAITING_REVIEW`. Models never receive Beads write access."""
    root = Path(run_root).resolve()
    _require_host(actor, beads_store, root)
    norm_assets = {key: Path(value).resolve() for key, value in (assets or {}).items()}
    try:
        assert_heterogeneous_review(executor, reviewer)
    except ReviewRejected as exc:
        return _result(False, promoted=False, frozen=False, status=exc.status, error_code=exc.error_code, summary=str(exc))
    if complete_fn is None:
        return _result(
            False, promoted=False, frozen=False, status="rejected",
            error_code="REVIEWER_UNAVAILABLE",
            summary="DeepSeek reviewer is unavailable; silent self-review is forbidden",
        )

    with _serial_lock(root):
        try:
            sub = {}
            four = None
            _resume_stale_invalidation_unlocked(root, beads_store)
            _recover_unlocked(root)
            _finish_pending_frozen_promotions(root, beads_store, skip_lease_id=lease_id)
            sub_path, sub, lease_doc = _load_submission(root, lease_id)
            if (
                lease_doc.get("stale")
                or sub.get("stale")
                or sub.get("stage_status") == "STALE_INVALIDATED"
            ):
                raise ReviewRejected(
                    "STALE_INVALIDATED",
                    f"Submission {lease_id} was invalidated by stale propagation and cannot be promoted",
                )
            task_id = sub["task_id"]
            candidate_dir = Path(lease_doc["candidate_dir"])
            staging_dir = Path(lease_doc["staging_dir"])
            journal = _load_journal(root, lease_id)
            installed = journal is not None and journal.get("state") in {"installed", "committed"}
            if installed:
                four = {
                    "candidate_tree_sha256": sub["staged_tree_hash"],
                    "diff_sha256": sub["diff_sha256"],
                    "test_report_sha256": sub["test_report_sha256"],
                    "contract_slices_sha256": sub["contract_slices_sha256"],
                }
                if _tree_hash(candidate_dir) != four["candidate_tree_sha256"]:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Installed tree does not match the reviewed candidate hash")
                if sha256_file(_leases_dir(root) / sub["diff_artifact"]) != four["diff_sha256"]:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Diff artifact changed after promotion started")
                if sha256_file(_leases_dir(root) / sub["test_report_artifact"]) != four["test_report_sha256"]:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Test report changed after promotion started")
                _slice_rows, live_slices = compute_task_contract_slices_hash(
                    root, task_id, lease_doc.get("contract_hashes") or {},
                )
                if live_slices != four["contract_slices_sha256"]:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Contract slice hash changed after promotion started")
            else:
                if sub.get("stage_status") != "VALIDATED_AWAITING_REVIEW" or sub.get("promoted") or sub.get("frozen"):
                    raise ReviewRejected(
                        "NOT_AWAITING_REVIEW",
                        "Promotion requires a validated submission that is not yet promoted",
                    )
                from host_execution import find_superseding_lease_unlocked

                superseding = find_superseding_lease_unlocked(root, task_id, lease_id)
                if superseding is not None:
                    raise ReviewRejected(
                        "ATTEMPT_LEASE_SUPERSEDED",
                        f"Submission {lease_id} was superseded by active attempt {superseding} and cannot be promoted",
                    )
                four = _verify_four_before_promotion(root, lease_id)

            prior = read_json(_review_path(root, lease_id)) if _review_path(root, lease_id).is_file() else None
            if isinstance(prior, dict) and prior.get("status") == "technical_failure" and prior.get("bound_hashes") == four:
                return _result(
                    False, promoted=False, frozen=False, status="technical_failure",
                    error_code="TECHNICAL_FAILURE",
                    summary=str(prior.get("failure_summary") or "not_testable was rejected as a technical failure"),
                )
            task = beads_store.read_only_view().get_task(task_id)
            reviewed_tree_installed = _tree_hash(candidate_dir) == four["candidate_tree_sha256"]
            if (
                task["status"] == "frozen"
                and isinstance(prior, dict)
                and prior.get("accepted")
                and prior.get("bound_hashes") == four
                and reviewed_tree_installed
            ):
                try:
                    _finish_frozen_promotion(root, lease_id, sub_path, sub, prior, four)
                except (OSError, ReviewRejected, PromotionError, ValueError, KeyError) as exc:
                    return _pending_frozen_result(exc, four, task_id)
                return _result(
                    True, promoted=True, frozen=True, status="promoted_frozen",
                    extra={"bound_hashes": four, "task_id": task_id, "resumed": True},
                )
            if task["status"] == "frozen":
                raise ReviewRejected("ALREADY_FROZEN", "Task is frozen without a hash-bound host review for this tree")
            if task["status"] != "in_progress":
                raise ReviewRejected("NOT_IN_PROGRESS", f"Task status {task['status']!r} cannot be frozen")

            code_for_ready = (
                staging_dir
                if _tree_hash(staging_dir) == four["candidate_tree_sha256"]
                else candidate_dir
            )
            accepted_replay = (
                isinstance(prior, dict)
                and prior.get("accepted") is True
                and prior.get("bound_hashes") == four
            )
            if not accepted_replay:
                packet = build_stage_review_packet(
                    root, lease_id, assets=norm_assets, task_checks=_task_checks(beads_store, task_id),
                )
                if packet["bound_hashes"] != four:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Review packet hashes drifted from the host recomputation")
                atomic_json(_packet_path(root, lease_id), packet)
                packet_sha256 = sha256_file(_packet_path(root, lease_id))
                messages = review_messages(packet)
                assert reviewer is not None
                try:
                    raw_reply = complete_fn(reviewer, messages)
                except ReviewRejected:
                    raise
                except (ReviewerUnavailable, LLMError, TimeoutError, ConnectionError, OSError) as exc:
                    raise ReviewRejected(
                        "REVIEWER_UNAVAILABLE",
                        f"DeepSeek review failed ({exc}); the executor was not asked to self-review",
                    ) from exc
                reply = _coerce_reply(raw_reply)
                _require_reply_identity(reply, reviewer, executor)
                recomputed = _verify_four_before_promotion(root, lease_id)
                if recomputed != four:
                    raise ReviewRejected("HASH_BINDING_REJECTED", "Submission hashes changed during review")
                if reply.get("verdict") == "REVISE":
                    raw_issues = reply.get("issues")
                    if isinstance(raw_issues, list):
                        issues_list = [
                            (
                                json.dumps(item, ensure_ascii=False)
                                if isinstance(item, (dict, list))
                                else str(item).strip()
                            )
                            for item in raw_issues
                            if item is not None and str(item).strip()
                        ]
                    elif raw_issues is not None and str(raw_issues).strip():
                        issues_list = [str(raw_issues).strip()]
                    else:
                        issues_list = []
                    revise_summary = (
                        "; ".join(issues_list)
                        if issues_list
                        else str(reply.get("summary") or "Reviewer returned REVISE without detailed issues").strip()
                    )
                    _write_review_record(root, lease_id, {
                        "lease_id": lease_id,
                        "task_id": task_id,
                        "accepted": False,
                        "status": "rejected",
                        "verdict": "REVISE",
                        "error_code": "REVIEW_REVISE",
                        "issues": issues_list,
                        "summary": _truncate(revise_summary, limit=2400),
                        "failure_summary": _truncate(revise_summary, limit=2400),
                        "bound_hashes": recomputed,
                        "reviewer": reviewer.as_dict(),
                        "executor": executor.as_dict(),
                        "promoted": False,
                        "frozen": False,
                        "packet_sha256": packet_sha256,
                    })
                    raise ReviewRejected(
                        "REVIEW_REVISE",
                        f"Reviewer returned REVISE: {revise_summary}",
                        issues=issues_list,
                        bound_hashes=recomputed,
                    )
                if reply.get("verdict") != "PASS":
                    raise ReviewRejected("REVIEW_CONTRACT_REJECTED", "Final-review verdict must be PASS or REVISE")
                _require_bound_hashes(reply, recomputed)
                out_dir = _report_out_dir(root, sub)
                delta7 = adjudicate_not_testable(
                    rows=packet["rows"],
                    out_dir=out_dir,
                    plan=packet["plan"],
                    assets=norm_assets,
                    run_root=root,
                    confirmations=reply.get("not_testable_confirmations"),
                )
                shape = final_review_shape_error(reply, packet["rows"], packet["plan"])
                if shape:
                    raise ReviewRejected("REVIEW_CONTRACT_REJECTED", shape)
                prior = {
                    "lease_id": lease_id,
                    "task_id": task_id,
                    "accepted": True,
                    "status": "accepted",
                    "verdict": "PASS",
                    "grade": reply.get("grade"),
                    "summary": reply.get("summary"),
                    "bound_hashes": four,
                    "reviewer": reviewer.as_dict(),
                    "executor": executor.as_dict(),
                    "delta7": delta7,
                    "promoted": False,
                    "frozen": False,
                    "packet_sha256": packet_sha256,
                }
            else:
                delta7 = prior.get("delta7") or {}

            try:
                records = _preflight_delta7(root, lease_id, sub, prior)
                ready = _require_ready_for_full(
                    root, sub, code_for_ready, norm_assets,
                    delta7 if isinstance(delta7, dict) else {},
                )
                if prior.get("delta7_records") != records:
                    prior["delta7_records"] = records
                    _write_review_record(root, lease_id, prior)

                promoted = _promote_unlocked(
                    run_root=root,
                    candidate_dir=candidate_dir,
                    staging_dir=staging_dir,
                    lease_id=lease_id,
                    task_id=task_id,
                    expected_tree_hash=four["candidate_tree_sha256"],
                    fault_at=fault_at,
                )
                file_hashes = _touched_hashes(candidate_dir, sub)
                # Invalidation releases every owned file. Rebind unchanged owned
                # files as well, using the whole tree reviewed under the lease.
                owned = beads_store.read_only_view().get_task(task_id)["metadata"]["owned_files"]
                live_map = _local_file_map(candidate_dir)
                file_hashes.update({path: live_map[path] for path in owned if path in live_map})
                _write_freeze(
                    root, task_id=task_id, lease_id=lease_id,
                    file_hashes=file_hashes, bound_hashes=four,
                )
                _preflight_delta7(root, lease_id, sub, prior)
                note = "T04-C host freeze " + " ".join(f"{key}={four[key]}" for key in FOUR_HASH_KEYS)
                beads_store.transition_task(task_id, "frozen", note=note, actor="host")
            except PromotionInterrupted:
                raise
            except Exception as exc:
                frozen_now = beads_store.read_only_view().get_task(task_id)["status"] == "frozen"
                current = _load_journal(root, lease_id)
                if not frozen_now and current and current.get("state") == "installed":
                    _rollback_journal(root, current)
                    _drop_freeze_lease(root, lease_id)
                if frozen_now and isinstance(exc, OSError):
                    return _pending_frozen_result(exc, four, task_id)
                raise
            try:
                _finish_frozen_promotion(root, lease_id, sub_path, sub, prior, four)
            except (OSError, ReviewRejected, PromotionError, ValueError, KeyError) as exc:
                return _pending_frozen_result(exc, four, task_id)
            return _result(
                True, promoted=True, frozen=True, status="promoted_frozen",
                extra={
                    "bound_hashes": four,
                    "task_id": task_id,
                    "delta7": delta7,
                    "ready_for_full": ready,
                    "promotion_state": "committed",
                    "resumed": promoted.get("resumed", False),
                },
            )
        except PromotionInterrupted:
            raise
        except ReviewRejected as exc:
            if exc.status == "technical_failure" and isinstance(four, dict):
                _write_review_record(root, lease_id, {
                    "lease_id": lease_id,
                    "task_id": sub.get("task_id"),
                    "accepted": False,
                    "status": "technical_failure",
                    "error_code": exc.error_code,
                    "failure_summary": _truncate(str(exc)),
                    "bound_hashes": four,
                    "promoted": False,
                    "frozen": False,
                })
            extra_err: dict[str, Any] = {"summary": _truncate(str(exc), limit=2400)}
            if exc.issues:
                extra_err["issues"] = list(exc.issues)
            if exc.bound_hashes:
                extra_err["bound_hashes"] = dict(exc.bound_hashes)
            return _result(
                False, promoted=False, frozen=False, status=exc.status,
                error_code=exc.error_code, summary=str(exc), extra=extra_err,
            )
        except PromotionError as exc:
            return _result(
                False, promoted=False, frozen=False, status="rejected",
                error_code=exc.error_code, summary=str(exc),
            )
        except FreezeViolation as exc:
            return _result(
                False, promoted=False, frozen=False, status="rejected",
                error_code="FROZEN_PATH", summary=str(exc),
            )
        except BeadsPermissionError:
            raise
        except OSError as exc:
            return _result(
                False, promoted=False, frozen=False, status="rejected",
                error_code="PROMOTION_IO_ERROR", summary=str(exc),
            )
        except (ValueError, KeyError) as exc:
            return _result(
                False, promoted=False, frozen=False, status="rejected",
                error_code="HASH_BINDING_REJECTED", summary=str(exc),
            )


def _is_primary_lease_file(path: Path) -> bool:
    name = path.name
    if not name.endswith(".json"):
        return False
    return not name.endswith((
        ".submission.json",
        ".review.json",
        ".review_packet.json",
        ".test_report.json",
    ))


def _unfreeze_tasks_in_manifest(
    root: Path,
    affected_ids: set[str],
    *,
    root_task_id: str,
    reason: str,
) -> list[str]:
    path = _freeze_manifest_path(root)
    if path.is_symlink():
        raise FreezeViolation("Freeze manifest is a symlink; refusing stale update")
    if not path.is_file():
        return []
    document = _read_manifest(root)
    files = document["files"]
    unfrozen: list[str] = []
    history = list(document.get("stale_history") or [])
    remaining: dict[str, dict] = {}
    for rel_path, meta in files.items():
        if isinstance(meta, dict) and meta.get("task_id") in affected_ids:
            unfrozen.append(rel_path)
            history.append({
                "path": rel_path,
                "previous": meta,
                "stale_root_task": root_task_id,
                "stale_reason": reason,
            })
        else:
            remaining[rel_path] = meta
    if unfrozen:
        document["files"] = remaining
        document["stale_history"] = history
        atomic_json(path, document)
    return sorted(unfrozen)


def _mark_affected_lease_artifacts_stale(
    root: Path,
    affected_ids: set[str],
    *,
    root_task_id: str,
    reason: str,
) -> list[str]:
    leases_dir = _leases_dir(root)
    if not leases_dir.is_dir():
        return []
    affected_leases: set[str] = set()
    for path in sorted(leases_dir.iterdir()):
        if not path.is_file() or not _is_primary_lease_file(path):
            continue
        lease_doc = read_json(path)
        if isinstance(lease_doc, dict) and lease_doc.get("task_id") in affected_ids:
            lid = str(lease_doc.get("lease_id") or path.stem)
            affected_leases.add(lid)
            lease_doc["stale"] = True
            lease_doc["stage_status"] = "STALE_INVALIDATED"
            lease_doc["accepted"] = False
            lease_doc["stale_root_task"] = root_task_id
            lease_doc["stale_reason"] = reason
            atomic_json(path, lease_doc)

    for suffix in (".submission.json", ".review.json"):
        for path in sorted(leases_dir.glob(f"*{suffix}")):
            lid = path.name[:-len(suffix)]
            doc = read_json(path)
            if not isinstance(doc, dict):
                continue
            if doc.get("task_id") not in affected_ids and doc.get("lease_id") not in affected_leases and lid not in affected_leases:
                continue
            affected_leases.add(str(doc.get("lease_id") or lid))
            doc["stale"] = True
            doc["stage_status"] = "STALE_INVALIDATED"
            doc["accepted"] = False
            doc["stale_root_task"] = root_task_id
            doc["stale_reason"] = reason
            if suffix == ".submission.json":
                doc["promoted"] = False
                doc["frozen"] = False
            else:
                doc["status"] = "stale"
            atomic_json(path, doc)

    return sorted(affected_leases)


def _invalidate_delta7_for_leases(
    root: Path,
    affected_lease_ids: set[str],
    *,
    root_task_id: str,
    reason: str,
) -> list[str]:
    if not affected_lease_ids:
        return []
    path = _delta7_confirmation_path(root)
    if path.is_symlink():
        raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Refusing symlinked delta7_confirmations.json")
    if not path.is_file():
        return []
    document = read_json(path)
    claims = document.get("claims") if isinstance(document, dict) else None
    if not isinstance(claims, dict):
        return []
    removed: list[str] = []
    stale_claims = list(document.get("stale_claims") or [])
    remaining: dict[str, dict] = {}
    for claim_id, item in claims.items():
        if isinstance(item, dict) and item.get("lease_id") in affected_lease_ids:
            removed.append(claim_id)
            stale_claims.append({
                "claim_id": claim_id,
                "previous": item,
                "stale_root_task": root_task_id,
                "stale_reason": reason,
            })
        else:
            remaining[claim_id] = item
    if removed:
        document["claims"] = remaining
        document["stale_claims"] = stale_claims
        atomic_json(path, document)
    return sorted(removed)


def _plan_stale_artifacts(root: Path, affected_ids: set[str]) -> tuple[list[str], list[str], list[str]]:
    """Read every artifact before the first status transition so malformed evidence fails closed."""
    manifest_path = _freeze_manifest_path(root)
    delta7_path = _delta7_confirmation_path(root)
    events_path = _stale_events_path(root)
    for path in (manifest_path, delta7_path, events_path):
        if path.is_symlink():
            raise FreezeViolation(f"Refusing symlinked stale evidence {path.name}")

    manifest = _read_manifest(root)
    if not isinstance(manifest.get("stale_history", []), list):
        raise FreezeViolation("Freeze stale history is invalid")
    unfrozen_paths = sorted(
        path for path, meta in manifest["files"].items()
        if isinstance(meta, dict) and meta.get("task_id") in affected_ids
    )

    affected_leases: set[str] = set()
    leases_dir = _leases_dir(root)
    if leases_dir.is_symlink():
        raise FreezeViolation("Lease directory is a symlink")
    if leases_dir.is_dir():
        for path in sorted(leases_dir.iterdir()):
            if not (_is_primary_lease_file(path) or path.name.endswith((".submission.json", ".review.json"))):
                continue
            if path.is_symlink():
                raise FreezeViolation(f"Lease evidence {path.name} is a symlink")
            if not path.is_file():
                continue
            document = read_json(path)
            if not isinstance(document, dict):
                raise FreezeViolation(f"Lease evidence {path.name} is invalid")
            if _is_primary_lease_file(path) and document.get("task_id") in affected_ids:
                affected_leases.add(str(document.get("lease_id") or path.stem))
        for suffix in (".submission.json", ".review.json"):
            for path in sorted(leases_dir.glob(f"*{suffix}")):
                document = read_json(path)
                lid = path.name[:-len(suffix)]
                if document.get("task_id") in affected_ids or document.get("lease_id") in affected_leases or lid in affected_leases:
                    affected_leases.add(str(document.get("lease_id") or lid))

    invalidated_delta7: list[str] = []
    if delta7_path.is_file():
        delta7 = read_json(delta7_path)
        if not isinstance(delta7, dict) or not isinstance(delta7.get("claims"), dict):
            raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Invalid delta7 confirmation document")
        if not isinstance(delta7.get("stale_claims", []), list):
            raise ReviewRejected("DELTA7_UNBOUND_CLAIM", "Invalid delta7 stale claim history")
        invalidated_delta7 = sorted(
            claim_id for claim_id, item in delta7["claims"].items()
            if isinstance(item, dict) and item.get("lease_id") in affected_leases
        )
    if events_path.is_file():
        events = read_json(events_path)
        if (
            not isinstance(events, dict)
            or not isinstance(events.get("events"), list)
            or not all(isinstance(item, dict) for item in events["events"])
        ):
            raise FreezeViolation("Stale event history is invalid")

    return unfrozen_paths, sorted(affected_leases), invalidated_delta7


def _resume_stale_invalidation_unlocked(root: Path, beads_store: HostBeadsStore) -> dict | None:
    transaction = _pending_stale_transaction(root)
    if transaction is None:
        return None
    event = transaction["event"]
    affected_ids = set(transaction["affected_ids"])
    initial_statuses = transaction["initial_statuses"]
    task_id = event["root_task_id"]
    reason = event["reason"]

    # A frozen task already committed its accepted tree. In-progress work must roll back.
    for journal in _iter_journals(root):
        if journal.get("task_id") not in affected_ids or journal.get("state") not in _OPEN_TXN_STATES:
            continue
        if initial_statuses[journal["task_id"]] in {"frozen", "closed"}:
            _finalize_unlocked(root, journal["lease_id"])
        else:
            _rollback_journal(root, journal)

    for affected_id in [task_id, *event["downstream_task_ids"]]:
        initial_status = initial_statuses[affected_id]
        target_status = "stale" if initial_status in {"frozen", "closed"} else "blocked" if initial_status == "in_progress" else None
        if target_status is None:
            continue
        current_status = beads_store.read_only_view().get_task(affected_id)["status"]
        if current_status != target_status:
            if current_status != initial_status:
                raise ValueError(f"Task {affected_id!r} changed during stale invalidation")
            note = (
                f"T04-D stale root: {reason}" if affected_id == task_id
                else f"T04-D stale propagated from {task_id}: {reason}" if target_status == "stale"
                else f"T04-D blocked by stale upstream {task_id}: {reason}"
            )
            beads_store.transition_task(affected_id, target_status, note=note, actor="host")

    _unfreeze_tasks_in_manifest(root, affected_ids, root_task_id=task_id, reason=reason)
    invalidated_leases = _mark_affected_lease_artifacts_stale(root, affected_ids, root_task_id=task_id, reason=reason)
    _invalidate_delta7_for_leases(root, set(invalidated_leases), root_task_id=task_id, reason=reason)

    events_path = _stale_events_path(root)
    events_doc = {"version": 1, "events": []}
    if events_path.is_file():
        events_doc = read_json(events_path)
    if not any(
        isinstance(item, dict) and item.get("event_id") == event["event_id"]
        for item in events_doc["events"]
    ):
        events_doc["events"].append(event)
        atomic_json(events_path, events_doc)
    transaction["state"] = "committed"
    atomic_json(_stale_transaction_path(root), transaction)
    return {"ok": True, **event}


def invalidate_task_and_propagate_stale(
    run_root: Path | str,
    task_id: str,
    *,
    beads_store: HostBeadsStore,
    reason: str,
    actor: str = "host",
) -> dict:
    """Host-only stale invalidation: marks root and downstream Beads tasks/artifacts stale without touching unrelated tasks."""
    root = Path(run_root).resolve()
    _require_host(actor, beads_store, root)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    clean_reason = reason.strip()

    with _serial_lock(root):
        resumed = _resume_stale_invalidation_unlocked(root, beads_store)
        if resumed and resumed["root_task_id"] == task_id and resumed["reason"] == clean_reason:
            return resumed
        view = beads_store.read_only_view()
        all_tasks = {t["id"]: t for t in view.list_tasks()}
        if task_id not in all_tasks:
            raise KeyError(f"Unknown Beads task {task_id!r}")
        root_status = all_tasks[task_id]["status"]
        if root_status not in {"frozen", "closed", "stale"}:
            raise ValueError(
                f"Only frozen, closed, or stale tasks can initiate stale invalidation (got {task_id!r}: {root_status!r})"
            )

        graph = view.dependency_graph()
        children: dict[str, list[str]] = collections.defaultdict(list)
        for tid, deps in graph.items():
            for dep in deps:
                children[dep].append(tid)
        for dep in children:
            children[dep].sort()

        downstream_ids: list[str] = []
        seen: set[str] = {task_id}
        queue = collections.deque(children.get(task_id, []))
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            downstream_ids.append(cur)
            queue.extend(children.get(cur, []))

        affected_ids = {task_id} | set(downstream_ids)
        unfrozen_paths, invalidated_leases, invalidated_delta7 = _plan_stale_artifacts(root, affected_ids)
        initial_statuses = {tid: all_tasks[tid]["status"] for tid in affected_ids}
        event = {
            "event_id": uuid.uuid4().hex,
            "root_task_id": task_id,
            "downstream_task_ids": downstream_ids,
            "transitioned_to_stale": [tid for tid in [task_id, *downstream_ids] if initial_statuses[tid] in {"frozen", "closed"}],
            "blocked_in_progress": [tid for tid in downstream_ids if initial_statuses[tid] == "in_progress"],
            "unfrozen_paths": unfrozen_paths,
            "invalidated_leases": invalidated_leases,
            "invalidated_delta7_claims": invalidated_delta7,
            "reason": clean_reason,
        }
        atomic_json(_stale_transaction_path(root), {
            "version": 1,
            "state": "pending",
            "affected_ids": sorted(affected_ids),
            "initial_statuses": initial_statuses,
            "event": event,
        })
        return _resume_stale_invalidation_unlocked(root, beads_store)
