"""T03 Host-Only Single-Writer Beads Wrapper and Pre-Beads Coverage Validator.

Enforces:
- Beads is the sole runtime source of truth for task status and dependencies.
- `initial_code_plan.json` is written once as a read-only initial snapshot and never
  mutated as tasks progress; `render_notebook_view()` is a purely derived read-only
  projection (never a second state store).
- Pre-Beads host coverage gate (`validate_plan_coverage`): all locked `plan.claims` and
  `plan.checks` are covered, zero out-of-plan IDs exist, every locked claim has a unique
  explicit responsible task, the dependency graph is acyclic, and unordered parallel
  tasks do not share `owned_files`.
- Strict single-writer boundary: only host code holding an unforgeable
  `_HostWriteCapability` (with `actor="host"`) can mutate Beads; models/subagents only
  receive `BeadsReadOnlyView` (backed by SQLite `mode=ro` URI connections) and any
  model/candidate attempt to invoke `bd`, `dolt`, or touch `.beads` raises
  `BeadsPermissionError`.
- Preserves Beads built-in table schema (`issues` and `dependencies`); project-specific
  fields live inside `issues.metadata_json`.
"""
from __future__ import annotations

import ast
import collections
import contextlib
import copy
import datetime
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Sequence
from urllib.parse import quote

from prompt_assembler import validate_assembler_slice_specs
from repo_contract import atomic_json, read_json

INITIAL_CODE_PLAN_FILENAME = "initial_code_plan.json"
TASK_GRAPH_REVISIONS_FILENAME = "task_graph_revisions.jsonl"
PENDING_SPLIT_FILENAME = "pending_split.json"
BEADS_DIRNAME = ".beads"
BEADS_DB_FILENAME = "beads.db"

TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

MODEL_ROLES = frozenset({
    "planner", "scheduler", "executor", "reviewer", "repairer",
    "model", "agent", "subagent", "worker",
})

VALID_STATUSES = ("open", "in_progress", "blocked", "closed", "frozen", "stale")
COMPLETED_STATUSES = frozenset({"closed", "frozen"})
ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "open": frozenset({"in_progress", "blocked"}),
    "in_progress": frozenset({"open", "blocked", "closed", "frozen"}),
    "blocked": frozenset({"open", "in_progress"}),
    "closed": frozenset({"frozen", "stale"}),
    "frozen": frozenset({"stale"}),
    "stale": frozenset({"open", "in_progress", "blocked"}),
}

FORBIDDEN_MODEL_TOOLS = frozenset({
    "bd", "dolt", "beads", "write_beads", "beads_write",
    "beads_create", "beads_update", "beads_close", "update_task_status",
})

_HOST_MINT_SECRET = object()

_BEADS_BUILTIN_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS issues (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    priority INTEGER NOT NULL DEFAULT 2,
    issue_type TEXT NOT NULL DEFAULT 'task',
    labels_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS dependencies (
    issue_id TEXT NOT NULL,
    depends_on_id TEXT NOT NULL,
    dep_type TEXT NOT NULL DEFAULT 'blocks',
    PRIMARY KEY (issue_id, depends_on_id, dep_type),
    FOREIGN KEY (issue_id) REFERENCES issues(id),
    FOREIGN KEY (depends_on_id) REFERENCES issues(id)
);
"""


class BeadsPermissionError(PermissionError):
    """Raised when a non-host caller, model tool, or candidate script attempts Beads access."""


class _HostWriteCapability:
    """Unforgeable host-only capability token required for all Beads mutations."""
    __slots__ = ("_run_root",)

    def __init__(self, secret: object, run_root: Path) -> None:
        if secret is not _HOST_MINT_SECRET:
            raise BeadsPermissionError("Only host bootstrap may mint a _HostWriteCapability")
        self._run_root = run_root

    def verify(self, expected_root: Path, actor: str) -> None:
        if not isinstance(actor, str) or actor.strip().lower() != "host":
            raise BeadsPermissionError(
                f"Actor {actor!r} is forbidden from writing to Beads; only 'host' has write authority"
            )
        if self._run_root != expected_root:
            raise BeadsPermissionError("Host write capability belongs to a different run_root")


def _require_HostCapability(cap: object, expected_root: Path, actor: str) -> None:
    if not isinstance(cap, _HostWriteCapability):
        raise BeadsPermissionError("Missing valid _HostWriteCapability for Beads write operation")
    cap.verify(expected_root, actor)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _distinct_str_list(value: object, field_label: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value):
        raise ValueError(f"{field_label} must be a list of nonempty strings")
    cleaned = [x.strip() for x in value]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"{field_label} contains duplicate entries: {cleaned}")
    return cleaned


def validate_plan_coverage(plan: dict, initial_code_plan: dict) -> dict:
    """Verify full claim/check coverage, unique claim ownership, DAG validity, and file disjointness.

    Must pass on the host before `initial_code_plan.json` is locked or imported into Beads.
    """
    if not isinstance(plan, dict):
        raise ValueError("plan must be a JSON object")
    raw_claims = plan.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        raise ValueError("plan.claims must be a nonempty list")

    locked_claims: list[str] = []
    for idx, c in enumerate(raw_claims):
        if not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"].strip():
            raise ValueError(f"plan.claims[{idx}] lacks a valid string id")
        cid = c["id"].strip()
        if cid in locked_claims:
            raise ValueError(f"Duplicate claim id in plan.claims: {cid!r}")
        locked_claims.append(cid)
    locked_claim_set = set(locked_claims)

    raw_checks = plan.get("checks", [])
    locked_checks = _distinct_str_list(raw_checks, "plan.checks")
    locked_check_set = set(locked_checks)

    if not isinstance(initial_code_plan, dict):
        raise ValueError("initial_code_plan must be a JSON object")
    raw_tasks = initial_code_plan.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("initial_code_plan.tasks must be a nonempty list")

    task_ids: list[str] = []
    covered_claims: set[str] = set()
    covered_checks: set[str] = set()
    claim_owners: dict[str, list[str]] = {cid: [] for cid in locked_claims}
    check_owners: dict[str, list[str]] = {chk: [] for chk in locked_checks}
    deps_by_task: dict[str, list[str]] = {}
    owned_files_by_task: dict[str, list[str]] = {}

    for idx, task in enumerate(raw_tasks):
        if not isinstance(task, dict):
            raise ValueError(f"tasks[{idx}] must be an object")
        tid = task.get("id")
        if not isinstance(tid, str) or not TASK_ID_RE.fullmatch(tid.strip()):
            raise ValueError(f"tasks[{idx}].id must match {TASK_ID_RE.pattern}, got {tid!r}")
        tid = tid.strip()
        if tid in task_ids:
            raise ValueError(f"Duplicate task id in initial_code_plan: {tid!r}")
        title = task.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Task {tid!r} requires a nonempty title")
        task_ids.append(tid)

        t_claims = _distinct_str_list(task.get("claims", []), f"task[{tid}].claims")
        extra_claims = sorted(set(t_claims) - locked_claim_set)
        if extra_claims:
            raise ValueError(f"Task {tid!r} declares out-of-plan claim IDs: {extra_claims}")
        covered_claims.update(t_claims)

        if "primary_claims" in task:
            p_claims = _distinct_str_list(task["primary_claims"], f"task[{tid}].primary_claims")
            not_in_claims = sorted(set(p_claims) - set(t_claims))
            if not_in_claims:
                raise ValueError(
                    f"Task {tid!r} primary_claims {not_in_claims} must also appear in task.claims"
                )
        else:
            p_claims = list(t_claims)

        for cid in p_claims:
            claim_owners[cid].append(tid)

        t_checks = _distinct_str_list(task.get("checks", []), f"task[{tid}].checks")
        extra_checks = sorted(set(t_checks) - locked_check_set)
        if extra_checks:
            raise ValueError(f"Task {tid!r} declares out-of-plan check IDs: {extra_checks}")
        covered_checks.update(t_checks)
        for chk in t_checks:
            check_owners[chk].append(tid)

        t_deps = _distinct_str_list(task.get("depends_on", []), f"task[{tid}].depends_on")
        deps_by_task[tid] = t_deps

        t_files = _distinct_str_list(task.get("owned_files", []), f"task[{tid}].owned_files")
        for rel in t_files:
            if rel.startswith("/") or ".." in rel.split("/"):
                raise ValueError(f"Task {tid!r} owned_files must be safe relative paths: {rel!r}")
        owned_files_by_task[tid] = t_files

    missing_claims = sorted(locked_claim_set - covered_claims)
    if missing_claims:
        raise ValueError(f"Uncovered locked claims in initial_code_plan: {missing_claims}")

    missing_checks = sorted(locked_check_set - covered_checks)
    if missing_checks:
        raise ValueError(f"Uncovered locked checks in initial_code_plan: {missing_checks}")

    is_staged_dag = any(
        isinstance(t, dict)
        and str(t.get("kind") or "") in {"artifact_stage", "fit_artifacts", "final_pipeline"}
        for t in raw_tasks
    )
    for chk in locked_checks:
        owners = check_owners[chk]
        if is_staged_dag and len(owners) > 1:
            raise ValueError(
                f"Locked check {chk!r} has multiple responsible tasks {owners}; "
                "assign exactly one primary responsible task"
            )

    for cid in locked_claims:
        owners = claim_owners[cid]
        if not owners:
            raise ValueError(f"Locked claim {cid!r} has no primary responsible task")
        if len(owners) > 1:
            raise ValueError(
                f"Locked claim {cid!r} has multiple responsible tasks {owners}; "
                "assign exactly one primary responsible task"
            )

    task_id_set = set(task_ids)
    in_degree = {tid: 0 for tid in task_ids}
    children: dict[str, list[str]] = {tid: [] for tid in task_ids}
    for tid, deps in deps_by_task.items():
        for dep in deps:
            if dep == tid:
                raise ValueError(f"Task {tid!r} cannot depend on itself")
            if dep not in task_id_set:
                raise ValueError(f"Task {tid!r} depends on unknown task {dep!r}")
            children[dep].append(tid)
            in_degree[tid] += 1

    queue = collections.deque(tid for tid in task_ids if in_degree[tid] == 0)
    topo_order: list[str] = []
    ancestors: dict[str, set[str]] = {tid: set() for tid in task_ids}
    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        for nxt in children[cur]:
            ancestors[nxt].add(cur)
            ancestors[nxt].update(ancestors[cur])
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(task_ids):
        raise ValueError("Task dependency graph in initial_code_plan contains a cycle")

    for i, t1 in enumerate(task_ids):
        for t2 in task_ids[i + 1:]:
            if t1 in ancestors[t2] or t2 in ancestors[t1]:
                continue
            overlap = sorted(set(owned_files_by_task[t1]) & set(owned_files_by_task[t2]))
            if overlap:
                raise ValueError(
                    f"Concurrent unordered tasks {t1!r} and {t2!r} share owned_files {overlap}"
                )

    return {
        "task_order": topo_order,
        "claim_responsibility": {cid: claim_owners[cid][0] for cid in locked_claims},
        "check_owners": {chk: check_owners[chk][0] for chk in locked_checks},
        "covered_claims": sorted(covered_claims),
        "covered_checks": sorted(covered_checks),
    }


def sanitize_model_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip Beads/Dolt credentials and paths before launching any model or sandbox process."""
    source = os.environ if env is None else env
    cleaned: dict[str, str] = {}
    for key, val in source.items():
        upper = key.upper()
        if upper.startswith(("BD_", "BEADS_", "DOLT_")):
            continue
        cleaned[key] = val
    return cleaned


def guard_model_tool_call(role: str, tool_name: str, arguments: object = None) -> None:
    """Enforce that no model role (scheduler, reviewer, executor, etc.) can write to Beads or `.beads`."""
    norm_role = (role or "").strip().lower()
    if norm_role != "host":
        low_tool = (tool_name or "").strip().lower()
        if low_tool in FORBIDDEN_MODEL_TOOLS or low_tool.startswith(("bd_", "beads_")):
            raise BeadsPermissionError(
                f"Role {role!r} is forbidden from invoking Beads/DB tool {tool_name!r}"
            )
        serialized = (
            arguments if isinstance(arguments, str)
            else (json.dumps(arguments, ensure_ascii=False) if arguments is not None else "")
        )
        if ".beads" in serialized or "beads.db" in serialized:
            raise BeadsPermissionError(
                f"Role {role!r} tool {tool_name!r} is forbidden from accessing .beads storage"
            )
        if re.search(
            r"(?:^|[\s\"'/;|&])(?:(bd|dolt)\s+(?:init|create|update|close|delete|dep|config|dolt|sql|list|show|ready|import|export)\b|sqlite3\b)",
            serialized,
        ):
            raise BeadsPermissionError(
                f"Role {role!r} tool {tool_name!r} is forbidden from invoking bd/dolt/sqlite3 commands"
            )


def check_no_beads_access(code_dir: Path | str) -> None:
    """Reject candidate Python or shell scripts that reference `.beads`, `beads_host`, `bd`, or `dolt`."""
    root = Path(code_dir)
    for py in sorted(root.rglob("*.py")):
        source = py.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=py.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in {"beads_host", "sqlite3"}:
                        raise BeadsPermissionError(f"{py.name} imports forbidden module {top!r}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                if top in {"beads_host", "sqlite3"}:
                    raise BeadsPermissionError(f"{py.name} imports from forbidden module {top!r}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.strip()
                if ".beads" in val or "beads.db" in val:
                    raise BeadsPermissionError(f"{py.name} references protected Beads storage")
                if val in {"bd", "dolt"} or val.endswith(("/bd", "/dolt")):
                    raise BeadsPermissionError(f"{py.name} references forbidden binary {val!r}")
                if re.search(
                    r"(?:^|[\s;|&])(bd|dolt)\s+(?:init|create|update|close|delete|dep|config|dolt|sql)\b",
                    val,
                ):
                    raise BeadsPermissionError(f"{py.name} invokes forbidden Beads/Dolt command")
    for sh in sorted(root.rglob("*.sh")):
        active = "\n".join(line.split("#", 1)[0] for line in sh.read_text(encoding="utf-8").splitlines())
        if re.search(r"(?:^|\s|[;&|])(bd|dolt|sqlite3)\b|\.beads\b|beads\.db\b", active):
            raise BeadsPermissionError(f"{sh.name} invokes forbidden Beads/DB command or path")


def _row_to_issue(row: sqlite3.Row, blockers: list[str]) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "description": row["description"],
        "status": row["status"],
        "priority": int(row["priority"]),
        "issue_type": row["issue_type"],
        "labels": json.loads(row["labels_json"]),
        "metadata": json.loads(row["metadata_json"]),
        "notes": row["notes"],
        "depends_on": list(blockers),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "closed_at": row["closed_at"],
    }


_PRODUCES_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,80}")


def _produces_ids(raw: object, label: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or any(
        not isinstance(item, str) or not _PRODUCES_ID_RE.fullmatch(item) for item in raw
    ):
        raise ValueError(f"{label} must be a list of [A-Za-z0-9_.-] ids")
    return list(dict.fromkeys(raw))


def _task_metadata_payload(task: dict) -> dict:
    primary_claims = (
        list(task["primary_claims"]) if "primary_claims" in task else list(task.get("claims", []))
    )
    meta = {
        "claims": list(task.get("claims", [])),
        "primary_claims": primary_claims,
        "checks": list(task.get("checks", [])),
        "owned_files": list(task.get("owned_files", [])),
        "contract_slices": list(task.get("contract_slices", [])),
    }
    if "produces" in task:
        meta["produces"] = _produces_ids(task.get("produces"), "produces")
    if isinstance(task.get("kind"), str) and task["kind"].strip():
        meta["kind"] = task["kind"].strip()
    if isinstance(task.get("stage_dir"), str) and task["stage_dir"].strip():
        meta["stage_dir"] = task["stage_dir"].strip()
    return meta


def _issue_to_plan_task(issue: dict, *, depends_on_override: Sequence[str] | None = None) -> dict:
    meta = issue.get("metadata") or {}
    task = {
        "id": issue["id"],
        "title": issue["title"],
        "description": issue.get("description", ""),
        "priority": int(issue.get("priority", 2)),
        "labels": list(issue.get("labels") or []),
        "claims": list(meta.get("claims") or []),
        "primary_claims": list(meta.get("primary_claims") if "primary_claims" in meta else (meta.get("claims") or [])),
        "checks": list(meta.get("checks") or []),
        "owned_files": list(meta.get("owned_files") or []),
        "contract_slices": list(meta.get("contract_slices") or []),
        "depends_on": list(issue.get("depends_on") or []) if depends_on_override is None else list(depends_on_override),
    }
    if "produces" in meta:
        task["produces"] = _produces_ids(meta.get("produces"), "metadata.produces")
    if isinstance(meta.get("kind"), str) and meta["kind"].strip():
        task["kind"] = meta["kind"].strip()
    if isinstance(meta.get("stage_dir"), str) and meta["stage_dir"].strip():
        task["stage_dir"] = meta["stage_dir"].strip()
    return task


def _sqlite_ro_uri(db_path: Path) -> str:
    resolved = db_path.resolve().as_posix()
    return f"file:{quote(resolved, safe='/:')}?mode=ro"


class _SqliteBeadsBackend:
    """Built-in Beads `issues` + `dependencies` SQLite storage without custom columns."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def init_db(self, cap: _HostWriteCapability, expected_root: Path, actor: str) -> None:
        _require_HostCapability(cap, expected_root, actor)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript(_BEADS_BUILTIN_SCHEMA_SQL)
            conn.commit()

    def connect_readonly(self) -> sqlite3.Connection:
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Beads database not initialized: {self.db_path}")
        conn = sqlite3.connect(_sqlite_ro_uri(self.db_path), uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def list_issues_ro(self, status: str | None = None) -> list[dict]:
        with contextlib.closing(self.connect_readonly()) as conn:
            deps_rows = conn.execute(
                "SELECT issue_id, depends_on_id FROM dependencies WHERE dep_type = 'blocks' "
                "ORDER BY issue_id, depends_on_id"
            ).fetchall()
            blockers: dict[str, list[str]] = collections.defaultdict(list)
            for r in deps_rows:
                blockers[r["issue_id"]].append(r["depends_on_id"])
            if status is None:
                rows = conn.execute("SELECT * FROM issues ORDER BY rowid ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM issues WHERE status = ? ORDER BY rowid ASC", (status,)
                ).fetchall()
            return [_row_to_issue(row, blockers[row["id"]]) for row in rows]

    def get_issue_ro(self, issue_id: str) -> dict:
        with contextlib.closing(self.connect_readonly()) as conn:
            row = conn.execute("SELECT * FROM issues WHERE id = ?", (issue_id,)).fetchone()
            if row is None:
                raise KeyError(f"Task {issue_id!r} not found in Beads")
            deps = conn.execute(
                "SELECT depends_on_id FROM dependencies WHERE issue_id = ? AND dep_type = 'blocks' "
                "ORDER BY depends_on_id",
                (issue_id,),
            ).fetchall()
            return _row_to_issue(row, [d["depends_on_id"] for d in deps])

    def write_plan_tasks(
        self,
        cap: _HostWriteCapability,
        expected_root: Path,
        actor: str,
        tasks: Sequence[dict],
    ) -> None:
        _require_HostCapability(cap, expected_root, actor)
        now = _utc_now_iso()

        expected_spec = [
            (
                t["id"].strip(),
                t["title"].strip(),
                str(t.get("description", "")).strip(),
                int(t.get("priority", 2)),
                json.dumps(list(t.get("labels", [])), ensure_ascii=False),
                json.dumps(_task_metadata_payload(t), ensure_ascii=False, sort_keys=True),
                sorted(d.strip() for d in t.get("depends_on", [])),
            )
            for t in tasks
        ]

        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            existing_rows = conn.execute("SELECT * FROM issues ORDER BY rowid ASC").fetchall()
            if existing_rows:
                deps_rows = conn.execute(
                    "SELECT issue_id, depends_on_id FROM dependencies WHERE dep_type = 'blocks'"
                ).fetchall()
                dep_map: dict[str, list[str]] = collections.defaultdict(list)
                for dr in deps_rows:
                    dep_map[dr["issue_id"]].append(dr["depends_on_id"])
                actual_spec = [
                    (
                        r["id"],
                        r["title"],
                        r["description"],
                        int(r["priority"]),
                        r["labels_json"],
                        r["metadata_json"],
                        sorted(dep_map[r["id"]]),
                    )
                    for r in existing_rows
                ]
                if actual_spec == expected_spec:
                    return
                raise ValueError("Beads database already contains a different task set or definition")

            for task in tasks:
                tid = task["id"].strip()
                metadata = _task_metadata_payload(task)
                conn.execute(
                    "INSERT INTO issues "
                    "(id, title, description, status, priority, issue_type, labels_json, metadata_json, notes, created_at, updated_at, closed_at) "
                    "VALUES (?, ?, ?, 'open', ?, 'task', ?, ?, '', ?, ?, NULL)",
                    (
                        tid,
                        task["title"].strip(),
                        str(task.get("description", "")).strip(),
                        int(task.get("priority", 2)),
                        json.dumps(list(task.get("labels", [])), ensure_ascii=False),
                        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                        now,
                        now,
                    ),
                )
            for task in tasks:
                tid = task["id"].strip()
                for dep_id in task.get("depends_on", []):
                    conn.execute(
                        "INSERT INTO dependencies (issue_id, depends_on_id, dep_type) VALUES (?, ?, 'blocks')",
                        (tid, dep_id.strip()),
                    )
            conn.commit()

    def update_issue_status(
        self,
        cap: _HostWriteCapability,
        expected_root: Path,
        actor: str,
        issue_id: str,
        new_status: str,
        *,
        note: str = "",
    ) -> dict:
        _require_HostCapability(cap, expected_root, actor)
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Unsupported Beads status {new_status!r}; valid: {VALID_STATUSES}")

        now = _utc_now_iso()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM issues WHERE id = ?", (issue_id,)).fetchone()
            if row is None:
                raise KeyError(f"Task {issue_id!r} not found in Beads")
            cur_status = row["status"]
            if new_status != cur_status and new_status not in ALLOWED_TRANSITIONS.get(cur_status, frozenset()):
                raise ValueError(
                    f"Illegal Beads status transition for {issue_id!r}: {cur_status!r} -> {new_status!r}"
                )
            if new_status in {"in_progress", "closed", "frozen"}:
                unmet = conn.execute(
                    "SELECT d.depends_on_id, i.status FROM dependencies d "
                    "JOIN issues i ON i.id = d.depends_on_id "
                    "WHERE d.issue_id = ? AND d.dep_type = 'blocks'",
                    (issue_id,),
                ).fetchall()
                blocking = [r["depends_on_id"] for r in unmet if r["status"] not in COMPLETED_STATUSES]
                if blocking:
                    raise ValueError(
                        f"Task {issue_id!r} cannot enter {new_status!r}; unmet prerequisites: {blocking}"
                    )
            existing_notes = row["notes"] or ""
            updated_notes = (
                f"{existing_notes}\n{note.strip()}".strip() if note and note.strip() else existing_notes
            )
            closed_at = now if new_status in COMPLETED_STATUSES else None
            conn.execute(
                "UPDATE issues SET status = ?, notes = ?, updated_at = ?, closed_at = ? WHERE id = ?",
                (new_status, updated_notes, now, closed_at, issue_id),
            )
            conn.commit()
        return self.get_issue_ro(issue_id)

    def replace_issue_with_subtasks(
        self,
        cap: _HostWriteCapability,
        expected_root: Path,
        actor: str,
        parent_issue_id: str,
        subtasks: Sequence[dict],
        rewired_downstream: dict[str, list[str]],
        *,
        reason: str,
    ) -> None:
        _require_HostCapability(cap, expected_root, actor)
        now = _utc_now_iso()
        split_note = f"Split from {parent_issue_id}: {reason.strip()}"
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status FROM issues WHERE id = ?", (parent_issue_id,)).fetchone()
            if row is None:
                raise KeyError(f"Task {parent_issue_id!r} not found in Beads")
            if row["status"] not in {"open", "blocked", "stale"}:
                raise ValueError(
                    f"Only open, blocked, or stale tasks can be split (got {parent_issue_id!r}: {row['status']!r})"
                )
            conn.execute(
                "DELETE FROM dependencies WHERE issue_id = ? OR depends_on_id = ?",
                (parent_issue_id, parent_issue_id),
            )
            conn.execute("DELETE FROM issues WHERE id = ?", (parent_issue_id,))
            for task in subtasks:
                tid = task["id"].strip()
                metadata = _task_metadata_payload(task)
                conn.execute(
                    "INSERT INTO issues "
                    "(id, title, description, status, priority, issue_type, labels_json, metadata_json, notes, created_at, updated_at, closed_at) "
                    "VALUES (?, ?, ?, 'open', ?, 'task', ?, ?, ?, ?, ?, NULL)",
                    (
                        tid,
                        task["title"].strip(),
                        str(task.get("description", "")).strip(),
                        int(task.get("priority", 2)),
                        json.dumps(list(task.get("labels", [])), ensure_ascii=False),
                        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                        split_note,
                        now,
                        now,
                    ),
                )
            for task in subtasks:
                tid = task["id"].strip()
                for dep_id in task.get("depends_on", []):
                    conn.execute(
                        "INSERT OR IGNORE INTO dependencies (issue_id, depends_on_id, dep_type) VALUES (?, ?, 'blocks')",
                        (tid, dep_id.strip()),
                    )
            for downstream_id, new_deps in rewired_downstream.items():
                for dep_id in new_deps:
                    conn.execute(
                        "INSERT OR IGNORE INTO dependencies (issue_id, depends_on_id, dep_type) VALUES (?, ?, 'blocks')",
                        (downstream_id, dep_id),
                    )
                conn.execute(
                    "UPDATE issues SET updated_at = ? WHERE id = ?",
                    (now, downstream_id),
                )
            conn.commit()


class _BdCliBackend:
    """Host-only adapter for an external `bd` CLI binary, gated by `_HostWriteCapability`."""

    def __init__(self, workdir: Path, bd_bin: Path | str) -> None:
        self.workdir = workdir
        self.bd_bin = str(bd_bin)

    def _run_bd(self, args: list[str], *, write: bool, cap: object = None, expected_root: Path | None = None, actor: str = "host") -> str:
        if write:
            assert expected_root is not None
            _require_HostCapability(cap, expected_root, actor)
        proc = subprocess.run(
            [self.bd_bin, *args],
            cwd=self.workdir,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout

    def init_db(self, cap: _HostWriteCapability, expected_root: Path, actor: str) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        if not (self.workdir / BEADS_DIRNAME).exists():
            self._run_bd(["init", "--json"], write=True, cap=cap, expected_root=expected_root, actor=actor)

    def list_issues_ro(self, status: str | None = None) -> list[dict]:
        cmd = ["list", "--json"]
        if status is not None:
            cmd += ["--status", status]
        out = self._run_bd(cmd, write=False)
        items = json.loads(out or "[]")
        return items if isinstance(items, list) else []

    def get_issue_ro(self, issue_id: str) -> dict:
        out = self._run_bd(["show", issue_id, "--json"], write=False)
        parsed = json.loads(out)
        if isinstance(parsed, list):
            if not parsed:
                raise KeyError(f"Task {issue_id!r} not found in bd")
            return parsed[0]
        return parsed

    def write_plan_tasks(
        self,
        cap: _HostWriteCapability,
        expected_root: Path,
        actor: str,
        tasks: Sequence[dict],
    ) -> None:
        _require_HostCapability(cap, expected_root, actor)
        existing = self.list_issues_ro()
        if existing:
            existing_ids = [t["id"] for t in existing]
            expected_ids = [t["id"].strip() for t in tasks]
            if existing_ids == expected_ids:
                return
            raise ValueError("Beads database already contains a different task set or definition")
        for task in tasks:
            tid = task["id"].strip()
            metadata = json.dumps(_task_metadata_payload(task), ensure_ascii=False, sort_keys=True)
            self._run_bd(
                [
                    "create", "--id", tid, "--title", task["title"].strip(),
                    "--type", "task", "--metadata", metadata, "--json",
                ],
                write=True, cap=cap, expected_root=expected_root, actor=actor,
            )
        for task in tasks:
            tid = task["id"].strip()
            for dep_id in task.get("depends_on", []):
                self._run_bd(
                    ["dep", "add", tid, dep_id.strip(), "--type", "blocks", "--json"],
                    write=True, cap=cap, expected_root=expected_root, actor=actor,
                )

    def update_issue_status(
        self,
        cap: _HostWriteCapability,
        expected_root: Path,
        actor: str,
        issue_id: str,
        new_status: str,
        *,
        note: str = "",
    ) -> dict:
        _require_HostCapability(cap, expected_root, actor)
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Unsupported Beads status {new_status!r}; valid: {VALID_STATUSES}")
        current = self.get_issue_ro(issue_id)
        cur_status = current["status"]
        if new_status != cur_status and new_status not in ALLOWED_TRANSITIONS.get(cur_status, frozenset()):
            raise ValueError(
                f"Illegal Beads status transition for {issue_id!r}: {cur_status!r} -> {new_status!r}"
            )
        if new_status in {"in_progress", "closed", "frozen"}:
            status_by_id = {t["id"]: t["status"] for t in self.list_issues_ro()}
            blocking = [
                dep for dep in current.get("depends_on", [])
                if status_by_id.get(dep) not in COMPLETED_STATUSES
            ]
            if blocking:
                raise ValueError(
                    f"Task {issue_id!r} cannot enter {new_status!r}; unmet prerequisites: {blocking}"
                )
        cmd = ["update", issue_id, "--status", new_status, "--json"]
        if note and note.strip():
            cmd += ["--notes", note.strip()]
        self._run_bd(cmd, write=True, cap=cap, expected_root=expected_root, actor=actor)
        return self.get_issue_ro(issue_id)


class BeadsReadOnlyView:
    """Read-only Beads view safe to pass to scheduler/reviewer context builders.

    Has zero mutating methods; SQLite reads use `mode=ro` URI connections so even raw
    SQL writes on its connection fail with `sqlite3.OperationalError`.
    """

    def __init__(self, backend: _SqliteBeadsBackend | _BdCliBackend) -> None:
        self._backend = backend

    def connect_readonly_sql(self) -> sqlite3.Connection:
        if not isinstance(self._backend, _SqliteBeadsBackend):
            raise TypeError("Readonly SQLite connection is only available on the SQLite backend")
        return self._backend.connect_readonly()

    def get_task(self, task_id: str) -> dict:
        return copy.deepcopy(self._backend.get_issue_ro(task_id))

    def list_tasks(self, *, status: str | None = None) -> list[dict]:
        return copy.deepcopy(self._backend.list_issues_ro(status=status))

    def ready_tasks(self) -> list[dict]:
        """Return `open` tasks whose `blocks` prerequisites are all `closed` or `frozen`."""
        all_tasks = self._backend.list_issues_ro()
        status_by_id = {t["id"]: t["status"] for t in all_tasks}
        ready = [
            t for t in all_tasks
            if t["status"] == "open"
            and all(status_by_id.get(dep) in COMPLETED_STATUSES for dep in t.get("depends_on", []))
        ]
        return copy.deepcopy(ready)

    def dependency_graph(self) -> dict[str, list[str]]:
        all_tasks = self._backend.list_issues_ro()
        return {t["id"]: list(t.get("depends_on", [])) for t in all_tasks}

    def render_notebook_view(self) -> dict:
        """Render a purely derived in-memory scheduling view from Beads (not a second state store)."""
        tasks = self._backend.list_issues_ro()
        ready_ids = {t["id"] for t in self.ready_tasks()}
        counts = collections.Counter(t["status"] for t in tasks)
        return {
            "view_kind": "derived_readonly_notebook",
            "authoritative_store": "beads",
            "status_counts": {k: int(counts[k]) for k in sorted(counts)},
            "ready_task_ids": [t["id"] for t in tasks if t["id"] in ready_ids],
            "tasks": [
                {
                    "id": t["id"],
                    "title": t["title"],
                    "status": t["status"],
                    "ready": t["id"] in ready_ids,
                    "depends_on": list(t.get("depends_on", [])),
                    "primary_claims": list(t.get("metadata", {}).get("primary_claims", [])),
                    "checks": list(t.get("metadata", {}).get("checks", [])),
                }
                for t in tasks
            ],
        }


class HostBeadsStore:
    """Host-owned single-writer Beads controller."""

    def __init__(
        self,
        run_root: Path,
        capability: _HostWriteCapability,
        backend: _SqliteBeadsBackend | _BdCliBackend,
    ) -> None:
        self.run_root = run_root
        self._capability = capability
        self._backend = backend

    def read_only_view(self) -> BeadsReadOnlyView:
        return BeadsReadOnlyView(self._backend)

    def import_initial_code_plan(
        self,
        plan: dict,
        initial_code_plan: dict,
        *,
        actor: str = "host",
        primitives_path: Path | str | None = None,
        spec_path: Path | str | None = None,
    ) -> dict:
        """Validate full plan coverage, lock `initial_code_plan.json`, and import tasks into Beads."""
        _require_HostCapability(self._capability, self.run_root, actor)
        coverage = validate_plan_coverage(plan, initial_code_plan)

        for task in initial_code_plan["tasks"]:
            slices = task.get("contract_slices")
            if slices:
                validate_assembler_slice_specs(
                    self.run_root,
                    slices,
                    primitives_path=primitives_path,
                    spec_path=spec_path,
                )

        snapshot_path = self.run_root / INITIAL_CODE_PLAN_FILENAME
        if snapshot_path.is_symlink():
            raise ValueError(f"Refusing symlink {snapshot_path}")
        if snapshot_path.exists():
            existing_snapshot = read_json(snapshot_path)
            if existing_snapshot != initial_code_plan:
                raise ValueError(
                    "Read-only initial_code_plan.json already exists and disagrees with new plan"
                )
        else:
            atomic_json(snapshot_path, initial_code_plan)

        self._backend.write_plan_tasks(
            self._capability, self.run_root, actor, initial_code_plan["tasks"]
        )
        return coverage

    def transition_task(
        self,
        task_id: str,
        new_status: str,
        *,
        note: str = "",
        actor: str = "host",
    ) -> dict:
        """Host-validated task state transition in Beads (`initial_code_plan.json` stays untouched)."""
        _require_HostCapability(self._capability, self.run_root, actor)
        return self._backend.update_issue_status(
            self._capability, self.run_root, actor, task_id, new_status, note=note
        )

    def split_task(
        self,
        plan: dict,
        parent_task_id: str,
        subtasks: Sequence[dict],
        *,
        handoff_task_ids: Sequence[str] | None = None,
        reason: str,
        actor: str = "host",
        primitives_path: Path | str | None = None,
        spec_path: Path | str | None = None,
    ) -> dict:
        """Atomically replace a non-frozen task with 2..6 validated subtasks while keeping initial_code_plan.json immutable."""
        _require_HostCapability(self._capability, self.run_root, actor)
        if not isinstance(self._backend, _SqliteBeadsBackend):
            raise ValueError("Dynamic split_task is only supported on the SQLite Beads backend")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("split_task requires a non-empty reason")
        if not isinstance(subtasks, Sequence) or isinstance(subtasks, (str, bytes)) or not (2 <= len(subtasks) <= 6):
            raise ValueError("split_task requires between 2 and 6 subtasks")

        clean_parent = str(parent_task_id or "").strip()
        existing = self.read_only_view().list_tasks()
        by_id = {t["id"]: t for t in existing}
        if clean_parent not in by_id:
            raise KeyError(f"Task {clean_parent!r} not found in Beads")
        parent = by_id[clean_parent]
        if parent["status"] not in {"open", "blocked", "stale"}:
            raise ValueError(
                f"Only open, blocked, or stale tasks can be split (got {clean_parent!r}: {parent['status']!r}); "
                "invalidate frozen tasks before splitting"
            )

        freeze_manifest_path = self.run_root / "execution" / "freeze_manifest.json"
        frozen_files: dict[str, dict] = {}
        if freeze_manifest_path.is_file():
            doc = read_json(freeze_manifest_path)
            if isinstance(doc, dict) and isinstance(doc.get("files"), dict):
                frozen_files = doc["files"]
        parent_frozen = sorted(
            path for path, meta in frozen_files.items()
            if isinstance(meta, dict) and meta.get("task_id") == clean_parent
        )
        if parent_frozen:
            raise ValueError(
                f"Task {clean_parent!r} still owns frozen files {parent_frozen}; invalidate before splitting"
            )

        existing_ids = set(by_id.keys())
        sub_ids: list[str] = []
        normalized_subtasks: list[dict] = []
        for idx, raw in enumerate(subtasks):
            if not isinstance(raw, dict):
                raise ValueError(f"subtasks[{idx}] must be an object")
            sid = raw.get("id")
            if not isinstance(sid, str) or not TASK_ID_RE.fullmatch(sid.strip()):
                raise ValueError(f"subtasks[{idx}].id must match {TASK_ID_RE.pattern}, got {sid!r}")
            sid = sid.strip()
            if sid in existing_ids:
                raise ValueError(f"Subtask id {sid!r} collides with an existing or parent task id")
            if sid in sub_ids:
                raise ValueError(f"Duplicate subtask id {sid!r}")
            sub_ids.append(sid)
            task_copy = copy.deepcopy(raw)
            task_copy["id"] = sid
            owned = _distinct_str_list(task_copy.get("owned_files", []), f"subtask[{sid}].owned_files")
            overlap_frozen = sorted(set(owned) & set(frozen_files.keys()))
            if overlap_frozen:
                raise ValueError(f"Subtask {sid!r} owned_files overlap already-frozen files: {overlap_frozen}")
            slices = task_copy.get("contract_slices")
            if slices:
                validate_assembler_slice_specs(
                    self.run_root,
                    slices,
                    primitives_path=primitives_path,
                    spec_path=spec_path,
                )
            normalized_subtasks.append(task_copy)

        sub_id_set = set(sub_ids)
        if handoff_task_ids is not None:
            handoff = _distinct_str_list(list(handoff_task_ids), "handoff_task_ids")
            if not handoff or any(h not in sub_id_set for h in handoff):
                raise ValueError(f"handoff_task_ids {handoff} must be a non-empty subset of {sub_ids}")
        else:
            depended_inside: set[str] = set()
            for st in normalized_subtasks:
                for dep in st.get("depends_on", []):
                    if dep in sub_id_set:
                        depended_inside.add(dep)
            handoff = [sid for sid in sub_ids if sid not in depended_inside]
            if not handoff:
                raise ValueError("Subtasks have no sink task to hand off dependencies (possible cycle)")

        resulting_tasks: list[dict] = []
        rewired_downstream: dict[str, list[str]] = {}
        for issue in existing:
            if issue["id"] == clean_parent:
                continue
            deps = list(issue.get("depends_on") or [])
            if clean_parent in deps:
                if issue["status"] in {"frozen", "closed"}:
                    raise ValueError(
                        f"Downstream task {issue['id']!r} is {issue['status']!r}; invalidate before splitting {clean_parent!r}"
                    )
                new_deps: list[str] = []
                for dep in deps:
                    targets = handoff if dep == clean_parent else [dep]
                    for tgt in targets:
                        if tgt not in new_deps:
                            new_deps.append(tgt)
                rewired_downstream[issue["id"]] = list(handoff)
                resulting_tasks.append(_issue_to_plan_task(issue, depends_on_override=new_deps))
            else:
                resulting_tasks.append(_issue_to_plan_task(issue))
        resulting_tasks.extend(normalized_subtasks)

        coverage = validate_plan_coverage(plan, {"tasks": resulting_tasks})

        exec_dir = self.run_root / "execution"
        exec_dir.mkdir(parents=True, exist_ok=True)
        parent_owned = list((parent.get("metadata") or {}).get("owned_files") or [])
        remaining_owned = sorted({
            p
            for t in resulting_tasks
            for p in (t.get("owned_files") or [])
        })
        revision_id = uuid.uuid4().hex
        record = {
            "revision_id": revision_id,
            "timestamp": _utc_now_iso(),
            "kind": "split_task",
            "parent_task_id": clean_parent,
            "subtask_ids": sub_ids,
            "handoff_task_ids": handoff,
            "rewired_downstream": sorted(rewired_downstream.keys()),
            "reason": reason.strip(),
            "task_order": coverage["task_order"],
        }
        pending_path = exec_dir / PENDING_SPLIT_FILENAME
        if pending_path.is_symlink():
            raise ValueError(f"Refusing symlink {pending_path}")
        atomic_json(
            pending_path,
            {
                "revision_id": revision_id,
                "parent_task_id": clean_parent,
                "subtask_ids": sub_ids,
                "parent_owned": parent_owned,
                "remaining_owned": remaining_owned,
                "revision_record": record,
            },
        )

        try:
            self._backend.replace_issue_with_subtasks(
                self._capability,
                self.run_root,
                actor,
                clean_parent,
                normalized_subtasks,
                rewired_downstream,
                reason=reason,
            )
        except Exception:
            if any(t["id"] == clean_parent for t in self.read_only_view().list_tasks()):
                pending_path.unlink(missing_ok=True)
            raise

        fin = finalize_pending_split(self.run_root, self) or {"cleaned_files": []}

        return {
            "ok": True,
            "parent_task_id": clean_parent,
            "subtask_ids": sub_ids,
            "handoff_task_ids": handoff,
            "rewired_downstream": sorted(rewired_downstream.keys()),
            "coverage": coverage,
            "revision_id": revision_id,
            "cleaned_unfrozen_files": list(fin.get("cleaned_files") or []),
        }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_task_graph_revision_idempotent(run_root: Path | str, record: dict) -> bool:
    """Append a task-graph revision record atomically once, healing any truncated tail line."""
    root = Path(run_root).resolve()
    exec_dir = root / "execution"
    exec_dir.mkdir(parents=True, exist_ok=True)
    rev_path = exec_dir / TASK_GRAPH_REVISIONS_FILENAME
    if rev_path.is_symlink():
        raise ValueError(f"Refusing symlink {rev_path}")
    rev_id = str(record.get("revision_id") or "").strip()

    parsed_records: list[dict] = []
    healed_truncated_tail = False
    if rev_path.is_file():
        non_empty_lines = [
            ln.strip()
            for ln in rev_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        last_idx = len(non_empty_lines) - 1
        for idx, line in enumerate(non_empty_lines):
            try:
                existing = json.loads(line)
            except ValueError as exc:
                if idx == last_idx:
                    healed_truncated_tail = True
                    continue
                raise ValueError(
                    f"Corrupt non-tail line {idx + 1} in {TASK_GRAPH_REVISIONS_FILENAME}"
                ) from exc
            if not isinstance(existing, dict):
                if idx == last_idx:
                    healed_truncated_tail = True
                    continue
                raise ValueError(
                    f"Non-object line {idx + 1} in {TASK_GRAPH_REVISIONS_FILENAME}"
                )
            parsed_records.append(existing)

    if rev_id and any(r.get("revision_id") == rev_id for r in parsed_records):
        if healed_truncated_tail:
            payload = "".join(
                json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                for r in parsed_records
            )
            _atomic_write_text(rev_path, payload)
        return False

    parsed_records.append(dict(record))
    payload = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
        for r in parsed_records
    )
    _atomic_write_text(rev_path, payload)
    return True


def cleanup_unowned_candidate_files(
    run_root: Path | str,
    parent_owned: Sequence[str],
    active_owned: set[str],
) -> list[str]:
    """Delete leftover unfrozen files in candidate/ that belonged exclusively to a split parent task."""
    root = Path(run_root).resolve()
    candidate_root = (root / "candidate").resolve()
    manifest_path = root / "execution" / "freeze_manifest.json"
    frozen_files = (
        set((read_json(manifest_path).get("files") or {}).keys())
        if manifest_path.is_file()
        else set()
    )
    removed: list[str] = []
    for rel in parent_owned:
        if rel in frozen_files or rel in active_owned:
            continue
        target = (candidate_root / rel).resolve()
        if not target.is_relative_to(candidate_root) or target.is_symlink():
            continue
        if target.is_file():
            target.unlink()
            removed.append(rel)
            cur = target.parent
            while cur != candidate_root and cur.is_dir():
                try:
                    cur.rmdir()
                except OSError:
                    break
                cur = cur.parent
    return sorted(removed)


def finalize_pending_split(run_root: Path | str, store: HostBeadsStore) -> dict | None:
    """Finish or roll back any half-completed split_task transaction recorded in pending_split.json."""
    root = Path(run_root).resolve()
    pending_path = root / "execution" / PENDING_SPLIT_FILENAME
    if pending_path.is_symlink():
        raise ValueError(f"Refusing symlink {pending_path}")
    if not pending_path.is_file():
        return None
    pending = read_json(pending_path)
    live_tasks = store.read_only_view().list_tasks()
    live_ids = {t["id"] for t in live_tasks}
    parent_id = str(pending.get("parent_task_id") or "").strip()
    if parent_id in live_ids:
        pending_path.unlink(missing_ok=True)
        return {"committed": False, "cleaned_files": []}
    record = pending.get("revision_record") or {}
    if record:
        append_task_graph_revision_idempotent(root, record)
    active_owned = {
        p
        for issue in live_tasks
        for p in (issue.get("metadata") or {}).get("owned_files") or []
    }
    cleaned = cleanup_unowned_candidate_files(
        root,
        pending.get("parent_owned") or [],
        active_owned,
    )
    (root / "execution.done.json").unlink(missing_ok=True)
    pending_path.unlink(missing_ok=True)
    return {
        "committed": True,
        "revision_id": pending.get("revision_id"),
        "cleaned_files": cleaned,
    }


def open_host_beads(
    run_root: Path | str,
    *,
    actor: str = "host",
    backend: str = "sqlite",
    bd_bin: Path | str | None = None,
) -> HostBeadsStore:
    """Initialize and return the host-only single-writer Beads store for `run_root`."""
    if not isinstance(actor, str) or actor.strip().lower() != "host":
        raise BeadsPermissionError(
            f"Actor {actor!r} cannot open a writable HostBeadsStore; use read_only_view() instead"
        )
    if Path(run_root).is_symlink():
        raise ValueError(f"Refusing symlink run_root: {run_root}")
    root = Path(run_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cap = _HostWriteCapability(_HOST_MINT_SECRET, root)

    if backend == "sqlite":
        db_path = root / BEADS_DIRNAME / BEADS_DB_FILENAME
        impl: _SqliteBeadsBackend | _BdCliBackend = _SqliteBeadsBackend(db_path)
    elif backend == "bd_cli":
        if not bd_bin:
            raise ValueError("backend='bd_cli' requires an explicit bd_bin path")
        impl = _BdCliBackend(root, bd_bin)
    else:
        raise ValueError(f"Unsupported Beads backend: {backend!r}")

    impl.init_db(cap, root, actor="host")
    return HostBeadsStore(root, cap, impl)
