"""T04-B Deterministic Hash/Diff Verification, Host Static Guards, Δ6 Check Audit, and Test Execution.

Implements ONLY the T04-B gate:
1. Verifiable execution-side hashes (`base_tree_hash`, `staged_tree_hash`, `diff_sha256`,
   `test_report_sha256`, `contract_slices_sha256`) built on `file_map` + `canonical_sha256`
   and host-generated `difflib` Unified Diff (never model-authored or replayed).
2. Direct host fixed guards (no second check-mapping DSL):
   - `ast.parse` on all `.py` files and `bash -n` on all `.sh` files,
   - `reproduce_agent.check_no_raw_data_io` + supplemental anti-bypass checks,
   - `beads_host.check_no_beads_access`,
   - Δ6 anti-batch `record_analysis_check` source audit (requiring literal check IDs and
     distinct, non-constant runtime boolean predicates; blocking loops over `plan["checks"]`,
     constant `True` / tautologies, direct `record_guard` calls, and direct `guards.json` writes).
3. Real test execution reusing `reproduce_agent.verify_guards` and `reproduce_agent.load_results`
   (compatible with `Reproduction.run_container` and `Reproduction.clean_verify`):
   - `run_check(full=False)` success is NEVER treated as proof of full-experiment completeness;
   - `evaluate_ready_for_full` and `run_staged_full_experiment` enforce full claim/metric
     coverage (or objectively host-verified `not_testable` asset absence, marked as still
     requiring T04-C DeepSeek review confirmation per Δ7), 100% `plan.checks` in
     `guards.json["events"]["analysis_check"]`, required statistical guards, and smoke pass.
4. Stops strictly before T04-C: never creates Review Packets, never invokes DeepSeek review,
   never promotes into stable `candidate/`, and never freezes Beads tasks.
"""
from __future__ import annotations

import ast
import copy
import difflib
import importlib.machinery
import importlib.util
import math
import os
import re
import shutil
import site
import stat
import subprocess
import sys
import tempfile
import types
import uuid
from pathlib import Path
from typing import Callable, Mapping, Sequence

from beads_host import check_no_beads_access, sanitize_model_env
from repo_contract import (
    PROMPT_MANIFEST_FILENAME,
    REPO_CONTRACT_FILENAME,
    ROOT,
    atomic_json,
    canonical_sha256,
    read_json,
    sha256_file,
    sha256_text,
)

DEFAULT_TEST_TIMEOUT_SECONDS = 60

_SCIPY_SHIM_SOURCE = '''"""Minimal stdlib Student-t/normal fallback used ONLY when host Python lacks scipy."""
import math

def _t_cdf_scalar(x: float, df: int) -> float:
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    n = int(df)
    if n < 1:
        raise ValueError("df must be >= 1")
    theta = math.atan(x / math.sqrt(n))
    if n == 1:
        return 0.5 + theta / math.pi
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    if n % 2 == 1:
        term = cos_t
        acc = term
        for j in range(3, n, 2):
            term *= cos_t * cos_t * (j - 1) / j
            acc += term
        return 0.5 + (theta + sin_t * acc) / math.pi
    term = 1.0
    acc = 1.0
    for j in range(2, n, 2):
        term *= cos_t * cos_t * (j - 1) / j
        acc += term
    return 0.5 + 0.5 * sin_t * acc

class _StudentT:
    @staticmethod
    def cdf(x, df):
        return _t_cdf_scalar(float(x), int(df))

    @staticmethod
    def sf(x, df):
        return _t_cdf_scalar(-float(x), int(df))

    @staticmethod
    def ppf(q, df):
        p = float(q)
        if not 0.0 < p < 1.0:
            raise ValueError("q must be in (0, 1)")
        lo, hi = -1.0, 1.0
        while _t_cdf_scalar(lo, int(df)) > p:
            lo *= 2.0
        while _t_cdf_scalar(hi, int(df)) < p:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _t_cdf_scalar(mid, int(df)) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

class _Norm:
    @staticmethod
    def cdf(x):
        return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))

    @staticmethod
    def sf(x):
        return 0.5 * math.erfc(float(x) / math.sqrt(2.0))

class _Chi2:
    @staticmethod
    def pdf(x, df):
        xv = float(x)
        if xv <= 0.0:
            return 0.0
        k2 = 0.5 * float(df)
        return math.exp((k2 - 1.0) * math.log(xv) - 0.5 * xv - k2 * math.log(2.0) - math.lgamma(k2))

    @staticmethod
    def ppf(q, df):
        p = float(q)
        lo, hi = 0.0, max(float(df) * 4.0, 16.0)
        while hi < 1e6 and _Chi2.pdf(hi, df) > 1e-16:
            hi *= 2.0
        return hi * p

def quad(func, a, b):
    n = 256
    h = (float(b) - float(a)) / n
    total = func(a) + func(b)
    for i in range(1, n):
        total += (4.0 if i % 2 == 1 else 2.0) * func(a + i * h)
    return (total * h / 3.0, 0.0)

def brentq(func, a, b):
    lo, hi = float(a), float(b)
    flo = func(lo)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fmid = func(mid)
        if fmid == 0.0:
            return mid
        if (flo < 0.0) == (fmid < 0.0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)

t = _StudentT()
norm = _Norm()
chi2 = _Chi2()
'''


_HOST_HAS_REAL_SCIPY = importlib.util.find_spec("scipy") is not None


def _install_inprocess_scipy_fallback_if_missing() -> None:
    if _HOST_HAS_REAL_SCIPY or "scipy" in sys.modules:
        return
    ns: dict[str, object] = {}
    exec(_SCIPY_SHIM_SOURCE, ns)  # noqa: S102
    scipy_mod = types.ModuleType("scipy")
    scipy_mod.__spec__ = importlib.machinery.ModuleSpec("scipy", loader=None, is_package=True)
    scipy_mod.__path__ = []  # type: ignore[attr-defined]
    integrate_mod = types.ModuleType("scipy.integrate")
    integrate_mod.__spec__ = importlib.machinery.ModuleSpec("scipy.integrate", loader=None)
    optimize_mod = types.ModuleType("scipy.optimize")
    optimize_mod.__spec__ = importlib.machinery.ModuleSpec("scipy.optimize", loader=None)
    stats_mod = types.ModuleType("scipy.stats")
    stats_mod.__spec__ = importlib.machinery.ModuleSpec("scipy.stats", loader=None)
    integrate_mod.quad = ns["quad"]  # type: ignore[attr-defined]
    optimize_mod.brentq = ns["brentq"]  # type: ignore[attr-defined]
    stats_mod.t = ns["t"]  # type: ignore[attr-defined]
    stats_mod.norm = ns["norm"]  # type: ignore[attr-defined]
    stats_mod.chi2 = ns["chi2"]  # type: ignore[attr-defined]
    scipy_mod.integrate = integrate_mod  # type: ignore[attr-defined]
    scipy_mod.optimize = optimize_mod  # type: ignore[attr-defined]
    scipy_mod.stats = stats_mod  # type: ignore[attr-defined]
    sys.modules["scipy"] = scipy_mod
    sys.modules["scipy.integrate"] = integrate_mod
    sys.modules["scipy.optimize"] = optimize_mod
    sys.modules["scipy.stats"] = stats_mod


def _load_reproduce_agent_module():
    """Import existing `reproduce_agent` validators without rewriting a second guard/result system."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    _install_inprocess_scipy_fallback_if_missing()
    import reproduce_agent as ra
    return ra


def _write_scipy_shim_tree(shim_root: Path) -> None:
    pkg = shim_root / "scipy"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "_shim.py").write_text(_SCIPY_SHIM_SOURCE, encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "integrate.py").write_text("from ._shim import quad\n", encoding="utf-8")
    (pkg / "optimize.py").write_text("from ._shim import brentq\n", encoding="utf-8")
    (pkg / "stats.py").write_text("from ._shim import chi2, norm, t\n", encoding="utf-8")


def _local_file_map(root: Path) -> dict[str, str]:
    ra = _load_reproduce_agent_module()
    return ra.file_map(root)


class GuardValidationError(ValueError):
    """Raised with a structured `error_code` when a T04-B static or runtime guard fails."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


def validate_python_and_shell_syntax(code_dir: Path | str) -> dict:
    """Run `ast.parse` on all `.py` files and `bash -n` on all `.sh` files in `code_dir`."""
    root = Path(code_dir)
    py_files: list[str] = []
    sh_files: list[str] = []

    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root).as_posix()
        source = py.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=rel)
        except SyntaxError as exc:
            raise GuardValidationError(
                "AST_SYNTAX_ERROR",
                f"Python syntax error in {rel} (line {exc.lineno}): {exc.msg}",
            ) from exc
        py_files.append(rel)

    for sh in sorted(root.rglob("*.sh")):
        rel = sh.relative_to(root).as_posix()
        proc = subprocess.run(
            ["bash", "-n", str(sh)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "shell syntax error").strip()
            raise GuardValidationError("SHELL_SYNTAX_ERROR", f"Shell syntax error in {rel}: {err}")
        sh_files.append(rel)

    return {"py_files": py_files, "sh_files": sh_files}


def _is_constant_or_tautological_expr(
    node: ast.AST,
    const_vars: Mapping[str, bool],
) -> bool:
    """Return True if `node` is a constant, trivial tautology (`or True`, `1 == 1`), or constant-only var."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        # Unassigned globals like `True` are ast.Constant in Py3.8+, while local `ok = True` is tracked in const_vars.
        return const_vars.get(node.id, False)
    if isinstance(node, ast.UnaryOp):
        return _is_constant_or_tautological_expr(node.operand, const_vars)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "bool" and len(node.args) == 1 and not node.keywords:
            return _is_constant_or_tautological_expr(node.args[0], const_vars)
        return False
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.Or):
            # Any constant/tautological operand inside `or` (e.g. `real_cond or True`) can force True!
            return any(_is_constant_or_tautological_expr(v, const_vars) for v in node.values)
        return all(_is_constant_or_tautological_expr(v, const_vars) for v in node.values)
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        if all(_is_constant_or_tautological_expr(op, const_vars) for op in operands):
            return True
        dumps = [ast.dump(op) for op in operands]
        if len(set(dumps)) < len(dumps):
            # e.g. `x == x` or `a <= a`
            return True
        return False
    if isinstance(node, ast.IfExp):
        return (
            _is_constant_or_tautological_expr(node.body, const_vars)
            and _is_constant_or_tautological_expr(node.orelse, const_vars)
        )
    return False


def _audit_scope_statements(
    stmts: Sequence[ast.stmt],
    *,
    rel_file: str,
    rac_names: set[str],
    prim_aliases: set[str],
    recorded_sites: dict[str, list[str]],
    inherited_const_vars: Mapping[str, bool] | None = None,
) -> None:
    """Walk statements in order, tracking variable constancy/assignments and auditing `record_analysis_check`."""
    const_vars: dict[str, bool] = dict(inherited_const_vars or {})
    var_expr_sig: dict[str, str] = {}
    seen_predicates_in_scope: dict[str, str] = {}

    def _is_rac_call(call: ast.Call) -> bool:
        if isinstance(call.func, ast.Name) and call.func.id in rac_names:
            return True
        if (
            isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in prim_aliases
            and call.func.attr == "record_analysis_check"
        ):
            return True
        return False

    def _audit_call(call: ast.Call) -> None:
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            raise GuardValidationError(
                "DELTA6_BATCH_CHECK_SPOOF",
                f"{rel_file}:{call.lineno} star-unpacking in record_analysis_check is forbidden",
            )
        check_node: ast.AST | None = call.args[0] if len(call.args) >= 1 else None
        passed_node: ast.AST | None = call.args[1] if len(call.args) >= 2 else None
        if len(call.args) > 2:
            raise GuardValidationError(
                "DELTA6_BATCH_CHECK_SPOOF",
                f"{rel_file}:{call.lineno} record_analysis_check takes (check, passed) only",
            )
        for kw in call.keywords:
            if kw.arg == "check" and check_node is None:
                check_node = kw.value
            elif kw.arg == "passed" and passed_node is None:
                passed_node = kw.value
            else:
                raise GuardValidationError(
                    "DELTA6_BATCH_CHECK_SPOOF",
                    f"{rel_file}:{call.lineno} invalid keyword {kw.arg!r} in record_analysis_check",
                )
        if not isinstance(check_node, ast.Constant) or not isinstance(check_node.value, str) or not check_node.value.strip():
            raise GuardValidationError(
                "DELTA6_BATCH_CHECK_SPOOF",
                f"{rel_file}:{call.lineno} record_analysis_check first argument must be a literal check ID "
                "(looping or dynamic check names to pad plan.checks is forbidden by Δ6)",
            )
        if passed_node is None or _is_constant_or_tautological_expr(passed_node, const_vars):
            raise GuardValidationError(
                "DELTA6_CONSTANT_CHECK_SPOOF",
                f"{rel_file}:{call.lineno} record_analysis_check({check_node.value!r}, ...) uses a constant or "
                "tautological pass value instead of a computed runtime check predicate",
            )

        check_id = check_node.value.strip()
        if isinstance(passed_node, ast.Name) and passed_node.id in var_expr_sig:
            pred_sig = f"var:{passed_node.id}={var_expr_sig[passed_node.id]}"
        else:
            pred_sig = f"expr:{ast.dump(passed_node)}"

        prev_check = seen_predicates_in_scope.get(pred_sig)
        if prev_check is not None and prev_check != check_id:
            raise GuardValidationError(
                "DELTA6_DUPLICATE_DUMMY_CHECK",
                f"{rel_file}:{call.lineno} check {check_id!r} reuses the exact same predicate as {prev_check!r}; "
                "each planned check must verify its own condition",
            )
        seen_predicates_in_scope[pred_sig] = check_id
        recorded_sites.setdefault(check_id, []).append(f"{rel_file}:{call.lineno}")

    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _audit_scope_statements(
                stmt.body,
                rel_file=rel_file,
                rac_names=rac_names,
                prim_aliases=prim_aliases,
                recorded_sites=recorded_sites,
                inherited_const_vars=const_vars,
            )
            continue

        if isinstance(stmt, ast.ClassDef):
            _audit_scope_statements(
                stmt.body,
                rel_file=rel_file,
                rac_names=rac_names,
                prim_aliases=prim_aliases,
                recorded_sites=recorded_sites,
                inherited_const_vars=const_vars,
            )
            continue

        # Reject comprehensions calling record_analysis_check anywhere inside `stmt`.
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for inner in ast.walk(sub):
                    if isinstance(inner, ast.Call) and _is_rac_call(inner):
                        raise GuardValidationError(
                            "DELTA6_BATCH_CHECK_SPOOF",
                            f"{rel_file}:{inner.lineno} comprehension calling record_analysis_check is forbidden",
                        )

        if isinstance(stmt, ast.Assign):
            is_const = _is_constant_or_tautological_expr(stmt.value, const_vars)
            val_sig = ast.dump(stmt.value)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if tgt.id in rac_names:
                        raise GuardValidationError(
                            "DELTA6_BATCH_CHECK_SPOOF",
                            f"{rel_file}:{stmt.lineno} aliasing record_analysis_check to {tgt.id!r} is forbidden",
                        )
                    const_vars[tgt.id] = is_const
                    var_expr_sig[tgt.id] = f"{stmt.lineno}:{val_sig}"
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            const_vars[elt.id] = is_const
                            var_expr_sig[elt.id] = f"{stmt.lineno}:{val_sig}"
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            const_vars[stmt.target.id] = _is_constant_or_tautological_expr(stmt.value, const_vars)
            var_expr_sig[stmt.target.id] = f"{stmt.lineno}:{ast.dump(stmt.value)}"
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            if not _is_constant_or_tautological_expr(stmt.value, const_vars):
                const_vars[stmt.target.id] = False
            var_expr_sig[stmt.target.id] = f"{stmt.lineno}:aug:{ast.dump(stmt.value)}"

        # Check calls at current statement level (excluding nested FunctionDef/ClassDef already handled,
        # and recursing into If/For/While/With/Try blocks conservatively).
        if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
            # Inspect header expressions (e.g. `if record_analysis_check(...)`) first.
            header_exprs: list[ast.AST] = []
            if isinstance(stmt, (ast.If, ast.While)):
                header_exprs.append(stmt.test)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                header_exprs.append(stmt.iter)
            for hexpr in header_exprs:
                for node in ast.walk(hexpr):
                    if isinstance(node, ast.Call) and _is_rac_call(node):
                        _audit_call(node)

            sub_blocks: list[Sequence[ast.stmt]] = []
            if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                sub_blocks.extend([stmt.body, stmt.orelse])
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                sub_blocks.append(stmt.body)
            elif isinstance(stmt, ast.Try):
                sub_blocks.extend([stmt.body, stmt.orelse, stmt.finalbody, *[h.body for h in stmt.handlers]])
            for block in sub_blocks:
                if block:
                    _audit_scope_statements(
                        block,
                        rel_file=rel_file,
                        rac_names=rac_names,
                        prim_aliases=prim_aliases,
                        recorded_sites=recorded_sites,
                        inherited_const_vars=const_vars,
                    )
                    # Any variable assigned non-constant inside a branch/loop is no longer guaranteed constant.
                    for inner_node in ast.walk(ast.Module(body=list(block), type_ignores=[])):
                        if isinstance(inner_node, ast.Assign):
                            if not _is_constant_or_tautological_expr(inner_node.value, const_vars):
                                for t in inner_node.targets:
                                    if isinstance(t, ast.Name):
                                        const_vars[t.id] = False
                                        var_expr_sig[t.id] = f"branch:{inner_node.lineno}:{ast.dump(inner_node.value)}"
        else:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call) and _is_rac_call(node):
                    _audit_call(node)


def run_host_static_guards(
    code_dir: Path | str,
    *,
    required_checks: Sequence[str] = (),
) -> dict:
    """Execute host fixed static guards on `code_dir`:
    1. `ast.parse` on `.py` and `bash -n` on `.sh`
    2. `reproduce_agent.check_no_raw_data_io` + supplemental anti-bypass checks
    3. `beads_host.check_no_beads_access`
    4. Guard integrity & Δ6 anti-batch `record_analysis_check` source verification
    """
    root = Path(code_dir)
    syntax_info = validate_python_and_shell_syntax(root)

    ra = _load_reproduce_agent_module()
    try:
        ra.check_no_raw_data_io(root)
    except ValueError as exc:
        raise GuardValidationError("RAW_DATA_IO_FORBIDDEN", str(exc)) from exc

    try:
        check_no_beads_access(root)
    except Exception as exc:  # noqa: BLE001
        raise GuardValidationError("BEADS_ACCESS_FORBIDDEN", str(exc)) from exc

    recorded_check_sites: dict[str, list[str]] = {}

    for py in sorted(root.rglob("*.py")):
        rel = py.relative_to(root).as_posix()
        source = py.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)

        rac_names: set[str] = set()
        prim_aliases: set[str] = set()
        torch_aliases: set[str] = set()
        joblib_aliases: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in {"_pickle", "shelve"}:
                        raise GuardValidationError(
                            "RAW_DATA_IO_FORBIDDEN",
                            f"{rel} imports forbidden raw serializer {top!r}; use primitives data layer",
                        )
                    if top == "primitives":
                        prim_aliases.add(alias.asname or "primitives")
                    elif top == "torch":
                        torch_aliases.add(alias.asname or "torch")
                    elif top == "joblib":
                        joblib_aliases.add(alias.asname or "joblib")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                if top in {"_pickle", "shelve"}:
                    raise GuardValidationError(
                        "RAW_DATA_IO_FORBIDDEN",
                        f"{rel} imports from forbidden serializer {top!r}; use primitives data layer",
                    )
                if top in {"numpy", "pickle"} and any(a.name == "*" for a in node.names):
                    raise GuardValidationError(
                        "RAW_DATA_IO_FORBIDDEN",
                        f"{rel} uses wildcard import from {top}; import allowed symbols explicitly",
                    )
                if top == "torch" and any(a.name == "load" for a in node.names):
                    raise GuardValidationError(
                        "RAW_DATA_IO_FORBIDDEN",
                        f"{rel} imports torch.load directly; use primitives.predict_roi",
                    )
                if top == "joblib" and any(a.name == "load" for a in node.names):
                    raise GuardValidationError(
                        "RAW_DATA_IO_FORBIDDEN",
                        f"{rel} imports joblib.load directly; use primitives.load_shard",
                    )
                if top == "primitives":
                    for alias in node.names:
                        if alias.name == "*":
                            raise GuardValidationError(
                                "GUARD_SPOOF_FORBIDDEN",
                                f"{rel} uses `from primitives import *`; import required primitives explicitly",
                            )
                        if alias.name == "record_guard":
                            raise GuardValidationError(
                                "GUARD_SPOOF_FORBIDDEN",
                                f"{rel} imports internal primitives.record_guard directly; "
                                "call primitives.record_analysis_check and primitives loaders/tests instead",
                            )
                        if alias.name == "record_analysis_check":
                            rac_names.add(alias.asname or "record_analysis_check")

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if "guards.json" in val or "LAION_GUARDS_PATH" in val:
                    raise GuardValidationError(
                        "GUARD_SPOOF_FORBIDDEN",
                        f"{rel} references protected guard log ({val!r}); only primitives.py may write guards.json",
                    )
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name):
                    if node.value.id in prim_aliases and node.attr == "record_guard":
                        raise GuardValidationError(
                            "GUARD_SPOOF_FORBIDDEN",
                            f"{rel} calls {node.value.id}.record_guard directly",
                        )
                    if node.value.id in torch_aliases and node.attr == "load":
                        raise GuardValidationError(
                            "RAW_DATA_IO_FORBIDDEN",
                            f"{rel} calls {node.value.id}.load directly; use primitives.predict_roi",
                        )
                    if node.value.id in joblib_aliases and node.attr == "load":
                        raise GuardValidationError(
                            "RAW_DATA_IO_FORBIDDEN",
                            f"{rel} calls {node.value.id}.load directly; use primitives.load_shard",
                        )
                # Catch chained raw numpy loaders like `numpy.lib.npyio.load`
                chain: list[str] = [node.attr]
                cur: ast.AST = node.value
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    chain.append(cur.id)
                    rev = list(reversed(chain))
                    if rev[0] in {"np", "numpy"} and rev[-1] in {"load", "memmap", "fromfile", "read_array"}:
                        raise GuardValidationError(
                            "RAW_DATA_IO_FORBIDDEN",
                            f"{rel} calls {'.'.join(rev)} directly; use primitives.load_* / load_shard",
                        )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {"getattr", "__import__"}:
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value in {
                                "h5py", "_pickle", "record_guard", "record_analysis_check",
                                "load", "loads", "memmap", "fromfile",
                            }:
                                raise GuardValidationError(
                                    "GUARD_OR_IO_BYPASS_FORBIDDEN",
                                    f"{rel} dynamically resolves forbidden symbol {arg.value!r} via {node.func.id}",
                                )

        _audit_scope_statements(
            tree.body,
            rel_file=rel,
            rac_names=rac_names,
            prim_aliases=prim_aliases,
            recorded_sites=recorded_check_sites,
        )

    for sh in sorted(root.rglob("*.sh")):
        rel = sh.relative_to(root).as_posix()
        active = "\n".join(line.split("#", 1)[0] for line in sh.read_text(encoding="utf-8").splitlines())
        if "guards.json" in active or "LAION_GUARDS_PATH" in active:
            raise GuardValidationError(
                "GUARD_SPOOF_FORBIDDEN",
                f"{rel} directly touches guards.json / LAION_GUARDS_PATH",
            )
        if re.search(r"\brecord_guard\b|\brecord_analysis_check\b", active):
            raise GuardValidationError(
                "GUARD_SPOOF_FORBIDDEN",
                f"{rel} invokes record_analysis_check/record_guard in shell; put checks in .py modules",
            )

    missing_static = sorted(set(required_checks) - set(recorded_check_sites))
    if missing_static:
        raise GuardValidationError(
            "MISSING_STATIC_CHECK_CALLS",
            f"Code lacks explicit record_analysis_check call sites for planned checks: {missing_static}",
        )

    return {
        "ast_parse": "PASS",
        "shell_syntax": "PASS",
        "no_raw_data_io": "PASS",
        "no_beads_access": "PASS",
        "py_files": syntax_info["py_files"],
        "sh_files": syntax_info["sh_files"],
        "verified_check_call_sites": recorded_check_sites,
    }


def compute_task_contract_slices_hash(
    run_root: Path | str,
    task_id: str,
    contract_hashes: Mapping[str, str] | None = None,
) -> tuple[list[dict], str]:
    """Extract and verify all `prompt_manifest.json` slice records consumed by `task_id`."""
    root = Path(run_root).resolve()
    manifest_path = root / PROMPT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return [], canonical_sha256([])

    manifest = read_json(manifest_path)
    raw_slices = manifest.get("slices")
    if not isinstance(raw_slices, list):
        raise GuardValidationError("INVALID_PROMPT_MANIFEST", "prompt_manifest.json lacks a slices list")

    matched: list[dict] = []
    suffix = f":{task_id}"
    for entry in raw_slices:
        if not isinstance(entry, dict):
            continue
        single_consumer = entry.get("consumer")
        multi_consumers = entry.get("consumers") or []
        consumer_list = (
            [single_consumer, *multi_consumers]
            if isinstance(single_consumer, str)
            else list(multi_consumers)
        )
        if not any(isinstance(c, str) and (c == task_id or c.endswith(suffix)) for c in consumer_list):
            continue
        src = str(entry.get("source", ""))
        src_sha = str(entry.get("source_sha256", ""))
        if contract_hashes and src in contract_hashes and contract_hashes[src] != src_sha:
            raise GuardValidationError(
                "SLICE_CONTRACT_DRIFT",
                f"Contract slice source {src!r} SHA256 drifted from locked contract",
            )
        matched.append({
            "source": src,
            "selector": str(entry.get("selector", "")),
            "resolved_pointer": str(entry.get("resolved_pointer", "")),
            "source_sha256": src_sha,
            "slice_sha256": str(entry.get("slice_sha256", "")),
        })

    matched.sort(key=lambda r: (r["source"], r["resolved_pointer"], r["selector"], r["slice_sha256"]))
    return matched, canonical_sha256(matched)


class LocalSubprocessRunner:
    """Host local subprocess runner matching `Reproduction.run_container` signature and contract."""

    def __init__(
        self,
        *,
        run_root: Path,
        assets: Mapping[str, Path] | None = None,
        timeout_seconds: int = DEFAULT_TEST_TIMEOUT_SECONDS,
        python_executable: str | None = None,
    ) -> None:
        self.run_root = Path(run_root).resolve()
        self.assets = {k: Path(v).resolve() for k, v in (assets or {}).items()}
        self.timeout_seconds = timeout_seconds
        self.python_executable = python_executable or sys.executable

    def __call__(
        self,
        code: Path,
        output: Path,
        shards: Path,
        mode: str,
        *,
        read_only: bool = True,
    ) -> dict:
        if mode not in {"check", "full"}:
            raise ValueError(f"Invalid execution mode: {mode!r}")

        plan_path = self.run_root / "plan.locked.json"
        locked_plan = read_json(plan_path)
        uses_brain = locked_plan.get("response_source", "measured") in {"model", "both"}
        access = locked_plan.get("data_access") or {}
        mounted = {
            name: path
            for name, path in self.assets.items()
            if access.get(name) and (name != "brain" or uses_brain)
        }

        logs_dir = self.run_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        run_name = f"stage-{mode}-{uuid.uuid4().hex[:12]}"
        log_path = logs_dir / f"{run_name}.log"

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            ro_code = tmp_dir / "code"
            shutil.copytree(code, ro_code, symlinks=False)
            before_map = _local_file_map(ro_code)

            if read_only:
                for p in sorted(ro_code.rglob("*"), reverse=True):
                    os.chmod(p, stat.S_IRUSR | stat.S_IXUSR if p.is_dir() else stat.S_IRUSR)
                os.chmod(ro_code, stat.S_IRUSR | stat.S_IXUSR)

            py_bin_dir = tmp_dir / "pybin"
            py_bin_dir.mkdir()
            for alias_name in ("python", "python3"):
                wrapper = py_bin_dir / alias_name
                wrapper.write_text(
                    f'#!/bin/sh\nexec "{self.python_executable}" "$@"\n',
                    encoding="utf-8",
                )
                os.chmod(wrapper, stat.S_IRWXU)

            py_paths = [str(ROOT)]
            user_site = site.getusersitepackages()
            if isinstance(user_site, str) and Path(user_site).is_dir():
                py_paths.append(user_site)

            probe_env = {**sanitize_model_env(), "PYTHONPATH": os.pathsep.join(py_paths)}
            probe_scipy = subprocess.run(
                [self.python_executable, "-c", "import scipy"],
                capture_output=True,
                env=probe_env,
                timeout=10,
            )
            if probe_scipy.returncode != 0:
                shim_dir = tmp_dir / "scipy_shim"
                _write_scipy_shim_tree(shim_dir)
                py_paths.append(str(shim_dir))

            base_env = sanitize_model_env()
            clean_env = {
                "PATH": f"{py_bin_dir}:{base_env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}",
                "HOME": str(tmp_dir / "home"),
                "MPLCONFIGDIR": str(tmp_dir / "mpl"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join(py_paths),
                "LAION_GUARDS_PATH": str(output / "guards.json"),
                "LAION_SHARDS_DIR": str(shards),
                "LAION_OUT_DIR": str(output),
                "OUTPUT": str(output),
                "LAION_PLAN_PATH": str(plan_path),
            }
            (tmp_dir / "home").mkdir()
            (tmp_dir / "mpl").mkdir()

            laion_key = next((k for k in ("laion", "laion_main") if k in mounted), None)
            if laion_key is not None:
                clean_env["LAION_DATA_ROOT"] = str(mounted[laion_key])
            for key, mpath in mounted.items():
                clean_env[f"LAION_INPUT_{key.upper()}"] = str(mpath)

            try:
                with log_path.open("wb") as handle:
                    proc = subprocess.run(
                        ["bash", "reproduce.sh", mode],
                        cwd=ro_code,
                        stdout=handle,
                        stderr=handle,
                        env=clean_env,
                        timeout=self.timeout_seconds,
                    )
            finally:
                if read_only and ro_code.exists():
                    os.chmod(ro_code, stat.S_IRWXU)
                    for p in ro_code.rglob("*"):
                        os.chmod(p, stat.S_IRWXU if p.is_dir() else (stat.S_IRUSR | stat.S_IWUSR))

            after_map = _local_file_map(ro_code)
            if after_map != before_map:
                raise GuardValidationError(
                    "CODE_TREE_MUTATED_DURING_TEST",
                    "Candidate code mutated its own /code directory during test execution",
                )

        with log_path.open("rb") as handle:
            handle.seek(max(0, log_path.stat().st_size - 4000))
            tail = handle.read().decode("utf-8", errors="replace")
        return {"exit_code": proc.returncode, "log": log_path.name, "tail": tail}


def verify_objective_not_testable_evidence(
    rows: Sequence[dict],
    *,
    out_dir: Path,
    plan: Mapping[str, object],
    assets: Mapping[str, Path] | None = None,
    run_root: Path | None = None,
) -> dict:
    """Host-side objective check for `not_testable` rows (Δ7 execution-side gate; no DeepSeek review here).

    Rejects unsubstantiated `not_testable` claims (or claims asserting an asset/ROI/feature is
    absent when disk or `repo_contract.locked.json` shows it exists). Even when objective absence
    evidence passes, marks `requires_t04c_deepseek_review=True` because T04-B does NOT auto-approve Δ7.
    """
    nt_rows = [r for r in rows if r.get("metric") == "not_testable"]
    if not nt_rows:
        return {
            "has_not_testable": False,
            "objective_evidence_verified": True,
            "requires_t04c_deepseek_review": False,
            "claims": [],
            "issues": [],
        }

    ev_path = out_dir / "not_testable_evidence.json"
    if not ev_path.is_file():
        return {
            "has_not_testable": True,
            "objective_evidence_verified": False,
            "requires_t04c_deepseek_review": True,
            "claims": [r["claim_id"] for r in nt_rows],
            "issues": [
                f"Claims {[r['claim_id'] for r in nt_rows]} reported metric='not_testable' without "
                "objective out/not_testable_evidence.json proof of missing/mismatched assets"
            ],
        }

    try:
        evidence_doc = read_json(ev_path)
    except Exception as exc:  # noqa: BLE001
        return {
            "has_not_testable": True,
            "objective_evidence_verified": False,
            "requires_t04c_deepseek_review": True,
            "claims": [r["claim_id"] for r in nt_rows],
            "issues": [f"Invalid not_testable_evidence.json: {exc}"],
        }

    ev_map = evidence_doc.get("claims") if isinstance(evidence_doc, dict) else None
    if not isinstance(ev_map, dict):
        return {
            "has_not_testable": True,
            "objective_evidence_verified": False,
            "requires_t04c_deepseek_review": True,
            "claims": [r["claim_id"] for r in nt_rows],
            "issues": ["not_testable_evidence.json must contain a 'claims' object keyed by claim_id"],
        }

    contract_doc = None
    if run_root is not None and (Path(run_root) / REPO_CONTRACT_FILENAME).is_file():
        contract_doc = read_json(Path(run_root) / REPO_CONTRACT_FILENAME)

    mounted = {k: Path(v).resolve() for k, v in (assets or {}).items()}
    issues: list[str] = []
    verified_claims: list[str] = []

    for row in nt_rows:
        cid = row["claim_id"]
        spec = ev_map.get(cid)
        if not isinstance(spec, dict):
            issues.append(f"Claim {cid!r} lacks objective entry in not_testable_evidence.json")
            continue
        kind = spec.get("kind")
        asset_name = spec.get("asset")
        target = spec.get("target")
        if kind == "missing_asset_path":
            if not isinstance(asset_name, str) or not isinstance(target, str) or not target.strip():
                issues.append(f"Claim {cid!r}: missing_asset_path requires string 'asset' and 'target'")
                continue
            clean_rel = target.strip().strip("/")
            if ".." in clean_rel.split("/"):
                issues.append(f"Claim {cid!r}: illegal '..' in target {target!r}")
                continue
            if asset_name in mounted and (mounted[asset_name] / clean_rel).exists():
                issues.append(
                    f"Claim {cid!r} falsely claims {asset_name}/{clean_rel} is missing, "
                    "but host verified it exists on disk"
                )
                continue
            verified_claims.append(cid)
        elif kind == "unmounted_asset":
            if not isinstance(asset_name, str) or not asset_name.strip():
                issues.append(f"Claim {cid!r}: unmounted_asset requires string 'asset'")
                continue
            declared = (plan.get("data_access") or {}).get(asset_name) if isinstance(plan.get("data_access"), dict) else None
            if asset_name in mounted and declared:
                issues.append(f"Claim {cid!r} falsely claims asset {asset_name!r} is unmounted")
                continue
            verified_claims.append(cid)
        elif kind == "missing_contract_feature":
            if not isinstance(asset_name, str) or not isinstance(target, str) or not target.strip():
                issues.append(f"Claim {cid!r}: missing_contract_feature requires 'asset' and 'target'")
                continue
            if contract_doc is not None:
                asset_node = (contract_doc.get("assets") or {}).get(asset_name) or {}
                if target in str(asset_node.get("tables") or {}):
                    issues.append(f"Claim {cid!r}: feature/table {target!r} is present in repo_contract")
                    continue
            verified_claims.append(cid)
        else:
            issues.append(
                f"Claim {cid!r}: unsupported objective evidence kind {kind!r} "
                "(expected missing_asset_path, unmounted_asset, or missing_contract_feature)"
            )

    return {
        "has_not_testable": True,
        "objective_evidence_verified": len(issues) == 0 and len(verified_claims) == len(nt_rows),
        "requires_t04c_deepseek_review": True,
        "claims": [r["claim_id"] for r in nt_rows],
        "issues": issues,
    }


def evaluate_ready_for_full(
    *,
    code_dir: Path,
    out_dir: Path,
    plan: dict,
    static_report: dict | None = None,
    assets: Mapping[str, Path] | None = None,
    run_root: Path | None = None,
) -> dict:
    """Evaluate the pre-full-experiment execution gate (`ReadyForFull`).

    Ensures `run_check(full=False)` passing is NEVER treated as proof of full completeness:
    1. Static host guards + 100% of `plan.checks` static call sites verified (Δ6).
    2. `verify_guards(guards.json, plan, full=False)` AND 100% of `plan.checks` present in
       `guards.json["events"]["analysis_check"]`.
    3. Required built-in statistical primitives declared in `plan["statistics"]` are either
       already verified in `guards.json` or imported/wired in `code_dir` (and protocol/ROI
       guards pass).
    4. Every locked claim's `primary_metric` + `control_metrics` is already accounted for in
       `smoke.csv` (`load_results(..., full=True)`), OR has objectively host-verified
       `not_testable` asset-absence evidence (which still flags `requires_t04c_deepseek_review`).
    """
    ra = _load_reproduce_agent_module()
    blocking: list[str] = []

    all_plan_checks = list(plan.get("checks") or [])
    try:
        eff_static = static_report or run_host_static_guards(code_dir, required_checks=all_plan_checks)
        missing_sites = sorted(set(all_plan_checks) - set(eff_static.get("verified_check_call_sites") or {}))
        if missing_sites:
            blocking.append(f"Missing Δ6 static check call sites for plan.checks: {missing_sites}")
    except GuardValidationError as exc:
        blocking.append(f"[{exc.error_code}] {exc}")

    guards_path = out_dir / "guards.json"
    guards_obj: dict = {}
    try:
        guards_obj = ra.verify_guards(guards_path, plan, full=False, code_dir=code_dir)
    except Exception as exc:  # noqa: BLE001
        blocking.append(f"Guard verification failed: {exc}")

    # Check statistical primitive call sites (via AST `ast.Call`, not mere imports!) for
    # built-in tests declared in `plan.statistics`.
    stat_primitive_map = {
        "paired_t": "paired_inference",
        "paired_tost": "paired_inference",
        "exact_sign_flip": "paired_inference",
        "subject_permutation": "structured_permutation",
        "within_subject_roi_permutation": "structured_permutation",
        "mantel": "mantel_permutation",
    }
    called_func_names: set[str] = set()
    for py_file in sorted(code_dir.rglob("*.py")):
        try:
            py_tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
        except SyntaxError:
            continue
        for node in ast.walk(py_tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_func_names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called_func_names.add(node.func.attr)

    for spec in plan.get("statistics") or []:
        if not isinstance(spec, dict):
            continue
        t_name = spec.get("test")
        req_fn = stat_primitive_map.get(str(t_name))
        if req_fn and req_fn not in called_func_names:
            blocking.append(
                f"Planned statistical test {t_name!r} requires calling primitives.{req_fn}(), which has 0 call sites"
            )
        if (
            spec.get("correction") == "holm"
            and int(spec.get("family_size", 1)) > 1
            and "holm_adjust" not in called_func_names
        ):
            blocking.append("Planned Holm correction (family_size > 1) requires calling primitives.holm_adjust()")

    smoke_path = out_dir / "smoke.csv"
    rows: list[dict] = []
    if not smoke_path.is_file():
        blocking.append("Missing smoke.csv; small-sample smoke table has not been produced")
    else:
        try:
            # Check FULL claim + primary_metric + control_metrics coverage on smoke.csv!
            rows = ra.load_results(smoke_path, plan, full=True)
        except Exception as exc:  # noqa: BLE001
            blocking.append(f"Smoke table does not yet cover all locked claims/metrics: {exc}")

    nt_audit = verify_objective_not_testable_evidence(
        rows, out_dir=out_dir, plan=plan, assets=assets, run_root=run_root
    )
    if nt_audit["has_not_testable"]:
        if not nt_audit["objective_evidence_verified"]:
            blocking.extend(nt_audit["issues"])
        if nt_audit["requires_t04c_deepseek_review"]:
            blocking.append(
                f"Claims {nt_audit['claims']} use not_testable; objective evidence checked, "
                "awaiting T04-C DeepSeek independent review confirmation (Δ7)"
            )

    return {
        "ready": len(blocking) == 0,
        "blocking_reasons": blocking,
        "not_testable_audit": nt_audit,
        "analysis_checks_recorded": sorted({
            ev.get("check")
            for ev in (guards_obj.get("events") or {}).get("analysis_check", [])
            if isinstance(ev, dict) and isinstance(ev.get("check"), str)
        }),
    }


def validate_and_test_staged_tree(
    *,
    run_root: Path,
    staging_dir: Path,
    candidate_dir: Path,
    lease_id: str,
    task_id: str,
    base_tree_hash: str,
    staged_tree_hash: str,
    diff_sha256: str,
    contract_hash: str,
    contract_hashes: Mapping[str, str],
    plan: dict,
    assets: Mapping[str, Path] | None = None,
    task_checks: Sequence[str] | None = None,
    task_primary_claims: Sequence[str] | None = None,
    is_prerequisite_loader_only: bool = False,
    container_runner: Callable[..., dict] | None = None,
    timeout_seconds: int = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> dict:
    """Run full T04-B static guards, real `check` execution, guard/table verification, and hash binding."""
    ra = _load_reproduce_agent_module()
    work_dir = Path(run_root).resolve() / "execution"
    work_dir.mkdir(parents=True, exist_ok=True)

    effective_checks = (
        list(task_checks)
        if task_checks is not None
        else list(plan.get("checks") or [])
    )

    # 1) Static AST, shell syntax, check_no_raw_data_io, check_no_beads_access, and Δ6 anti-batch audit.
    static_report = run_host_static_guards(staging_dir, required_checks=effective_checks)

    staged_files = _local_file_map(staging_dir)
    if canonical_sha256(staged_files) != staged_tree_hash:
        raise GuardValidationError("STAGED_HASH_DRIFT", "Staged tree changed before test execution")
    if "reproduce.sh" not in staged_files:
        raise GuardValidationError(
            "MISSING_REPRODUCE_SH",
            "Staged tree lacks reproduce.sh; T04-B requires executing `bash reproduce.sh check`",
        )

    # 2) Execute `bash reproduce.sh check` via existing `run_container` or `LocalSubprocessRunner`.
    runner = container_runner or LocalSubprocessRunner(
        run_root=run_root,
        assets=assets,
        timeout_seconds=timeout_seconds,
    )
    code_short = staged_tree_hash[:16]
    shards_dir = work_dir / "shards" / code_short
    shards_dir.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / f"check-{code_short}-{uuid.uuid4().hex[:6]}"
    out_dir.mkdir(parents=True, exist_ok=False)

    exec_result = runner(staging_dir, out_dir, shards_dir, "check", read_only=True)

    # Verify neither staging_dir nor stable candidate_dir changed during test execution.
    if canonical_sha256(_local_file_map(staging_dir)) != staged_tree_hash:
        raise GuardValidationError(
            "STAGED_TREE_MUTATED",
            "Staging directory was mutated during test execution",
        )
    if canonical_sha256(_local_file_map(candidate_dir)) != base_tree_hash:
        raise GuardValidationError(
            "CANDIDATE_TREE_MUTATED",
            "Stable candidate/ directory was mutated during test execution",
        )

    if exec_result.get("exit_code") != 0:
        tail = str(exec_result.get("tail") or "").strip()
        raise GuardValidationError(
            "TEST_EXECUTION_FAILED",
            f"`bash reproduce.sh check` failed (exit {exec_result.get('exit_code')}, log={exec_result.get('log')}): "
            f"{tail[-500:]}",
        )

    # 3) Verify output directory integrity, `verify_guards`, and `load_results` (`smoke.csv`).
    try:
        out_artifacts = _local_file_map(out_dir)
    except Exception as exc:  # noqa: BLE001
        raise GuardValidationError("INVALID_TEST_OUTPUT_ARTIFACTS", str(exc)) from exc

    guards_path = out_dir / "guards.json"
    if not guards_path.is_file():
        raise GuardValidationError(
            "MISSING_GUARDS_JSON",
            "`bash reproduce.sh check` exited 0 without producing guards.json via primitives",
        )

    scoped_plan = copy.deepcopy(plan)
    scoped_plan["checks"] = effective_checks
    try:
        verified_guards = ra.verify_guards(guards_path, scoped_plan, full=False, code_dir=staging_dir)
    except Exception as exc:  # noqa: BLE001
        raise GuardValidationError("PRIM_GUARD_FAILED", str(exc)) from exc

    # Cross-check that every runtime `analysis_check` event in `guards.json` has a verified Δ6 static call site.
    runtime_checks = [
        ev.get("check")
        for ev in (verified_guards.get("events") or {}).get("analysis_check", [])
        if isinstance(ev, dict) and isinstance(ev.get("check"), str)
    ]
    unverified_runtime = sorted(set(runtime_checks) - set(static_report["verified_check_call_sites"]))
    if unverified_runtime:
        raise GuardValidationError(
            "UNVERIFIED_RUNTIME_CHECK_EVENT",
            f"guards.json contains analysis_check events without verified Δ6 call sites: {unverified_runtime}",
        )

    smoke_path = out_dir / "smoke.csv"
    smoke_rows: list[dict] = []
    if smoke_path.is_file() or not is_prerequisite_loader_only:
        try:
            smoke_rows = ra.load_results(smoke_path, plan, full=False)
        except Exception as exc:  # noqa: BLE001
            raise GuardValidationError("OUTPUT_TABLE_SCHEMA_FAILED", str(exc)) from exc

        if task_primary_claims:
            seen_claims = {r["claim_id"] for r in smoke_rows}
            missing_primary = sorted(set(task_primary_claims) - seen_claims)
            if missing_primary:
                raise GuardValidationError(
                    "MISSING_TASK_PRIMARY_CLAIM_SMOKE",
                    f"smoke.csv lacks rows for task primary_claims: {missing_primary}",
                )

    # Also reject unsubstantiated `not_testable` rows even in `smoke.csv`!
    smoke_nt = verify_objective_not_testable_evidence(
        smoke_rows, out_dir=out_dir, plan=plan, assets=assets, run_root=run_root
    )
    if smoke_nt["has_not_testable"] and not smoke_nt["objective_evidence_verified"]:
        raise GuardValidationError(
            "UNVERIFIED_NOT_TESTABLE",
            "; ".join(smoke_nt["issues"]),
        )

    # 4) Evaluate `ReadyForFull` explicitly so `run_check(full=False)` is NEVER conflated with full readiness.
    ready_info = evaluate_ready_for_full(
        code_dir=staging_dir,
        out_dir=out_dir,
        plan=plan,
        assets=assets,
        run_root=run_root,
    )

    slice_records, contract_slices_sha256 = compute_task_contract_slices_hash(
        run_root, task_id, contract_hashes
    )

    report_payload = {
        "lease_id": lease_id,
        "task_id": task_id,
        "base_tree_hash": base_tree_hash,
        "staged_tree_hash": staged_tree_hash,
        "diff_sha256": diff_sha256,
        "contract_hash": contract_hash,
        "contract_slices_sha256": contract_slices_sha256,
        "contract_slices_used": slice_records,
        "static_guards": static_report,
        "execution": {
            "mode": "check",
            "exit_code": int(exec_result["exit_code"]),
            "log": exec_result.get("log"),
            "out_dir": out_dir.relative_to(Path(run_root).resolve()).as_posix(),
            "out_artifacts": out_artifacts,
            "out_tree_hash": canonical_sha256(out_artifacts),
        },
        "guards_verification": {
            "guards_sha256": sha256_file(guards_path),
            "protocols_used": list(verified_guards.get("protocols_used") or []),
            "called": list(verified_guards.get("called") or []),
            "analysis_checks_recorded": sorted(set(runtime_checks)),
        },
        "table_verification": {
            "present": smoke_path.is_file(),
            "table_file": "smoke.csv" if smoke_path.is_file() else None,
            "table_sha256": sha256_file(smoke_path) if smoke_path.is_file() else None,
            "row_count": len(smoke_rows),
            "claims_seen": sorted({r["claim_id"] for r in smoke_rows}),
        },
        "ready_for_full": ready_info,
    }

    leases_dir = work_dir / "leases"
    leases_dir.mkdir(parents=True, exist_ok=True)
    report_path = leases_dir / f"{lease_id}.test_report.json"
    atomic_json(report_path, report_payload)
    test_report_sha256 = sha256_file(report_path)

    return {
        "report_path": report_path,
        "test_report_sha256": test_report_sha256,
        "contract_slices_sha256": contract_slices_sha256,
        "ready_for_full": ready_info,
        "out_dir": out_dir,
    }


def run_staged_full_experiment(
    *,
    run_root: Path | str,
    code_dir: Path | str,
    check_out_dir: Path | str,
    plan: dict,
    assets: Mapping[str, Path | str] | None = None,
    container_runner: Callable[..., dict] | None = None,
    timeout_seconds: int = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> dict:
    """Execute `bash reproduce.sh full` ONLY after `ReadyForFull` passes on this exact code tree.

    Produces `results.csv`, `guards.json`, and optional `figures/*.png` validated via
    `reproduce_agent.verify_guards(..., full=True)` and `reproduce_agent.load_results(..., full=True)`,
    directly compatible with `Reproduction.clean_verify`.
    """
    ra = _load_reproduce_agent_module()
    resolved_root = Path(run_root).resolve()
    resolved_code = Path(code_dir).resolve()
    resolved_check_out = Path(check_out_dir).resolve()
    norm_assets = {k: Path(v).resolve() for k, v in (assets or {}).items()}

    code_map = _local_file_map(resolved_code)
    code_tree_hash = canonical_sha256(code_map)

    ready = evaluate_ready_for_full(
        code_dir=resolved_code,
        out_dir=resolved_check_out,
        plan=plan,
        assets=norm_assets,
        run_root=resolved_root,
    )
    if not ready["ready"]:
        raise GuardValidationError(
            "NOT_READY_FOR_FULL",
            "Refusing to start full experiment (`run_check(full=False)` alone is insufficient): "
            + "; ".join(ready["blocking_reasons"]),
        )

    work_dir = resolved_root / "execution"
    code_short = code_tree_hash[:16]
    shards_dir = work_dir / "shards" / code_short
    shards_dir.mkdir(parents=True, exist_ok=True)
    full_out_dir = work_dir / f"full-{code_short}-{uuid.uuid4().hex[:6]}"
    full_out_dir.mkdir(parents=True, exist_ok=False)

    runner = container_runner or LocalSubprocessRunner(
        run_root=resolved_root,
        assets=norm_assets,
        timeout_seconds=timeout_seconds,
    )
    result = runner(resolved_code, full_out_dir, shards_dir, "full", read_only=True)
    if canonical_sha256(_local_file_map(resolved_code)) != code_tree_hash:
        raise GuardValidationError("CODE_TREE_MUTATED", "Code tree changed during full experiment")
    if result.get("exit_code") != 0:
        raise GuardValidationError(
            "FULL_EXPERIMENT_FAILED",
            f"`bash reproduce.sh full` failed (exit {result.get('exit_code')}): {str(result.get('tail', ''))[-500:]}",
        )

    out_artifacts = _local_file_map(full_out_dir)
    guards = ra.verify_guards(full_out_dir / "guards.json", plan, full=True, code_dir=resolved_code)
    rows = ra.load_results(full_out_dir / "results.csv", plan, full=True)
    nt_full = verify_objective_not_testable_evidence(
        rows, out_dir=full_out_dir, plan=plan, assets=norm_assets, run_root=resolved_root
    )
    if nt_full["has_not_testable"] and not nt_full["objective_evidence_verified"]:
        raise GuardValidationError("UNVERIFIED_NOT_TESTABLE", "; ".join(nt_full["issues"]))
    if plan.get("require_figures") and not list((full_out_dir / "figures").glob("*.png")):
        raise GuardValidationError(
            "MISSING_REQUIRED_FIGURES",
            "Full run must write at least one PNG under /out/figures/",
        )

    return {
        "ok": True,
        "code_tree_hash": code_tree_hash,
        "out_dir": full_out_dir,
        "out_artifacts": out_artifacts,
        "out_tree_hash": canonical_sha256(out_artifacts),
        "rows": rows,
        "guards": guards,
    }


def verify_clean_replay_compatibility(
    *,
    run_root: Path | str,
    code_dir: Path | str,
    plan: dict,
    assets: Mapping[str, Path | str] | None = None,
    container_runner: Callable[..., dict] | None = None,
    timeout_seconds: int = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> dict:
    """Run the exact deterministic replay step of `Reproduction.clean_verify` (without LLM final audit).

    Copies `code_dir` into an isolated frozen snapshot, runs `full` with clean shards, and
    verifies via `reproduce_agent.file_map` -> `verify_guards(full=True)` -> `load_results(full=True)`.
    """
    ra = _load_reproduce_agent_module()
    resolved_root = Path(run_root).resolve()
    resolved_code = Path(code_dir).resolve()
    norm_assets = {k: Path(v).resolve() for k, v in (assets or {}).items()}

    code_map = _local_file_map(resolved_code)
    code_digest = canonical_sha256(code_map)[:16]
    work_dir = resolved_root / "execution"
    work_dir.mkdir(parents=True, exist_ok=True)

    replay_copy = work_dir / f"replay_code-{code_digest}-{uuid.uuid4().hex[:6]}"
    shutil.copytree(resolved_code, replay_copy, symlinks=False)
    if _local_file_map(replay_copy) != code_map:
        raise ValueError("Code changed during replay copy")

    out_dir = work_dir / f"clean_replay-{code_digest}-{uuid.uuid4().hex[:6]}"
    clean_shards = work_dir / f"clean_shards-{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=False)
    clean_shards.mkdir(parents=True, exist_ok=False)

    runner = container_runner or LocalSubprocessRunner(
        run_root=resolved_root,
        assets=norm_assets,
        timeout_seconds=timeout_seconds,
    )
    result = runner(replay_copy, out_dir, clean_shards, "full", read_only=True)
    if result.get("exit_code") != 0:
        raise RuntimeError(f"Independent replay failed ({result.get('log')}): {str(result.get('tail', ''))[-600:]}")

    artifacts = _local_file_map(out_dir)
    guards = ra.verify_guards(out_dir / "guards.json", plan, full=True, code_dir=replay_copy)
    rows = ra.load_results(out_dir / "results.csv", plan, full=True)
    if plan.get("require_figures") and not list((out_dir / "figures").glob("*.png")):
        raise ValueError("Independent replay did not produce figures under figures/")

    return {
        "code": code_map,
        "code_tree_hash": canonical_sha256(code_map),
        "out_dir": out_dir,
        "artifacts": artifacts,
        "guards": guards,
        "rows": rows,
    }


def verify_submission_evidence_hashes(submission_path: Path | str) -> dict:
    """Independently recompute and verify all T04-B execution hashes from disk for future T04-C binding."""
    sub_file = Path(submission_path).resolve()
    if not sub_file.is_file():
        raise FileNotFoundError(f"Submission manifest not found: {sub_file}")
    sub = read_json(sub_file)

    leases_dir = sub_file.parent
    run_root = leases_dir.parent.parent
    lease_id = sub["lease_id"]
    lease_doc = read_json(leases_dir / f"{lease_id}.json")

    candidate_dir = Path(lease_doc["candidate_dir"])
    staging_dir = Path(lease_doc["staging_dir"])

    live_base_map = _local_file_map(candidate_dir)
    live_staged_map = _local_file_map(staging_dir)
    if canonical_sha256(live_base_map) != sub["base_tree_hash"]:
        raise ValueError("base_tree_hash mismatch against candidate/ on disk")
    if canonical_sha256(live_staged_map) != sub["staged_tree_hash"]:
        raise ValueError("staged_tree_hash mismatch against staging_dir on disk")

    diff_path = leases_dir / sub["diff_artifact"]
    if not diff_path.is_file() or sha256_file(diff_path) != sub["diff_sha256"]:
        raise ValueError("diff_sha256 mismatch against persisted diff artifact")

    # Regenerate host `difflib` diff directly from candidate_dir vs staging_dir to prove the diff
    # matches actual tree contents and was not forged or hand-authored.
    touched = sorted(set(sub.get("added_files", [])) | set(sub.get("modified_files", [])))
    regen_chunks: list[str] = []
    for rel_p in touched:
        if rel_p in live_base_map:
            old_raw = (candidate_dir / rel_p).read_text(encoding="utf-8")
            old_lines = [ln if ln.endswith("\n") else ln + "\n" for ln in old_raw.splitlines(keepends=True)]
            fromfile = f"a/{rel_p}"
        else:
            old_lines = []
            fromfile = "/dev/null"
        new_raw = (staging_dir / rel_p).read_text(encoding="utf-8")
        new_lines = [ln if ln.endswith("\n") else ln + "\n" for ln in new_raw.splitlines(keepends=True)]
        regen_chunks.append("".join(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=f"b/{rel_p}")))
    regen_diff = "\n".join(c.rstrip("\n") for c in regen_chunks if c).rstrip("\n") + "\n"
    if sha256_text(regen_diff) != sub["diff_sha256"]:
        raise ValueError("Persisted diff does not match host difflib regeneration from base/staged trees")

    report_path = leases_dir / sub["test_report_artifact"]
    if not report_path.is_file() or sha256_file(report_path) != sub["test_report_sha256"]:
        raise ValueError("test_report_sha256 mismatch against persisted test_report.json")
    report_doc = read_json(report_path)

    out_dir = run_root / report_doc["execution"]["out_dir"]
    live_out_map = _local_file_map(out_dir)
    if live_out_map != report_doc["execution"]["out_artifacts"] or canonical_sha256(live_out_map) != report_doc["execution"]["out_tree_hash"]:
        raise ValueError("Test output artifacts on disk diverged from test_report.json")

    _, live_slices_hash = compute_task_contract_slices_hash(
        run_root,
        sub["task_id"],
        lease_doc.get("contract_hashes") or {},
    )
    if live_slices_hash != sub["contract_slices_sha256"]:
        raise ValueError("contract_slices_sha256 mismatch against prompt_manifest.json")

    return {
        "verified": True,
        "lease_id": lease_id,
        "task_id": sub["task_id"],
        "base_tree_hash": sub["base_tree_hash"],
        "staged_tree_hash": sub["staged_tree_hash"],
        "diff_sha256": sub["diff_sha256"],
        "test_report_sha256": sub["test_report_sha256"],
        "contract_slices_sha256": sub["contract_slices_sha256"],
    }
