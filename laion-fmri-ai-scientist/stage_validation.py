"""T04-B Deterministic Hash/Diff Verification, Host Static Guards, Δ6 Check Audit, and Test Execution.

Implements ONLY the T04-B gate:
1. Verifiable execution-side hashes (`base_tree_hash`, `staged_tree_hash`, `diff_sha256`,
   `test_report_sha256`, `contract_slices_sha256`) built on `file_map` + `canonical_sha256`
   and host-generated `difflib` Unified Diff (never model-authored or replayed).
2. Direct host fixed guards (no second check-mapping DSL):
   - `ast.parse` on all `.py` files and `bash -n` on all `.sh` files,
   - `reproduce_agent.check_no_raw_data_io` + supplemental anti-bypass checks,
   - `beads_host.check_no_beads_access`,
   - Δ6 anti-batch `record_analysis_check` source audit (literal check IDs; blocking loops
     over `plan["checks"]`, literal `True`, tautologies such as `cond or True` / `1 == 1` /
     `x == x`, direct `record_guard` calls, and direct `guards.json` writes). Shared real
     predicates and `ok or False` stay allowed.
3. Real test execution inside the same mount view as `Reproduction.run_container`
   (`/code`, `/out`, `/shards`, `/support/primitives.py`, `/inputs/<asset>`, `/plan.json`),
   reusing `reproduce_agent.verify_guards` and `reproduce_agent.load_results`:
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
import collections
import copy
import difflib
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from beads_host import BEADS_DB_FILENAME, BEADS_DIRNAME, check_no_beads_access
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

_SCIPY_IMPORT_BLOCK = (
    "from scipy.integrate import quad\n"
    "from scipy.optimize import brentq\n"
    "from scipy.stats import chi2, norm, t"
)
_PRIVATE_MATH_IMPORT = "from _primitives_math_fallback import brentq, chi2, norm, quad, t"

# Private helper. Never registered as sys.modules["scipy"] and never written as a scipy package.
_PRIVATE_MATH_SOURCE = '''"""Student-t, normal, chi-square, Simpson quad, and bisection root finder.

Used only when the target interpreter has no real scipy. Not a scipy module.
"""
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

def _reg_gamma_p(a, z):
    """Regularized lower incomplete gamma P(a, z)."""
    if a <= 0.0:
        raise ValueError("shape a must be positive")
    if z <= 0.0:
        return 0.0
    log_pre = -z + a * math.log(z) - math.lgamma(a)
    if z < a + 1.0:
        term = 1.0 / a
        acc = term
        k = 1.0
        for _ in range(2000):
            term *= z / (a + k)
            acc += term
            if abs(term) <= abs(acc) * 1e-16:
                break
            k += 1.0
        p = acc * math.exp(log_pre) if log_pre > -745.0 else 0.0
        return min(1.0, max(0.0, p))
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    q = h * math.exp(log_pre) if log_pre > -745.0 else 0.0
    q = min(1.0, max(0.0, q))
    return min(1.0, max(0.0, 1.0 - q))

class _Chi2:
    @staticmethod
    def pdf(x, df):
        xv = float(x)
        if xv <= 0.0:
            return 0.0
        k2 = 0.5 * float(df)
        return math.exp((k2 - 1.0) * math.log(xv) - 0.5 * xv - k2 * math.log(2.0) - math.lgamma(k2))

    @staticmethod
    def cdf(x, df):
        xv = float(x)
        if xv <= 0.0:
            return 0.0
        return _reg_gamma_p(0.5 * float(df), 0.5 * xv)

    @staticmethod
    def ppf(q, df):
        p = float(q)
        k = float(df)
        if p <= 0.0:
            return 0.0
        if p >= 1.0:
            return float("inf")
        lo, hi = 0.0, max(k, 1.0)
        while _Chi2.cdf(hi, k) < p:
            hi *= 2.0
            if hi > 1e12:
                break
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _Chi2.cdf(mid, k) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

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


_CACHED_RA_MODULE: object | None = None


def load_private_math_fallback() -> types.ModuleType:
    """Load the math helper as a private module. Does not touch sys.modules['scipy']."""
    module = types.ModuleType("_primitives_math_fallback")
    exec(compile(_PRIVATE_MATH_SOURCE, "<_primitives_math_fallback>", "exec"), module.__dict__)  # noqa: S102
    return module


def _patch_primitives_source(source: str, replacement: str) -> str:
    if _SCIPY_IMPORT_BLOCK not in source:
        raise RuntimeError("primitives.py no longer has the expected scipy import block")
    return source.replace(_SCIPY_IMPORT_BLOCK, replacement, 1)


def _load_reproduce_agent_module():
    """Load reproduce_agent validators.

    Real scipy is imported normally when it is installed. Otherwise primitives and
    reproduce_agent are compiled into private modules backed by load_private_math_fallback().
    sys.modules['scipy'] is never inserted or replaced.
    """
    global _CACHED_RA_MODULE
    if _CACHED_RA_MODULE is not None:
        return _CACHED_RA_MODULE
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if importlib.util.find_spec("scipy") is not None:
        import reproduce_agent as ra
        _CACHED_RA_MODULE = ra
        return ra

    fallback = load_private_math_fallback()
    prim_path = ROOT / "primitives.py"
    prim_src = _patch_primitives_source(
        prim_path.read_text(encoding="utf-8"),
        "quad, brentq, chi2, norm, t = _HOST_FALLBACK.quad, _HOST_FALLBACK.brentq, "
        "_HOST_FALLBACK.chi2, _HOST_FALLBACK.norm, _HOST_FALLBACK.t",
    )
    prim_mod = types.ModuleType("_private_primitives")
    prim_mod.__file__ = str(prim_path)
    prim_mod.__dict__["_HOST_FALLBACK"] = fallback
    exec(compile(prim_src, str(prim_path), "exec"), prim_mod.__dict__)  # noqa: S102

    ra_path = ROOT / "reproduce_agent.py"
    ra_tree = ast.parse(ra_path.read_text(encoding="utf-8"), filename=str(ra_path))
    new_body: list[ast.stmt] = []
    for stmt in ra_tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "primitives":
            for alias in stmt.names:
                new_body.append(ast.Assign(
                    targets=[ast.Name(id=alias.asname or alias.name, ctx=ast.Store())],
                    value=ast.Attribute(
                        value=ast.Name(id="_PRIVATE_PRIMITIVES", ctx=ast.Load()),
                        attr=alias.name,
                        ctx=ast.Load(),
                    ),
                ))
        else:
            new_body.append(stmt)
    ra_tree.body = new_body
    ast.fix_missing_locations(ra_tree)
    ra_mod = types.ModuleType("_private_reproduce_agent")
    ra_mod.__file__ = str(ra_path)
    ra_mod.__dict__["_PRIVATE_PRIMITIVES"] = prim_mod
    exec(compile(ra_tree, str(ra_path), "exec"), ra_mod.__dict__)  # noqa: S102
    _CACHED_RA_MODULE = ra_mod
    return ra_mod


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


def _static_truth(node: ast.AST, const_vars: Mapping[str, bool | None]) -> bool | None:
    """Return True/False when `node` is a known constant, else None.

    `cond or True` is True. `cond or False` is None when `cond` is dynamic.
    `len(x) >= 0` stays None: it is not folded here.
    """
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Name):
        if node.id in const_vars:
            return const_vars[node.id]
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _static_truth(node.operand, const_vars)
        return None if inner is None else (not inner)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _static_truth(node.operand, const_vars)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "bool" and len(node.args) == 1 and not node.keywords:
            return _static_truth(node.args[0], const_vars)
        return None
    if isinstance(node, ast.BoolOp):
        parts = [_static_truth(value, const_vars) for value in node.values]
        if isinstance(node.op, ast.Or):
            if any(part is True for part in parts):
                return True
            if all(part is False for part in parts):
                return False
            return None
        if any(part is False for part in parts):
            return False
        if all(part is True for part in parts):
            return True
        return None
    if isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators):
        if len(node.ops) == 1 and ast.dump(node.left) == ast.dump(node.comparators[0]):
            op = node.ops[0]
            if isinstance(op, (ast.Eq, ast.LtE, ast.GtE, ast.Is)):
                return True
            if isinstance(op, (ast.NotEq, ast.Lt, ast.Gt, ast.IsNot)):
                return False
        literals: list[object] = []
        for item in (node.left, *node.comparators):
            if isinstance(item, ast.Constant) and not isinstance(item.value, (dict, list, set)):
                literals.append(item.value)
            else:
                return None
        held = True
        for op, left, right in zip(node.ops, literals, literals[1:]):
            if isinstance(op, ast.Eq):
                held = left == right
            elif isinstance(op, ast.NotEq):
                held = left != right
            elif isinstance(op, ast.Lt):
                held = left < right  # type: ignore[operator]
            elif isinstance(op, ast.LtE):
                held = left <= right  # type: ignore[operator]
            elif isinstance(op, ast.Gt):
                held = left > right  # type: ignore[operator]
            elif isinstance(op, ast.GtE):
                held = left >= right  # type: ignore[operator]
            else:
                return None
            if not held:
                return False
        return True
    if isinstance(node, ast.IfExp):
        test = _static_truth(node.test, const_vars)
        if test is True:
            return _static_truth(node.body, const_vars)
        if test is False:
            return _static_truth(node.orelse, const_vars)
        body = _static_truth(node.body, const_vars)
        other = _static_truth(node.orelse, const_vars)
        if body is True and other is True:
            return True
        if body is False and other is False:
            return False
        return None
    return None


def _is_constant_or_tautological_expr(
    node: ast.AST,
    const_vars: Mapping[str, bool | None],
) -> bool:
    """Return True when `node` is a constant or a tautology such as `cond or True` or `x == x`."""
    return _static_truth(node, const_vars) is not None


def _audit_scope_statements(
    stmts: Sequence[ast.stmt],
    *,
    rel_file: str,
    rac_names: set[str],
    prim_aliases: set[str],
    recorded_sites: dict[str, list[str]],
    inherited_const_vars: Mapping[str, bool | None] | None = None,
) -> None:
    """Walk statements in order, tracking constant assignments and auditing `record_analysis_check`."""
    const_vars: dict[str, bool | None] = dict(inherited_const_vars or {})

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
            truth = _static_truth(stmt.value, const_vars)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if tgt.id in rac_names:
                        raise GuardValidationError(
                            "DELTA6_BATCH_CHECK_SPOOF",
                            f"{rel_file}:{stmt.lineno} aliasing record_analysis_check to {tgt.id!r} is forbidden",
                        )
                    const_vars[tgt.id] = truth
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            const_vars[elt.id] = truth
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            const_vars[stmt.target.id] = _static_truth(stmt.value, const_vars)
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            const_vars[stmt.target.id] = None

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
                    for inner_node in ast.walk(ast.Module(body=list(block), type_ignores=[])):
                        if isinstance(inner_node, ast.Assign):
                            if _static_truth(inner_node.value, const_vars) is None:
                                for t in inner_node.targets:
                                    if isinstance(t, ast.Name):
                                        const_vars[t.id] = None
        else:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call) and _is_rac_call(node):
                    _audit_call(node)


_PROTECTED_LAION_ENV_VARS = frozenset({
    "LAION_STAGES_DIR",
    "LAION_FIT_DIR",
    "LAION_OUT_DIR",
    "LAION_SHARDS_DIR",
    "LAION_GUARDS_PATH",
    "LAION_DATA_ROOT",
})


def _is_protected_env_name(name: str) -> bool:
    return name in _PROTECTED_LAION_ENV_VARS or name.startswith("LAION_")


def _is_protected_env_key(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        if _is_protected_env_name(expr.value):
            return expr.value
    return None


def _is_environ_ref(expr: ast.AST, *, os_aliases: set[str], environ_aliases: set[str]) -> bool:
    if isinstance(expr, ast.Name) and expr.id in environ_aliases:
        return True
    if isinstance(expr, ast.Attribute) and expr.attr == "environ":
        if isinstance(expr.value, ast.Name) and expr.value.id in os_aliases:
            return True
    return False


def _audit_env_tampering(
    tree: ast.AST,
    *,
    rel: str,
    os_aliases: set[str],
    environ_aliases: set[str],
) -> None:
    for node in ast.walk(tree):
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = list(node.targets)
        for tgt in targets:
            if isinstance(tgt, ast.Subscript) and _is_environ_ref(
                tgt.value, os_aliases=os_aliases, environ_aliases=environ_aliases
            ):
                key = _is_protected_env_key(tgt.slice)
                if key is not None:
                    raise GuardValidationError(
                        "ENV_TAMPER_FORBIDDEN",
                        f"{rel} mutates protected environment variable {key!r}",
                    )
                if not (isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str)):
                    raise GuardValidationError(
                        "ENV_TAMPER_FORBIDDEN",
                        f"{rel} uses dynamic key to mutate os.environ",
                    )
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in os_aliases
                and node.func.attr in {"putenv", "unsetenv"}
                and node.args
            ):
                arg0 = node.args[0]
                key = _is_protected_env_key(arg0)
                if key is not None:
                    raise GuardValidationError(
                        "ENV_TAMPER_FORBIDDEN",
                        f"{rel} calls {node.func.value.id}.{node.func.attr}({key!r})",
                    )
                if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                    raise GuardValidationError(
                        "ENV_TAMPER_FORBIDDEN",
                        f"{rel} calls {node.func.value.id}.{node.func.attr} with dynamic key",
                    )
            if isinstance(node.func, ast.Attribute) and _is_environ_ref(
                node.func.value, os_aliases=os_aliases, environ_aliases=environ_aliases
            ):
                if node.func.attr in {"update", "setdefault", "pop"}:
                    for kw in node.keywords:
                        if kw.arg is None or _is_protected_env_name(kw.arg):
                            raise GuardValidationError(
                                "ENV_TAMPER_FORBIDDEN",
                                f"{rel} mutates protected or unpacked environment key {kw.arg!r} via environ.{node.func.attr}",
                            )
                    if node.func.attr in {"setdefault", "pop"} and node.args:
                        arg0 = node.args[0]
                        key = _is_protected_env_key(arg0)
                        if key is not None:
                            raise GuardValidationError(
                                "ENV_TAMPER_FORBIDDEN",
                                f"{rel} mutates protected environment variable {key!r} via environ.{node.func.attr}",
                            )
                        if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                            raise GuardValidationError(
                                "ENV_TAMPER_FORBIDDEN",
                                f"{rel} calls environ.{node.func.attr} with dynamic key",
                            )
                    elif node.func.attr == "update":
                        for arg in node.args:
                            for inner in ast.walk(arg):
                                if isinstance(inner, ast.keyword) and inner.arg and _is_protected_env_name(inner.arg):
                                    raise GuardValidationError(
                                        "ENV_TAMPER_FORBIDDEN",
                                        f"{rel} mutates protected environment variable {inner.arg!r} via environ.update",
                                    )
                                if isinstance(inner, ast.Constant) and isinstance(inner.value, str) and _is_protected_env_name(inner.value):
                                    raise GuardValidationError(
                                        "ENV_TAMPER_FORBIDDEN",
                                        f"{rel} mutates protected environment variable {inner.value!r} via environ.update",
                                    )
                            is_safe_literal_dict = (
                                isinstance(arg, ast.Dict)
                                and all(
                                    isinstance(k, ast.Constant)
                                    and isinstance(k.value, str)
                                    and not _is_protected_env_name(k.value)
                                    for k in arg.keys
                                )
                            )
                            is_safe_dict_call = (
                                isinstance(arg, ast.Call)
                                and isinstance(arg.func, ast.Name)
                                and arg.func.id == "dict"
                                and not arg.args
                                and all(
                                    kw.arg is not None and not _is_protected_env_name(kw.arg)
                                    for kw in arg.keywords
                                )
                            )
                            if not (is_safe_literal_dict or is_safe_dict_call):
                                raise GuardValidationError(
                                    "ENV_TAMPER_FORBIDDEN",
                                    f"{rel} calls environ.update with non-literal or non-static mapping",
                                )


def run_host_static_guards(
    code_dir: Path | str,
    *,
    required_checks: Sequence[str] = (),
    check_scope_files: Sequence[str] | None = None,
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
        os_aliases: set[str] = set()
        environ_aliases: set[str] = set()
        docstring_node_ids: set[int] = set()

        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_node_ids.add(id(node.body[0].value))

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
                    elif top == "os":
                        os_aliases.add(alias.asname or "os")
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
                        f"{rel} imports torch.load directly; use primitives data layer (or load_input_* / predict_roi)",
                    )
                if top == "joblib" and any(a.name == "load" for a in node.names):
                    raise GuardValidationError(
                        "RAW_DATA_IO_FORBIDDEN",
                        f"{rel} imports joblib.load directly; use primitives.load_input_* / load_shard",
                    )
                if top == "os":
                    for alias in node.names:
                        if alias.name == "environ":
                            environ_aliases.add(alias.asname or "environ")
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
                if id(node) in docstring_node_ids:
                    continue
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
                            f"{rel} calls {node.value.id}.load directly; use primitives data layer (or load_input_* / predict_roi)",
                        )
                    if node.value.id in joblib_aliases and node.attr == "load":
                        raise GuardValidationError(
                            "RAW_DATA_IO_FORBIDDEN",
                            f"{rel} calls {node.value.id}.load directly; use primitives.load_input_* / load_shard",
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
                            f"{rel} calls {'.'.join(rev)} directly; use primitives.load_input_* / load_stage_artifact / load_shard",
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

        _audit_env_tampering(
            tree,
            rel=rel,
            os_aliases=os_aliases,
            environ_aliases=environ_aliases,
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
        if re.search(r"\b(?:export\s+|env\s+)?LAION_(?:STAGES_DIR|FIT_DIR|OUT_DIR|SHARDS_DIR|DATA_ROOT)\s*=", active):
            raise GuardValidationError(
                "ENV_TAMPER_FORBIDDEN",
                f"{rel} overrides protected LAION_* directory environment variable",
            )
        if re.search(r"\brecord_guard\b|\brecord_analysis_check\b", active):
            raise GuardValidationError(
                "GUARD_SPOOF_FORBIDDEN",
                f"{rel} invokes record_analysis_check/record_guard in shell; put checks in .py modules",
            )

    if check_scope_files is not None:
        scope_set = {Path(p).as_posix() for p in check_scope_files}
        scoped_check_sites = {
            chk: filtered
            for chk, sites in recorded_check_sites.items()
            if (filtered := [s for s in sites if s.split(":", 1)[0] in scope_set])
        }
    else:
        scoped_check_sites = recorded_check_sites

    missing_static = sorted(set(required_checks) - set(scoped_check_sites))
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
        "verified_check_call_sites": scoped_check_sites,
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


class _RunRootWriteGuard:
    """Restore run_root files outside the execution output dirs if a runner mutates them.

    The default mount namespace cannot see this tree. A custom runner still runs on the
    host, so submit records a digest and puts the bytes back when they change.
    """

    def __init__(self, run_root: Path, allowed_dirs: Sequence[Path]) -> None:
        self.run_root = Path(run_root).resolve()
        self.allowed = tuple(Path(path).resolve() for path in allowed_dirs)
        self._files: dict[str, bytes] = {}
        self._dirs: set[str] = set()
        self._links: dict[str, str] = {}

    def _allowed(self, path: Path) -> bool:
        resolved = path.resolve() if not path.is_symlink() else path.parent.resolve() / path.name
        return any(resolved == allowed or resolved.is_relative_to(allowed) for allowed in self.allowed)

    def _capture(self) -> None:
        self._files.clear()
        self._dirs.clear()
        self._links.clear()
        if not self.run_root.exists():
            return
        for path in self.run_root.rglob("*"):
            if self._allowed(path):
                continue
            rel = path.relative_to(self.run_root).as_posix()
            if path.is_symlink():
                self._links[rel] = os.readlink(path)
            elif path.is_file():
                self._files[rel] = path.read_bytes()
            elif path.is_dir():
                self._dirs.add(rel)

    def _dirty(self) -> bool:
        live_files: dict[str, bytes] = {}
        live_dirs: set[str] = set()
        live_links: dict[str, str] = {}
        if self.run_root.exists():
            for path in self.run_root.rglob("*"):
                if self._allowed(path):
                    continue
                rel = path.relative_to(self.run_root).as_posix()
                if path.is_symlink():
                    live_links[rel] = os.readlink(path)
                elif path.is_file():
                    live_files[rel] = path.read_bytes()
                elif path.is_dir():
                    live_dirs.add(rel)
        self._live = (live_files, live_dirs, live_links)
        return live_files != self._files or live_dirs != self._dirs or live_links != self._links

    def _rollback(self) -> None:
        live_files, live_dirs, live_links = self._live
        for rel in sorted(set(live_files) | set(live_links) - set(self._files) - set(self._links), reverse=True):
            target = self.run_root / rel
            if target.is_symlink() or target.is_file():
                target.unlink(missing_ok=True)
        for rel in sorted(live_dirs - self._dirs, reverse=True):
            target = self.run_root / rel
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
        for rel in sorted(self._dirs):
            (self.run_root / rel).mkdir(parents=True, exist_ok=True)
        for rel, payload in self._files.items():
            target = self.run_root / rel
            if target.is_symlink():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.read_bytes() != payload:
                target.write_bytes(payload)
        for rel, dest in self._links.items():
            target = self.run_root / rel
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to(dest)

    def __enter__(self) -> "_RunRootWriteGuard":
        self._capture()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._dirty():
            return False
        beads_changed = any(
            rel == BEADS_DIRNAME or rel.startswith(f"{BEADS_DIRNAME}/")
            for rel in set(self._live[0]) ^ set(self._files)
        ) or any(
            (rel == BEADS_DIRNAME or rel.startswith(f"{BEADS_DIRNAME}/")) and self._live[0].get(rel) != payload
            for rel, payload in self._files.items()
        )
        self._rollback()
        if exc_type is not None:
            return False
        if beads_changed:
            raise GuardValidationError(
                "BEADS_MUTATED_DURING_EXECUTION",
                "Staged execution changed .beads; the bytes were restored and the submission was rejected",
            )
        raise GuardValidationError(
            "HOST_RUN_ROOT_MUTATED",
            "Staged execution changed host files outside /out and /shards; those writes were removed",
        )


def _guarded_runner_call(
    run_root: Path,
    allowed_dirs: Sequence[Path],
    runner: Callable[..., dict],
    code: Path,
    output: Path,
    shards: Path,
    mode: str,
) -> dict:
    with _RunRootWriteGuard(run_root, allowed_dirs):
        return runner(code, output, shards, mode, read_only=True)


def _target_has_scipy(python_executable: str) -> bool:
    cached = getattr(_target_has_scipy, "_cache", None)
    if isinstance(cached, dict) and python_executable in cached:
        return cached[python_executable]
    proc = subprocess.run(
        [python_executable, "-c", "import scipy"],
        capture_output=True,
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=10,
    )
    found = proc.returncode == 0
    cache = cached if isinstance(cached, dict) else {}
    cache[python_executable] = found
    _target_has_scipy._cache = cache  # type: ignore[attr-defined]
    return found


def _mount_view_script(
    *,
    root: Path,
    code_copy: Path,
    output: Path,
    shards: Path,
    support: Path,
    plan_path: Path,
    mounted: Mapping[str, Path],
    mode: str,
    read_only: bool,
) -> str:
    """Shell that bind-mounts the run_container view and execs chroot as PID 1."""
    q = lambda value: shlex.quote(str(value))
    lines = ["set -eu", f"root={q(root)}", 'mount --bind "$root" "$root"']
    for system in ("/usr", "/lib", "/lib64", "/bin", "/etc"):
        lines.append(
            f'if [ -e {q(system)} ]; then mkdir -p "$root"{system}; '
            f'mount --bind {q(system)} "$root"{system}; '
            f'mount -o remount,bind,ro "$root"{system}; fi'
        )
    lines.append(
        'mkdir -p "$root/dev" "$root/tmp" "$root/proc" "$root/code" "$root/out" '
        '"$root/shards" "$root/support" "$root/inputs"'
    )
    lines.append('mount -t tmpfs -o mode=1777 tmpfs "$root/tmp"')
    lines.append('mkdir -p "$root/tmp/mpl"')
    lines.append(
        'for node in null zero urandom; do : > "$root/dev/$node"; '
        'mount --bind "/dev/$node" "$root/dev/$node"; done'
    )
    lines.append('mount -t proc proc "$root/proc"')
    lines.append(f'mount --bind {q(code_copy)} "$root/code"')
    if read_only:
        lines.append('mount -o remount,bind,ro "$root/code"')
    lines.append(f'mount --bind {q(output)} "$root/out"')
    lines.append(f'mount --bind {q(shards)} "$root/shards"')
    for path in sorted(support.iterdir()):
        if not path.is_file():
            continue
        lines.append(f': > "$root/support/{path.name}"')
        lines.append(f'mount --bind {q(path)} "$root/support/{path.name}"')
        lines.append(f'mount -o remount,bind,ro "$root/support/{path.name}"')
    for key, asset in sorted(mounted.items()):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            raise GuardValidationError("SANDBOX_UNAVAILABLE", f"Asset name {key!r} cannot be mounted")
        if asset.is_file():
            lines.append(f': > "$root/inputs/{key}"')
        else:
            lines.append(f'mkdir -p "$root/inputs/{key}"')
        lines.append(f'mount --bind {q(asset)} "$root/inputs/{key}"')
        lines.append(f'mount -o remount,bind,ro "$root/inputs/{key}"')
    lines.append(': > "$root/plan.json"')
    lines.append(f'mount --bind {q(plan_path)} "$root/plan.json"')
    lines.append('mount -o remount,bind,ro "$root/plan.json"')
    lines.append('mount -o remount,bind,ro "$root"')
    # Replace PID 1. chroot(1) changes this process's root and cwd before it
    # execs the jailed shell, so /proc/1/root and /proc/1/cwd are inside the jail
    # before reproduce.sh starts. A bare chroot command would leave PID 1 on the host.
    inner = f"cd /code && exec bash reproduce.sh {mode}"
    lines.append(f'exec /usr/sbin/chroot "$root" /bin/bash -c {q(inner)}')
    return "\n".join(lines) + "\n"


class LocalSubprocessRunner:
    """Run `bash reproduce.sh` inside the mount view used by `Reproduction.run_container`.

    Bubblewrap builds a read-only system view including nested system mounts.
    On hosts without bubblewrap, unshare and chroot construct the jailed mount view.
    The jail sees `/code`, `/out`, `/shards`, `/support/primitives.py`,
    `/inputs/<asset>`, and `/plan.json`, plus a read-only system tree
    (`/usr`, `/bin`, `/lib`, `/etc`). A failed read-only remount aborts the script.
    The host run directory and repository are not mounted. There is no unsandboxed fallback.
    """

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

        for key in mounted:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
                raise GuardValidationError("SANDBOX_UNAVAILABLE", f"Invalid asset name {key!r}")
        bubblewrap = shutil.which("bwrap")
        if not bubblewrap and shutil.which("unshare") is None:
            raise GuardValidationError(
                "SANDBOX_UNAVAILABLE",
                "bwrap or unshare is required for isolated stage execution",
            )
        logs_dir = self.run_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        shards.mkdir(parents=True, exist_ok=True)
        run_name = f"stage-{mode}-{uuid.uuid4().hex[:12]}"
        log_path = logs_dir / f"{run_name}.log"

        with tempfile.TemporaryDirectory(prefix="laion-mount-") as tmp_str:
            tmp_dir = Path(tmp_str)
            code_copy = tmp_dir / "code"
            shutil.copytree(code, code_copy, symlinks=False)
            before_map = _local_file_map(code_copy)
            support = tmp_dir / "support"
            support.mkdir()
            prim_src = (ROOT / "primitives.py").read_text(encoding="utf-8")
            has_scipy = _target_has_scipy(self.python_executable)
            if has_scipy:
                (support / "primitives.py").write_text(prim_src, encoding="utf-8")
            else:
                (support / "_primitives_math_fallback.py").write_text(_PRIVATE_MATH_SOURCE, encoding="utf-8")
                (support / "primitives.py").write_text(
                    _patch_primitives_source(prim_src, _PRIVATE_MATH_IMPORT),
                    encoding="utf-8",
                )
            extra_ro_binds: list[Path] = []
            path_prefix: list[str] = []
            repo_root_resolved = ROOT.resolve()
            system_prefixes = (Path("/usr"), Path("/bin"), Path("/usr").resolve(), Path("/bin").resolve())
            for py_candidate in (
                Path(os.path.abspath(self.python_executable)),
                Path(os.path.abspath(self.python_executable)).resolve(),
            ):
                cand_bin = py_candidate.parent
                cand_root = cand_bin.parent if cand_bin.name == "bin" else cand_bin
                cand_resolved = cand_root.resolve()
                if not cand_resolved.is_dir():
                    continue
                if any(cand_resolved == sp or cand_resolved.is_relative_to(sp) for sp in system_prefixes):
                    continue
                if self.run_root.is_relative_to(cand_resolved) or repo_root_resolved.is_relative_to(cand_resolved):
                    continue
                if cand_resolved not in extra_ro_binds:
                    extra_ro_binds.append(cand_resolved)
                if cand_bin.name == "bin":
                    bin_str = str(cand_bin)
                    if bin_str not in path_prefix:
                        path_prefix.append(bin_str)

            if bubblewrap:
                command = [bubblewrap, "--unshare-all", "--die-with-parent", "--new-session"]
                for system in ("/usr", "/bin", "/lib", "/lib64", "/etc"):
                    path = Path(system)
                    if path.is_symlink():
                        command += ["--symlink", os.readlink(path), system]
                    elif path.is_dir():
                        command += ["--ro-bind", system, system]
                for env_dir in extra_ro_binds:
                    command += ["--ro-bind", str(env_dir), str(env_dir)]
                command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                            "--dir", "/inputs", "--dir", "/tmp/mpl",
                            "--ro-bind" if read_only else "--bind", str(code_copy), "/code",
                            "--bind", str(output), "/out", "--bind", str(shards), "/shards",
                            "--ro-bind", str(support), "/support",
                            "--ro-bind", str(plan_path), "/plan.json"]
                for key, asset in mounted.items():
                    command += ["--ro-bind", str(asset), f"/inputs/{key}"]
                command += ["--remount-ro", "/", "--chdir", "/code", "/bin/bash", "reproduce.sh", mode]
            else:
                root = tmp_dir / "root"
                root.mkdir()
                script = _mount_view_script(root=root, code_copy=code_copy, output=output,
                                            shards=shards, support=support, plan_path=plan_path,
                                            mounted=mounted, mode=mode, read_only=read_only)
                command = ["unshare", "--user", "--map-root-user", "--mount", "--propagation", "private",
                           "--pid", "--fork", "--kill-child", "bash", "-c", script]
            path_env = ":".join([*path_prefix, "/usr/bin", "/bin"]) if path_prefix else "/usr/bin:/bin"
            environment = {"PATH": path_env, "HOME": "/tmp", "TMPDIR": "/tmp",
                           "MPLCONFIGDIR": "/tmp/mpl", "PYTHONDONTWRITEBYTECODE": "1",
                           "PYTHONPATH": "/support", "LAION_GUARDS_PATH": "/out/guards.json",
                           "LAION_SHARDS_DIR": "/shards", "LAION_OUT_DIR": "/out",
                           "OUTPUT": "/out", "LAION_PLAN_PATH": "/plan.json"}
            environment.update({f"LAION_INPUT_{key.upper()}": f"/inputs/{key}" for key in mounted})
            for key in ("laion", "laion_main"):
                if key in mounted:
                    environment["LAION_DATA_ROOT"] = f"/inputs/{key}"
                    break
            try:
                with log_path.open("wb") as handle:
                    proc = subprocess.run(
                        command, env=environment,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        timeout=self.timeout_seconds,
                    )
            except subprocess.TimeoutExpired as exc:
                raise GuardValidationError(
                    "TEST_EXECUTION_FAILED",
                    f"Staged {mode} execution exceeded {self.timeout_seconds}s",
                ) from exc
            after_map = _local_file_map(code_copy)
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
    binding_doc = None
    if run_root is not None:
        if (Path(run_root) / REPO_CONTRACT_FILENAME).is_file():
            contract_doc = read_json(Path(run_root) / REPO_CONTRACT_FILENAME)
        bind_path = Path(run_root) / "execution" / "plan_binding.json"
        if bind_path.is_file() and not bind_path.is_symlink():
            try:
                binding_doc = read_json(bind_path)
            except (OSError, ValueError):
                binding_doc = None

    unsupported_claim_ids: set[str] = set()
    if isinstance(binding_doc, dict):
        for cf in binding_doc.get("claim_feasibility") or []:
            if isinstance(cf, dict) and cf.get("overall_state") == "UNSUPPORTED" and cf.get("claim_id"):
                unsupported_claim_ids.add(str(cf["claim_id"]))

    mounted = {k: Path(v).resolve() for k, v in (assets or {}).items()}
    issues: list[str] = []
    verified_claims: list[str] = []

    for row in nt_rows:
        cid = row["claim_id"]
        if cid in unsupported_claim_ids:
            issues.append(
                f"Claim {cid!r} is blocked by an engineering capability gap (UNSUPPORTED) in plan_binding.json; "
                "UNSUPPORTED gaps MUST NOT be reported as scientific not_testable."
            )
            continue
        spec = ev_map.get(cid)
        if not isinstance(spec, dict):
            issues.append(f"Claim {cid!r} lacks objective entry in not_testable_evidence.json")
            continue
        kind = spec.get("kind")
        asset_name = spec.get("asset")
        target = spec.get("target")
        if kind in {"unsupported_format", "unsupported_reader", "engineering_gap"}:
            issues.append(
                f"Claim {cid!r} cites {kind!r} as not_testable; missing readers/runtimes are "
                "engineering gaps (UNSUPPORTED), strictly forbidden to conflate with scientific not_testable."
            )
            continue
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
        elif kind == "missing_catalog_capability":
            cap_name = spec.get("capability") or target
            if not isinstance(cap_name, str) or not cap_name.strip():
                issues.append(f"Claim {cid!r}: missing_catalog_capability requires string 'capability'")
                continue
            from capability_catalog import discover
            from experiment_plan import (
                CAPABILITY_AVAILABLE,
                CAPABILITY_UNAVAILABLE,
                CAPABILITY_UNSUPPORTED,
                evaluate_five_state_feasibility,
            )

            eff_catalog = discover(mounted, run_root=run_root, plan=plan)
            probe_plan = {
                **{
                    k: plan[k]
                    for k in ("plan_version", "design", "resources", "preprocessing", "analyses", "data_access")
                    if k in plan
                },
                "claims": [{"id": cid, "requires": [cap_name.strip()], "expected_testability": "not_testable"}],
            }
            feas = evaluate_five_state_feasibility(probe_plan, eff_catalog)
            cap_state = (feas.get("capability_matrix") or {}).get(cap_name.strip(), {}).get("state")
            if cap_state == CAPABILITY_UNSUPPORTED:
                issues.append(
                    f"Claim {cid!r}: capability {cap_name!r} is UNSUPPORTED (engineering gap), "
                    "not scientifically UNAVAILABLE; cannot use not_testable."
                )
                continue
            if cap_state == CAPABILITY_AVAILABLE:
                issues.append(
                    f"Claim {cid!r} falsely claims capability {cap_name!r} is absent, "
                    "but host catalog verified it is AVAILABLE"
                )
                continue
            if cap_state != CAPABILITY_UNAVAILABLE:
                issues.append(
                    f"Claim {cid!r}: capability {cap_name!r} evaluated to {cap_state!r}, not UNAVAILABLE"
                )
                continue
            verified_claims.append(cid)
        else:
            issues.append(
                f"Claim {cid!r}: unsupported objective evidence kind {kind!r} "
                "(expected missing_asset_path, unmounted_asset, missing_contract_feature, or missing_catalog_capability)"
            )

    return {
        "has_not_testable": True,
        "objective_evidence_verified": len(issues) == 0 and len(verified_claims) == len(nt_rows),
        "requires_t04c_deepseek_review": True,
        "claims": [r["claim_id"] for r in nt_rows],
        "issues": issues,
    }


def _verified_delta7_claim_ids(
    run_root: Path | None,
    out_dir: Path,
    claim_ids: Sequence[str],
    code_dir: Path,
) -> set[str]:
    """Claims whose host-verified Δ7 record still matches this tree and the on-disk asset evidence.

    No record means nothing is confirmed, which is the T04-B behavior. A record counts only when
    its decision, evidence hash, asset fields, and candidate-tree hash all still match.
    """
    if run_root is None or not claim_ids:
        return set()
    path = Path(run_root) / "execution" / "delta7_confirmations.json"
    if not path.is_file():
        return set()
    try:
        document = read_json(path)
    except (OSError, ValueError):
        return set()
    stored = document.get("claims") if isinstance(document, dict) else None
    if not isinstance(stored, dict):
        return set()
    evidence: dict = {}
    evidence_path = Path(out_dir) / "not_testable_evidence.json"
    if evidence_path.is_file():
        try:
            raw = read_json(evidence_path)
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict) and isinstance(raw.get("claims"), dict):
            evidence = raw["claims"]
    tree_hash = canonical_sha256(_local_file_map(Path(code_dir)))
    covered: set[str] = set()
    for claim_id in claim_ids:
        item = stored.get(claim_id)
        spec = evidence.get(claim_id)
        if not isinstance(item, dict) or not isinstance(spec, dict):
            continue
        if item.get("decision") != "objective_data_boundary":
            continue
        if item.get("candidate_tree_sha256") != tree_hash:
            continue
        if item.get("evidence_sha256") != canonical_sha256(spec):
            continue
        if any(item.get(field) != spec.get(field) for field in ("kind", "asset", "target")):
            continue
        covered.add(claim_id)
    return covered


def _active_task_ids(run_root: Path) -> set[str]:
    """Tasks still in the live DAG. Beads wins over the initial plan snapshot."""
    issues = _load_active_beads_issues(run_root)
    if issues:
        return {str(issue.get("id")) for issue in issues if issue.get("id")}
    plan_path = run_root / "initial_code_plan.json"
    if not plan_path.is_file() or plan_path.is_symlink():
        return set()
    try:
        tasks = read_json(plan_path).get("tasks") or []
    except (OSError, ValueError):
        return set()
    return {
        str(task.get("id"))
        for task in tasks
        if isinstance(task, dict) and task.get("id")
    }


def _frozen_lease_by_task(run_root: Path) -> dict[str, tuple[str, str]]:
    """task_id -> (lease_id, test_report_sha256). Conflicts or a missing hash are dropped."""
    path = run_root / "execution" / "freeze_manifest.json"
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        files = (read_json(path) or {}).get("files") or {}
    except (OSError, ValueError):
        return {}
    if not isinstance(files, dict):
        return {}
    leases: dict[str, tuple[str, str]] = {}
    conflicts: set[str] = set()
    for meta in files.values():
        if not isinstance(meta, dict):
            continue
        task_id = str(meta.get("task_id") or "")
        lease_id = str(meta.get("lease_id") or "")
        bound = meta.get("bound_hashes") if isinstance(meta.get("bound_hashes"), dict) else {}
        report_sha = str(bound.get("test_report_sha256") or "")
        if not task_id or not lease_id or not report_sha:
            if task_id:
                conflicts.add(task_id)
            continue
        binding = (lease_id, report_sha)
        previous = leases.get(task_id)
        if previous is not None and previous != binding:
            conflicts.add(task_id)
            continue
        leases[task_id] = binding
    for task_id in conflicts:
        leases.pop(task_id, None)
    return leases


def _saved_declarative_verifications(run_root: Path | None, current_task_id: str | None) -> list[dict]:
    """Declarative reports from the frozen lease of tasks that are still in the DAG.

    A newer ``*.test_report.json`` left by a renamed or split task is ignored
    unless ``freeze_manifest.json`` still names that lease and its
    ``bound_hashes.test_report_sha256`` matches the file.
    """
    if run_root is None:
        return []
    resolved = Path(run_root).resolve()
    leases = resolved / "execution" / "leases"
    if not leases.is_dir():
        return []
    active = _active_task_ids(resolved)
    reports: list[dict] = []
    for task_id, (lease_id, report_sha) in _frozen_lease_by_task(resolved).items():
        if task_id not in active or task_id == current_task_id:
            continue
        path = leases / f"{lease_id}.test_report.json"
        if not path.is_file() or path.is_symlink():
            continue
        try:
            if sha256_file(path) != report_sha:
                continue
            doc = read_json(path)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict) or str(doc.get("task_id") or "") != task_id:
            continue
        verification = doc.get("declarative_checks_verification")
        execution_out = str((doc.get("execution") or {}).get("out_dir") or "").strip()
        recorded_out = str(verification.get("out_dir") or "").strip() if isinstance(verification, dict) else ""
        if not isinstance(verification, dict) or not verification.get("mode") or not execution_out or not recorded_out:
            continue
        try:
            if Path(recorded_out).resolve() != (resolved / execution_out).resolve():
                continue
        except OSError:
            continue
        reports.append(verification)
    return reports


def evaluate_ready_for_full(
    *,
    code_dir: Path,
    out_dir: Path,
    plan: dict,
    static_report: dict | None = None,
    assets: Mapping[str, Path] | None = None,
    run_root: Path | None = None,
    verified_delta7_claims: Sequence[str] | None = None,
    check_scope_files: Sequence[str] | None = None,
    task_id: str | None = None,
    lease_id: str | None = None,
) -> dict:
    """Evaluate the pre-full-experiment execution gate (`ReadyForFull`).

    Ensures `run_check(full=False)` passing is NEVER treated as proof of full completeness:
    1. Static host guards + 100% of `plan.checks` static call sites verified (Δ6) across the
       active DAG's unique check owners (or solely on `code_dir` for legacy/single-stage trees).
    2. `verify_guards(guards.json, ...)` AND 100% of `plan.checks` verified via hash-bound
       stage evidence from each check's unique owning task.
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
    assignments: dict | None = None
    dag_check_evidence: dict | None = None
    assignment_error = False
    try:
        assignments = resolve_dag_check_assignments(run_root, plan, final_task_id=task_id)
    except GuardValidationError as exc:
        blocking.append(f"[{exc.error_code}] {exc}")
        assignment_error = True

    guards_path = out_dir / "guards.json"
    guards_obj: dict = {}
    if not assignment_error and assignments is not None and assignments.get("has_upstream_checks"):
        final_tid = assignments["final_task_id"]
        final_checks = list(assignments["checks_by_task"].get(final_tid) or [])
        try:
            assert run_root is not None
            dag_check_evidence = collect_check_mode_dag_evidence(
                Path(run_root),
                code_dir,
                out_dir,
                plan,
                assignments=assignments,
                final_lease_id=lease_id,
                final_scope_files=check_scope_files,
            )
            final_meta = (dag_check_evidence.get("tasks") or {}).get(final_tid) or {}
            guards_obj = dict(final_meta.get("guards") or {})
        except GuardValidationError as exc:
            blocking.append(f"[{exc.error_code}] {exc}")
        except Exception as exc:  # noqa: BLE001
            blocking.append(f"DAG check evidence verification failed: {exc}")
        if not guards_obj and guards_path.is_file():
            try:
                scoped_plan = {**plan, "checks": final_checks}
                guards_obj = ra.verify_guards(guards_path, scoped_plan, full=False, code_dir=code_dir)
            except Exception as exc:  # noqa: BLE001
                blocking.append(f"Guard verification failed: {exc}")
    elif not assignment_error:
        try:
            eff_static = static_report or run_host_static_guards(
                code_dir,
                required_checks=all_plan_checks,
                check_scope_files=check_scope_files,
            )
            missing_sites = sorted(set(all_plan_checks) - set(eff_static.get("verified_check_call_sites") or {}))
            if missing_sites:
                blocking.append(f"Missing Δ6 static check call sites for plan.checks: {missing_sites}")
        except GuardValidationError as exc:
            blocking.append(f"[{exc.error_code}] {exc}")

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
    scope_set = {Path(p).as_posix() for p in check_scope_files} if check_scope_files is not None else None
    called_func_names: set[str] = set()
    for py_file in sorted(code_dir.rglob("*.py")):
        if scope_set is not None and py_file.relative_to(code_dir).as_posix() not in scope_set:
            continue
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
            covered = _verified_delta7_claim_ids(
                run_root, out_dir, nt_audit["claims"], code_dir,
            )
            if nt_audit["objective_evidence_verified"] and verified_delta7_claims:
                covered |= set(verified_delta7_claims) & set(nt_audit["claims"])
            pending = [claim_id for claim_id in nt_audit["claims"] if claim_id not in covered]
            if pending:
                blocking.append(
                    f"Claims {pending} use not_testable; objective evidence checked, "
                    "awaiting T04-C DeepSeek independent review confirmation (Δ7)"
                )

    decl_report: dict | None = None
    if plan.get("declarative_checks"):
        from declarative_checks import DeclarativeCheckError, close_check_coverage, evaluate_declarative_checks

        eff_tid = task_id or (assignments["final_task_id"] if assignments is not None else "final_pipeline")
        is_final_eval = (
            get_intermediate_stage_info(Path(run_root), eff_tid) is None
            if (run_root is not None and eff_tid)
            else True
        )
        up_dirs = _resolve_upstream_out_dirs_for_declarative(run_root, eff_tid)
        try:
            decl_report = evaluate_declarative_checks(
                plan,
                task_id=eff_tid,
                out_dir=out_dir,
                mode="check",
                upstream_out_dirs=up_dirs,
                is_final=is_final_eval,
                produced_artifact_ids=_produces_for_task(run_root, eff_tid),
                claimed_artifact_ids=_claimed_artifact_ids(run_root),
            )
            for item in decl_report.get("results") or []:
                if not item.get("passed"):
                    blocking.append(f"[DECLARATIVE_CHECK_FAILED] {item['id']} ({item['rule']}): {item['message']}")
            if is_final_eval:
                coverage_reports = _saved_declarative_verifications(run_root, eff_tid)
                coverage_reports.append(decl_report)
                close_check_coverage(plan, mode="check", reports=coverage_reports)
        except DeclarativeCheckError as exc:
            blocking.append(f"[{exc.error_code}] {exc}")

    aggregated_checks = (
        sorted(dag_check_evidence["checks"].keys())
        if dag_check_evidence is not None
        else sorted({
            ev.get("check")
            for ev in (guards_obj.get("events") or {}).get("analysis_check", [])
            if isinstance(ev, dict) and isinstance(ev.get("check"), str)
        })
    )
    sanitized_dag_evidence = None
    if dag_check_evidence is not None:
        sanitized_dag_evidence = {
            k: v for k, v in dag_check_evidence.items() if k != "tasks"
        }
        sanitized_dag_evidence["tasks"] = {
            tid: {tk: tv for tk, tv in tmeta.items() if tk != "guards"}
            for tid, tmeta in (dag_check_evidence.get("tasks") or {}).items()
        }

    return {
        "ready": len(blocking) == 0,
        "blocking_reasons": blocking,
        "not_testable_audit": nt_audit,
        "analysis_checks_recorded": aggregated_checks,
        **({"dag_check_evidence": sanitized_dag_evidence} if sanitized_dag_evidence is not None else {}),
        **({"declarative_checks": decl_report} if decl_report is not None else {}),
    }


def _resolve_upstream_out_dirs_for_declarative(run_root: Path | None, task_id: str | None) -> dict[str, Path]:
    if run_root is None or not task_id:
        return {}
    resolved_root = Path(run_root).resolve()
    issues = _load_active_beads_issues(resolved_root)
    target = next((it for it in issues if it.get("id") == task_id), None)
    deps = list((target or {}).get("depends_on") or [])
    if not deps:
        return {}
    try:
        from host_execution import resolve_frozen_stage_manifest

        manifest = resolve_frozen_stage_manifest(resolved_root, deps)
        return {
            str(dep_id): Path(str(entry["out_dir"])).resolve()
            for dep_id, entry in manifest.items()
            if isinstance(entry, Mapping) and entry.get("out_dir")
        }
    except Exception:  # noqa: BLE001
        return {}


class FitStageFailure(ValueError):
    """The host observed a failure in the isolated upstream fit invocation."""


class StageExecutionFailure(FitStageFailure):
    """The host observed a failure in an isolated upstream artifact stage."""

    def __init__(self, message: str, *, task_id: str = "fit") -> None:
        super().__init__(message)
        self.task_id = task_id


STAGE_DIR_RE = re.compile(r"^(?:fit|stages/[A-Za-z0-9_.-]{1,64})$")


def get_stage_task_spec(root: Path, task_id: str) -> dict | None:
    """Read authoritative task spec from Beads DB if present, else fall back to initial_code_plan.json."""
    resolved = Path(root).resolve()
    db_path = resolved / BEADS_DIRNAME / "beads.db"
    if db_path.is_file():
        try:
            from beads_host import _SqliteBeadsBackend

            issue = _SqliteBeadsBackend(db_path).get_issue_ro(task_id)
            meta = issue.get("metadata") or {}
            return {
                "id": issue["id"],
                "title": issue.get("title", ""),
                "status": issue.get("status", "open"),
                "kind": meta.get("kind"),
                "stage_dir": meta.get("stage_dir"),
                "claims": list(meta.get("claims") or []),
                "primary_claims": list(meta.get("primary_claims") or []),
                "checks": list(meta.get("checks") or []),
                "owned_files": list(meta.get("owned_files") or []),
                "depends_on": list(issue.get("depends_on") or []),
            }
        except (KeyError, OSError, ValueError):
            pass
    path = resolved / "initial_code_plan.json"
    if not path.is_file():
        return None
    for t in read_json(path).get("tasks", []):
        if isinstance(t, dict) and t.get("id") == task_id:
            return dict(t)
    return None


def get_intermediate_stage_info(root: Path, task_id: str) -> dict | None:
    """Return stage metadata for any host-locked intermediate artifact stage (legacy `fit` or `artifact_stage`)."""
    spec = get_stage_task_spec(root, task_id)
    if not isinstance(spec, dict):
        return None
    kind = spec.get("kind")
    claims = spec.get("claims") or []
    checks = spec.get("checks") or []
    owned = [p for p in (spec.get("owned_files") or []) if isinstance(p, str)]
    if claims or not owned:
        return None
    if (
        not checks
        and task_id == "fit"
        and kind == "fit_artifacts"
        and {"fit/reproduce.sh", "fit/model.py"} <= set(owned)
        <= {"fit/reproduce.sh", "fit/model.py", "fit/helpers.py"}
    ):
        return {
            "task_id": "fit",
            "stage_dir": "fit",
            "entry": "fit/reproduce.sh",
            "mount_name": "fit",
            "legacy_fit": True,
            "checks": [],
        }
    if kind == "artifact_stage":
        raw_dir = spec.get("stage_dir")
        stage_dir = str(raw_dir).strip().rstrip("/") if isinstance(raw_dir, str) and raw_dir.strip() else f"stages/{task_id}"
        if not STAGE_DIR_RE.fullmatch(stage_dir):
            return None
        prefix = stage_dir + "/"
        entry = prefix + "reproduce.sh"
        if entry not in owned or any(not p.startswith(prefix) or ".." in p.split("/") for p in owned):
            return None
        return {
            "task_id": task_id,
            "stage_dir": stage_dir,
            "entry": entry,
            "mount_name": task_id,
            "legacy_fit": stage_dir == "fit" and task_id == "fit",
            "checks": [str(c) for c in checks if isinstance(c, str)],
        }
    return None


def _produces_from_issue(issue: Mapping[str, Any]) -> list[str]:
    raw = (issue.get("metadata") or {}).get("produces") or []
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if isinstance(item, str) and item]


def _produces_for_task(run_root: Path | None, task_id: str | None) -> list[str] | None:
    """Logical artifact ids this Beads task declares, when that list is non-empty."""
    if run_root is None or not task_id:
        return None
    for issue in _load_active_beads_issues(Path(run_root)):
        if issue.get("id") != task_id:
            continue
        found = _produces_from_issue(issue)
        return found or None
    return None


def _claimed_artifact_ids(run_root: Path | None) -> list[str] | None:
    """Artifact ids claimed by any task in the active Beads DAG."""
    if run_root is None:
        return None
    claimed: list[str] = []
    for issue in _load_active_beads_issues(Path(run_root)):
        claimed.extend(_produces_from_issue(issue))
    if not claimed:
        return None
    return list(dict.fromkeys(claimed))


def _load_active_beads_issues(run_root: Path) -> list[dict]:
    db_path = Path(run_root).resolve() / BEADS_DIRNAME / BEADS_DB_FILENAME
    if not db_path.is_file():
        return []
    try:
        from beads_host import _SqliteBeadsBackend

        return _SqliteBeadsBackend(db_path).list_issues_ro()
    except (OSError, ValueError):
        return []


def resolve_dag_check_assignments(
    run_root: Path | None,
    plan: Mapping[str, Any],
    *,
    final_task_id: str | None = None,
) -> dict | None:
    """Resolve active multi-stage DAG check ownership across `final_pipeline`'s dependency closure."""
    if run_root is None:
        return None
    resolved_root = Path(run_root).resolve()
    issues = _load_active_beads_issues(resolved_root)
    if not issues:
        return None

    inter_by_id: dict[str, dict] = {}
    final_candidates: list[dict] = []
    for issue in issues:
        meta = issue.get("metadata") or {}
        kind = str(meta.get("kind") or "")
        if kind in {"artifact_stage", "fit_artifacts"}:
            inter_by_id[issue["id"]] = issue
        else:
            final_candidates.append(issue)

    if not inter_by_id:
        return None
    if final_task_id and final_task_id in inter_by_id:
        return None
    if len(final_candidates) != 1:
        return None
    final_issue = final_candidates[0]
    if final_task_id and final_issue["id"] != final_task_id:
        return None
    final_id = final_issue["id"]

    by_id = {issue["id"]: issue for issue in issues}
    closure_set: set[str] = {final_id}
    queue = collections.deque([final_id])
    while queue:
        cur = queue.popleft()
        cur_issue = by_id.get(cur)
        if not cur_issue:
            continue
        for dep in cur_issue.get("depends_on") or []:
            if dep in by_id and dep not in closure_set:
                closure_set.add(dep)
                queue.append(dep)

    # Topologically sort ancestor stages inside `final_id`'s dependency closure.
    in_deg = {tid: 0 for tid in closure_set if tid != final_id}
    children: dict[str, list[str]] = {tid: [] for tid in in_deg}
    for tid in in_deg:
        for dep in by_id[tid].get("depends_on") or []:
            if dep in in_deg:
                children[dep].append(tid)
                in_deg[tid] += 1
    topo_q = collections.deque(tid for tid, deg in in_deg.items() if deg == 0)
    ancestors: list[str] = []
    while topo_q:
        cur = topo_q.popleft()
        ancestors.append(cur)
        for nxt in children[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                topo_q.append(nxt)
    if len(ancestors) != len(in_deg):
        raise GuardValidationError("INVALID_DAG_TOPOLOGY", "Cycle detected in active Beads dependency closure")

    locked_checks = [str(c) for c in (plan.get("checks") or [])]
    locked_check_set = set(locked_checks)
    checks_by_task: dict[str, list[str]] = {}
    owner_by_check: dict[str, str] = {}
    for tid in [*ancestors, final_id]:
        t_checks = [str(c) for c in ((by_id[tid].get("metadata") or {}).get("checks") or [])]
        extra = sorted(set(t_checks) - locked_check_set)
        if extra:
            raise GuardValidationError(
                "INVALID_CHECK_OWNERSHIP",
                f"Task {tid!r} declares out-of-plan checks: {extra}",
            )
        checks_by_task[tid] = t_checks
        for chk in t_checks:
            if chk in owner_by_check:
                raise GuardValidationError(
                    "INVALID_CHECK_OWNERSHIP",
                    f"Locked check {chk!r} has multiple owners in active DAG: "
                    f"{[owner_by_check[chk], tid]}",
                )
            owner_by_check[chk] = tid

    missing = sorted(locked_check_set - set(owner_by_check))
    if missing:
        raise GuardValidationError(
            "INVALID_CHECK_OWNERSHIP",
            f"Locked checks lack an active owner inside dependency closure of {final_id!r}: {missing}",
        )

    return {
        "final_task_id": final_id,
        "ancestors": ancestors,
        "tasks_by_id": {tid: by_id[tid] for tid in [*ancestors, final_id]},
        "checks_by_task": checks_by_task,
        "owner_by_check": owner_by_check,
        "has_upstream_checks": any(bool(checks_by_task[tid]) for tid in ancestors),
    }


def _verify_stage_checks_static_and_runtime(
    *,
    code_dir: Path,
    guards_path: Path,
    guards_code_dir: Path | None,
    plan: Mapping[str, Any],
    task_id: str,
    stage_checks: Sequence[str],
    scope_files: Sequence[str] | None,
    intermediate_stage: bool,
    full: bool,
    owner_by_check: Mapping[str, str] | None = None,
) -> dict:
    """Verify Δ6 static call sites and runtime `guards.json` events for one stage's own checks."""
    ra = _load_reproduce_agent_module()
    expected_checks = list(stage_checks)
    static_report = run_host_static_guards(
        code_dir,
        required_checks=expected_checks,
        check_scope_files=scope_files,
    )
    missing_sites = sorted(set(expected_checks) - set(static_report.get("verified_check_call_sites") or {}))
    if missing_sites:
        raise GuardValidationError(
            "MISSING_STATIC_CHECK_CALLS",
            f"Task {task_id!r} lacks Δ6 static record_analysis_check sites for assigned checks: {missing_sites}",
        )

    scoped_plan = copy.deepcopy(dict(plan))
    scoped_plan["checks"] = expected_checks
    try:
        guards_obj = ra.verify_guards(
            guards_path,
            scoped_plan,
            full=full,
            code_dir=guards_code_dir,
            intermediate_stage=intermediate_stage,
        )
    except Exception as exc:  # noqa: BLE001
        raise GuardValidationError("PRIM_GUARD_FAILED", f"Task {task_id!r} guard verification failed: {exc}") from exc

    runtime_checks = [
        ev.get("check")
        for ev in (guards_obj.get("events") or {}).get("analysis_check", [])
        if isinstance(ev, dict) and isinstance(ev.get("check"), str)
    ]
    unverified_runtime = sorted(set(runtime_checks) - set(static_report["verified_check_call_sites"]))
    if unverified_runtime:
        raise GuardValidationError(
            "UNVERIFIED_RUNTIME_CHECK_EVENT",
            f"Task {task_id!r} guards.json has runtime analysis_check without verified Δ6 call sites: {unverified_runtime}",
        )
    if owner_by_check is not None:
        foreign = sorted(
            chk for chk in set(runtime_checks)
            if chk in owner_by_check and owner_by_check[chk] != task_id
        )
        if foreign:
            raise GuardValidationError(
                "UNAUTHORIZED_CHECK_OWNER",
                f"Task {task_id!r} emitted analysis_check events owned by other tasks: {foreign}",
            )
    if intermediate_stage:
        extra_runtime = sorted(set(runtime_checks) - set(expected_checks))
        if extra_runtime:
            raise GuardValidationError(
                "UNAUTHORIZED_CHECK_OWNER",
                f"Intermediate stage {task_id!r} recorded unassigned checks: {extra_runtime}",
            )

    return {
        "static_call_sites": {
            chk: list(static_report["verified_check_call_sites"][chk])
            for chk in expected_checks
            if chk in static_report["verified_check_call_sites"]
        },
        "runtime_checks": sorted(set(runtime_checks)),
        "guards_sha256": sha256_file(guards_path),
        "guards": guards_obj,
    }


def _verify_frozen_stage_bindings(
    run_root: Path,
    code_dir: Path,
    dep_id: str,
    dep_owned_files: Sequence[str],
    *,
    stage_info: Mapping[str, Any] | None = None,
) -> dict:
    """Verify an upstream frozen stage's freeze manifest, lease, submission, and check output hashes."""
    resolved_root = run_root.resolve()
    manifest_path = resolved_root / "execution" / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise GuardValidationError(
            "FREEZE_MANIFEST_MISSING",
            f"Cannot resolve frozen evidence for upstream check owner {dep_id!r}: missing freeze_manifest.json",
        )
    freeze_files = (read_json(manifest_path) or {}).get("files") or {}
    if not dep_owned_files:
        raise GuardValidationError("UPSTREAM_CODE_DRIFT", f"Upstream stage {dep_id!r} has empty owned_files")

    info = dict(stage_info) if stage_info is not None else get_intermediate_stage_info(resolved_root, dep_id)
    if info is None:
        raise GuardValidationError("INVALID_CHECK_OWNERSHIP", f"Upstream check owner {dep_id!r} lacks stage metadata")
    stage_dir_rel = Path(str(info["stage_dir"])).as_posix()
    entry_rel = Path(str(info["entry"])).as_posix()
    if entry_rel not in freeze_files or not (code_dir / entry_rel).is_file():
        raise GuardValidationError(
            "UPSTREAM_NOT_FROZEN",
            f"Upstream check owner {dep_id!r} entrypoint {entry_rel!r} is missing from freeze_manifest.json or code tree",
        )

    lease_ids: set[str] = set()
    code_hashes: dict[str, str] = {}
    for rel in dep_owned_files:
        norm = Path(rel).as_posix()
        entry = freeze_files.get(norm)
        target = (code_dir / norm).resolve()
        live_exists = target.is_file()
        frozen_exists = isinstance(entry, dict)
        if not frozen_exists and not live_exists:
            # Optional file declared in owned_files that was never created/frozen.
            continue
        if not frozen_exists and live_exists:
            raise GuardValidationError(
                "UPSTREAM_NOT_FROZEN",
                f"Upstream check owner {dep_id!r} live file {norm!r} is not frozen in freeze_manifest.json",
            )
        if frozen_exists and not live_exists:
            raise GuardValidationError(
                "UPSTREAM_CODE_DRIFT",
                f"Active tree is missing frozen file {norm!r} owned by {dep_id!r}",
            )
        if entry.get("task_id") != dep_id or not entry.get("sha256") or not entry.get("lease_id"):
            raise GuardValidationError(
                "UPSTREAM_NOT_FROZEN",
                f"Upstream check owner {dep_id!r} file {norm!r} has incomplete or mismatched freeze metadata",
            )
        live_sha = sha256_file(target)
        if live_sha != entry["sha256"]:
            raise GuardValidationError(
                "UPSTREAM_CODE_DRIFT",
                f"Frozen file {norm!r} hash mismatch for {dep_id!r}",
            )
        code_hashes[norm] = live_sha
        lease_ids.add(str(entry["lease_id"]))

    live_stage_dir = (code_dir / stage_dir_rel).resolve()
    live_stage_map = _local_file_map(live_stage_dir) if live_stage_dir.is_dir() else {}
    for rel_in_stage, live_sha in live_stage_map.items():
        norm = f"{stage_dir_rel}/{rel_in_stage}"
        entry = freeze_files.get(norm)
        if not isinstance(entry, dict) or entry.get("task_id") != dep_id or not entry.get("lease_id"):
            raise GuardValidationError(
                "UPSTREAM_NOT_FROZEN",
                f"Live stage file {norm!r} is missing valid freeze entry for {dep_id!r}",
            )
        if live_sha != entry.get("sha256"):
            raise GuardValidationError(
                "UPSTREAM_CODE_DRIFT",
                f"Live stage file {norm!r} hash drifted from freeze_manifest.json for {dep_id!r}",
            )
        code_hashes[norm] = live_sha
        lease_ids.add(str(entry["lease_id"]))

    if len(lease_ids) != 1:
        raise GuardValidationError(
            "UPSTREAM_LEASE_MISMATCH",
            f"Upstream stage {dep_id!r} files span conflicting leases: {sorted(lease_ids)}",
        )
    dep_lease_id = next(iter(lease_ids))
    leases_dir = resolved_root / "execution" / "leases"
    lease_doc = read_json(leases_dir / f"{dep_lease_id}.json")
    sub_doc = read_json(leases_dir / f"{dep_lease_id}.submission.json")
    report_doc = read_json(leases_dir / f"{dep_lease_id}.test_report.json")
    if lease_doc.get("stale") or lease_doc.get("task_id") != dep_id:
        raise GuardValidationError(
            "UPSTREAM_LEASE_STALE",
            f"Upstream check owner {dep_id!r} lease {dep_lease_id!r} is stale or mismatched",
        )
    if not sub_doc.get("frozen") or sub_doc.get("task_id") != dep_id:
        raise GuardValidationError(
            "UPSTREAM_NOT_FROZEN",
            f"Upstream check owner {dep_id!r} submission {dep_lease_id!r} is not frozen",
        )
    touched_hashes = sub_doc.get("touched_file_hashes") or {}
    for norm, live_sha in code_hashes.items():
        if touched_hashes.get(norm) != live_sha:
            raise GuardValidationError(
                "UPSTREAM_CODE_DRIFT",
                f"Submission touched_file_hashes mismatch for {dep_id!r}:{norm}",
            )

    execution = report_doc.get("execution") or {}
    out_rel = str(execution.get("out_dir") or "")
    if not out_rel:
        raise GuardValidationError("UPSTREAM_CHECK_EVIDENCE_MISSING", f"{dep_id!r} test_report lacks execution.out_dir")
    dep_out_dir = (resolved_root / out_rel).resolve()
    if not dep_out_dir.is_relative_to(resolved_root) or not dep_out_dir.is_dir():
        raise GuardValidationError("UPSTREAM_CHECK_EVIDENCE_MISSING", f"{dep_id!r} output directory missing")
    live_out = _local_file_map(dep_out_dir)
    if live_out != execution.get("out_artifacts") or canonical_sha256(live_out) != execution.get("out_tree_hash"):
        raise GuardValidationError(
            "UPSTREAM_CHECK_EVIDENCE_DRIFT",
            f"Upstream {dep_id!r} check output artifacts drifted from test_report.json",
        )
    guards_path = dep_out_dir / "guards.json"
    expected_guards_sha = (report_doc.get("guards_verification") or {}).get("guards_sha256")
    if not guards_path.is_file() or sha256_file(guards_path) != expected_guards_sha:
        raise GuardValidationError(
            "UPSTREAM_CHECK_EVIDENCE_DRIFT",
            f"Upstream {dep_id!r} guards.json hash drifted from test_report.json",
        )

    return {
        "lease_id": dep_lease_id,
        "out_dir": dep_out_dir,
        "out_rel": out_rel,
        "out_tree_hash": execution.get("out_tree_hash"),
        "code_hashes": code_hashes,
        "code_sha256": canonical_sha256(live_stage_map),
        "guards_sha256": expected_guards_sha,
    }


def collect_check_mode_dag_evidence(
    run_root: Path,
    code_dir: Path,
    final_out_dir: Path,
    plan: Mapping[str, Any],
    *,
    assignments: Mapping[str, Any],
    final_lease_id: str | None = None,
    final_scope_files: Sequence[str] | None = None,
) -> dict:
    """Aggregate and verify host-bound check-mode evidence across active DAG check owners."""
    resolved_root = Path(run_root).resolve()
    final_id = str(assignments["final_task_id"])
    tasks_by_id = assignments["tasks_by_id"]
    checks_by_task = assignments["checks_by_task"]
    owner_by_check = assignments["owner_by_check"]

    tasks_evidence: dict[str, dict] = {}
    checks_evidence: dict[str, dict] = {}

    for dep_id in assignments["ancestors"]:
        dep_issue = tasks_by_id[dep_id]
        dep_meta = dep_issue.get("metadata") or {}
        dep_checks = list(checks_by_task.get(dep_id) or [])
        dep_owned = [str(p) for p in (dep_meta.get("owned_files") or []) if isinstance(p, str)]
        if not dep_checks:
            continue
        if dep_issue.get("status") != "frozen":
            raise GuardValidationError(
                "UPSTREAM_CHECK_OWNER_NOT_FROZEN",
                f"Upstream check owner {dep_id!r} (status={dep_issue.get('status')!r}) must be frozen "
                f"to count checks {dep_checks} toward DAG readiness",
            )
        stage_info = get_intermediate_stage_info(resolved_root, dep_id)
        if stage_info is None:
            raise GuardValidationError(
                "INVALID_CHECK_OWNERSHIP",
                f"Upstream check owner {dep_id!r} lacks valid artifact_stage metadata",
            )
        bindings = _verify_frozen_stage_bindings(
            resolved_root,
            code_dir,
            dep_id,
            dep_owned,
            stage_info=stage_info,
        )
        stage_res = _verify_stage_checks_static_and_runtime(
            code_dir=code_dir,
            guards_path=bindings["out_dir"] / "guards.json",
            guards_code_dir=code_dir / stage_info["stage_dir"],
            plan=plan,
            task_id=dep_id,
            stage_checks=dep_checks,
            scope_files=dep_owned,
            intermediate_stage=not stage_info["legacy_fit"],
            full=False,
            owner_by_check=owner_by_check,
        )
        tasks_evidence[dep_id] = {
            "task_id": dep_id,
            "lease_id": bindings["lease_id"],
            "code_sha256": bindings["code_sha256"],
            "out_dir": bindings["out_rel"],
            "out_tree_hash": bindings["out_tree_hash"],
            "guards_sha256": stage_res["guards_sha256"],
            "checks": dep_checks,
            "static_call_sites": stage_res["static_call_sites"],
        }
        for chk in dep_checks:
            checks_evidence[chk] = {
                "owner_task_id": dep_id,
                "lease_id": bindings["lease_id"],
                "code_sha256": bindings["code_sha256"],
                "out_dir": bindings["out_rel"],
                "out_tree_hash": bindings["out_tree_hash"],
                "guards_sha256": stage_res["guards_sha256"],
                "static_call_sites": stage_res["static_call_sites"].get(chk, []),
                "runtime_verified": True,
            }

    final_checks = list(checks_by_task.get(final_id) or [])
    eff_final_scope = (
        list(final_scope_files)
        if final_scope_files is not None
        else _resolve_check_scope_files(resolved_root, code_dir, final_id, None)
    )
    final_scoped_hashes = {
        Path(p).as_posix(): sha256_file(code_dir / p)
        for p in (eff_final_scope or [])
        if (code_dir / p).is_file()
    }
    final_code_sha = canonical_sha256(final_scoped_hashes or _local_file_map(code_dir))
    final_out_rel = (
        final_out_dir.resolve().relative_to(resolved_root).as_posix()
        if final_out_dir.resolve().is_relative_to(resolved_root)
        else str(final_out_dir)
    )
    final_out_hash = canonical_sha256(_local_file_map(final_out_dir))
    final_res = _verify_stage_checks_static_and_runtime(
        code_dir=code_dir,
        guards_path=final_out_dir / "guards.json",
        guards_code_dir=code_dir,
        plan=plan,
        task_id=final_id,
        stage_checks=final_checks,
        scope_files=eff_final_scope,
        intermediate_stage=False,
        full=False,
        owner_by_check=owner_by_check,
    )
    tasks_evidence[final_id] = {
        "task_id": final_id,
        "lease_id": final_lease_id,
        "code_sha256": final_code_sha,
        "out_dir": final_out_rel,
        "out_tree_hash": final_out_hash,
        "guards_sha256": final_res["guards_sha256"],
        "checks": final_checks,
        "static_call_sites": final_res["static_call_sites"],
        "guards": final_res["guards"],
    }
    for chk in final_checks:
        checks_evidence[chk] = {
            "owner_task_id": final_id,
            "lease_id": final_lease_id,
            "code_sha256": final_code_sha,
            "out_dir": final_out_rel,
            "out_tree_hash": final_out_hash,
            "guards_sha256": final_res["guards_sha256"],
            "static_call_sites": final_res["static_call_sites"].get(chk, []),
            "runtime_verified": True,
        }

    locked_checks = [str(c) for c in (plan.get("checks") or [])]
    missing = sorted(set(locked_checks) - set(checks_evidence))
    if missing:
        raise GuardValidationError(
            "PLAN_CHECK_COVERAGE_INCOMPLETE",
            f"DAG check evidence does not cover all plan.checks: {missing}",
        )

    return {
        "version": 1,
        "mode": "check",
        "final_task_id": final_id,
        "plan_checks": locked_checks,
        "checks": checks_evidence,
        "tasks": tasks_evidence,
    }


def verify_pipeline_guards(
    run_root: Path | None,
    out_dir: Path,
    plan: Mapping[str, Any],
    *,
    full: bool,
    code_dir: Path,
    mode: str,
    dag_evidence: Mapping[str, Any] | None = None,
) -> dict:
    """Verify terminal `guards.json` plus mode-isolated DAG check evidence (without mutating disk `guards.json`)."""
    if mode not in {"check", "full", "clean_verify"}:
        raise ValueError(f"Unsupported pipeline guard mode: {mode!r}")
    ra = _load_reproduce_agent_module()
    assignments = resolve_dag_check_assignments(run_root, dict(plan))
    if assignments is None or (not assignments.get("has_upstream_checks") and dag_evidence is None):
        guards = ra.verify_guards(out_dir / "guards.json", dict(plan), full=full, code_dir=code_dir)
        if assignments is not None:
            final_id = assignments["final_task_id"]
            owner_by_check = assignments["owner_by_check"]
            runtime_checks = {
                ev.get("check")
                for ev in (guards.get("events") or {}).get("analysis_check", [])
                if isinstance(ev, dict) and isinstance(ev.get("check"), str)
            }
            foreign = sorted(c for c in runtime_checks if c in owner_by_check and owner_by_check[c] != final_id)
            if foreign:
                raise GuardValidationError(
                    "UNAUTHORIZED_CHECK_OWNER",
                    f"Final stage emitted checks owned by other tasks: {foreign}",
                )
        return guards

    if not isinstance(dag_evidence, Mapping):
        raise GuardValidationError(
            "MISSING_DAG_CHECK_EVIDENCE",
            f"Multi-stage DAG with upstream checks requires host-verified dag_check_evidence for mode={mode!r}",
        )
    if dag_evidence.get("mode") != mode:
        raise GuardValidationError(
            "DAG_EVIDENCE_MODE_MISMATCH",
            f"dag_check_evidence mode={dag_evidence.get('mode')!r} cannot be reused for mode={mode!r}",
        )
    final_id = assignments["final_task_id"]
    final_checks = list(assignments["checks_by_task"].get(final_id) or [])
    final_scope = _resolve_check_scope_files(Path(run_root) if run_root else None, code_dir, final_id, None)
    final_res = _verify_stage_checks_static_and_runtime(
        code_dir=code_dir,
        guards_path=out_dir / "guards.json",
        guards_code_dir=code_dir,
        plan=plan,
        task_id=final_id,
        stage_checks=final_checks,
        scope_files=final_scope,
        intermediate_stage=False,
        full=full,
        owner_by_check=assignments["owner_by_check"],
    )

    locked_checks = [str(c) for c in (plan.get("checks") or [])]
    ev_checks = dag_evidence.get("checks") or {}
    ev_tasks = dag_evidence.get("tasks") or {}
    owner_by_check = assignments["owner_by_check"]
    tasks_by_id = assignments["tasks_by_id"]

    missing = sorted(set(locked_checks) - set(ev_checks))
    if missing:
        raise GuardValidationError(
            "PLAN_CHECK_COVERAGE_INCOMPLETE",
            f"dag_check_evidence is missing plan.checks: {missing}",
        )

    fm_files: dict[str, Any] = {}
    if run_root is not None:
        fm_path = Path(run_root).resolve() / "execution" / "freeze_manifest.json"
        if fm_path.is_file():
            fm_files = (read_json(fm_path) or {}).get("files") or {}

    for tid, t_checks in assignments["checks_by_task"].items():
        if not t_checks:
            continue
        t_issue = tasks_by_id.get(tid) or {}
        if tid != final_id and t_issue.get("status") != "frozen":
            raise GuardValidationError(
                "UPSTREAM_CHECK_OWNER_NOT_FROZEN",
                f"Upstream check owner {tid!r} is no longer frozen (status={t_issue.get('status')!r})",
            )
        t_entry = ev_tasks.get(tid)
        if not isinstance(t_entry, Mapping):
            raise GuardValidationError(
                "MISSING_DAG_CHECK_EVIDENCE",
                f"dag_check_evidence missing task entry for {tid!r}",
            )
        if tid != final_id:
            stage_info = get_intermediate_stage_info(Path(run_root), tid)
            if stage_info is None:
                raise GuardValidationError("INVALID_CHECK_OWNERSHIP", f"Missing stage info for {tid!r}")
            stage_dir = code_dir / stage_info["stage_dir"]
            if canonical_sha256(_local_file_map(stage_dir)) != t_entry.get("code_sha256"):
                raise GuardValidationError(
                    "DAG_EVIDENCE_CODE_DRIFT",
                    f"Code hash for stage {tid!r} does not match dag_check_evidence",
                )
            if fm_files and t_entry.get("lease_id"):
                fm_entry = fm_files.get(stage_info["entry"])
                if not isinstance(fm_entry, Mapping) or fm_entry.get("lease_id") != t_entry.get("lease_id"):
                    raise GuardValidationError(
                        "DAG_EVIDENCE_LEASE_MISMATCH",
                        f"Lease binding for stage {tid!r} does not match freeze_manifest.json",
                    )
            dep_out = Path(str(t_entry.get("out_dir") or ""))
            if not dep_out.is_absolute() and run_root is not None:
                dep_out = (Path(run_root).resolve() / dep_out).resolve()
            if not dep_out.is_dir() or canonical_sha256(_local_file_map(dep_out)) != t_entry.get("out_tree_hash"):
                raise GuardValidationError(
                    "DAG_EVIDENCE_OUT_DRIFT",
                    f"Output tree hash for stage {tid!r} does not match dag_check_evidence",
                )
            dep_guards = dep_out / "guards.json"
            if not dep_guards.is_file() or sha256_file(dep_guards) != t_entry.get("guards_sha256"):
                raise GuardValidationError(
                    "DAG_EVIDENCE_GUARDS_DRIFT",
                    f"guards.json hash for stage {tid!r} does not match dag_check_evidence",
                )
            _verify_stage_checks_static_and_runtime(
                code_dir=code_dir,
                guards_path=dep_guards,
                guards_code_dir=stage_dir,
                plan=plan,
                task_id=tid,
                stage_checks=t_checks,
                scope_files=list((t_issue.get("metadata") or {}).get("owned_files") or []),
                intermediate_stage=not stage_info["legacy_fit"],
                full=False,
                owner_by_check=owner_by_check,
            )
        else:
            if t_entry.get("guards_sha256") != final_res["guards_sha256"]:
                raise GuardValidationError(
                    "DAG_EVIDENCE_GUARDS_DRIFT",
                    f"Terminal task {final_id!r} guards.json hash does not match dag_check_evidence",
                )
            if t_entry.get("out_tree_hash") is not None and canonical_sha256(_local_file_map(out_dir)) != t_entry.get("out_tree_hash"):
                raise GuardValidationError(
                    "DAG_EVIDENCE_OUT_DRIFT",
                    f"Terminal task {final_id!r} output tree hash does not match dag_check_evidence",
                )
            if mode in {"full", "clean_verify"} and fm_files and t_entry.get("lease_id"):
                fm_entry = fm_files.get("reproduce.sh")
                if not isinstance(fm_entry, Mapping) or fm_entry.get("lease_id") != t_entry.get("lease_id"):
                    raise GuardValidationError(
                        "DAG_EVIDENCE_LEASE_MISMATCH",
                        f"Terminal lease binding for {final_id!r} does not match freeze_manifest.json",
                    )

    for chk in locked_checks:
        rec = ev_checks.get(chk)
        if not isinstance(rec, Mapping):
            raise GuardValidationError("PLAN_CHECK_COVERAGE_INCOMPLETE", f"Missing evidence record for check {chk!r}")
        expected_owner = owner_by_check.get(chk)
        if rec.get("owner_task_id") != expected_owner:
            raise GuardValidationError(
                "INVALID_CHECK_OWNERSHIP",
                f"Check {chk!r} evidence owner {rec.get('owner_task_id')!r} != DAG owner {expected_owner!r}",
            )
        if not rec.get("runtime_verified") or not rec.get("static_call_sites"):
            raise GuardValidationError(
                "MISSING_STAGE_CHECK_EVIDENCE",
                f"Check {chk!r} lacks verified static call sites and runtime confirmation",
            )

    merged_guards = copy.deepcopy(final_res["guards"])
    merged_guards["dag_check_evidence"] = copy.deepcopy(dict(dag_evidence))
    return merged_guards


def is_fit_prerequisite(root: Path, task_id: str) -> bool:
    """True for any host-locked, claim-free upstream artifact stage (legacy `fit` or `artifact_stage`)."""
    return get_intermediate_stage_info(root, task_id) is not None


def _resolve_check_scope_files(
    run_root: Path | None,
    code_dir: Path,
    task_id: str | None,
    task_owned_files: Sequence[str] | None,
) -> list[str] | None:
    """Scope static check/stat verification to owned files in multi-stage pipelines."""
    if run_root is not None and task_id and get_intermediate_stage_info(run_root, task_id) is not None:
        return list(task_owned_files) if task_owned_files is not None else None

    is_multistage = any(
        p.relative_to(code_dir).as_posix().startswith(("fit/", "stages/"))
        for p in code_dir.rglob("*.py")
    )
    if not is_multistage and run_root is not None:
        resolved = Path(run_root).resolve()
        if task_id:
            spec = get_stage_task_spec(resolved, task_id)
            if isinstance(spec, dict) and spec.get("kind") == "final_pipeline":
                is_multistage = True
        if not is_multistage:
            db_path = resolved / BEADS_DIRNAME / "beads.db"
            if db_path.is_file():
                try:
                    from beads_host import _SqliteBeadsBackend

                    for issue in _SqliteBeadsBackend(db_path).list_issues_ro():
                        if get_intermediate_stage_info(resolved, issue["id"]) is not None:
                            is_multistage = True
                            break
                except (OSError, ValueError):
                    pass
    if not is_multistage:
        return None
    if task_owned_files is not None:
        return list(task_owned_files)
    return [
        p.relative_to(code_dir).as_posix()
        for p in sorted(code_dir.rglob("*.py"))
        if not p.relative_to(code_dir).as_posix().startswith(("fit/", "stages/"))
    ]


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
    write_report: bool = True,
    report_filename: str | None = None,
    task_owned_files: Sequence[str] | None = None,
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

    if task_owned_files is not None:
        owned_source_bytes = 0
        source_suffixes = {".py", ".sh", ".r", ".R", ".jl", ".m"}
        for rel in task_owned_files:
            rel_norm = Path(rel).as_posix()
            p = Path(staging_dir) / rel_norm
            if p.is_file() and p.suffix in source_suffixes:
                owned_source_bytes += p.stat().st_size
        if owned_source_bytes > 240_000:
            raise GuardValidationError(
                "SOURCE_TOO_LARGE",
                "Owned task source exceeds the 240 KB review limit",
            )

    effective_scope = _resolve_check_scope_files(run_root, staging_dir, task_id, task_owned_files)

    # 1) Static AST, shell syntax, check_no_raw_data_io, check_no_beads_access, and Δ6 anti-batch audit.
    static_report = run_host_static_guards(
        staging_dir,
        required_checks=effective_checks,
        check_scope_files=effective_scope,
    )

    staged_files = _local_file_map(staging_dir)
    if canonical_sha256(staged_files) != staged_tree_hash:
        raise GuardValidationError("STAGED_HASH_DRIFT", "Staged tree changed before test execution")
    stage_info = get_intermediate_stage_info(run_root, task_id)
    fit_only = stage_info is not None
    entry = stage_info["entry"] if stage_info else "reproduce.sh"
    if entry not in staged_files:
        raise GuardValidationError(
            "MISSING_REPRODUCE_SH",
            f"Staged tree lacks {entry}; T04-B requires executing `bash reproduce.sh check`",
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
    logs_dir = Path(run_root).resolve() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    from performance_profiler import (
        capture_rusage_snapshot,
        diff_rusage_snapshot,
        measure_dir_stats,
        record_stage_performance,
    )

    in_bytes, _ = measure_dir_stats(staging_dir)
    t0 = time.perf_counter()
    ru0 = capture_rusage_snapshot()
    exec_result = _guarded_runner_call(
        Path(run_root), (out_dir, shards_dir, logs_dir), runner, staging_dir, out_dir, shards_dir, "check",
    )
    wall_s = time.perf_counter() - t0
    ru_diff = diff_rusage_snapshot(ru0, capture_rusage_snapshot())
    out_bytes, out_count = measure_dir_stats(out_dir)
    record_stage_performance(
        Path(run_root),
        task_id,
        mode="check",
        wall_seconds=wall_s,
        cpu_user_seconds=ru_diff["cpu_user_seconds"],
        cpu_system_seconds=ru_diff["cpu_system_seconds"],
        max_rss_mb=ru_diff["max_rss_mb"],
        gpu_used=False,
        input_bytes=in_bytes,
        output_bytes=out_bytes,
        output_file_count=out_count,
        cache_hit=False,
        exit_code=int(exec_result.get("exit_code", 0)),
        stage_dir=(stage_info or {}).get("stage_dir"),
    )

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
    inter_stage = stage_info is not None and not stage_info["legacy_fit"]
    try:
        verified_guards = ra.verify_guards(
            guards_path, scoped_plan, full=False, code_dir=staging_dir, intermediate_stage=inter_stage
        )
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
    if stage_info is not None:
        extra_runtime = sorted(set(runtime_checks) - set(effective_checks))
        if extra_runtime:
            raise GuardValidationError(
                "UNAUTHORIZED_CHECK_OWNER",
                f"Intermediate stage {task_id!r} emitted unassigned checks: {extra_runtime}",
            )
    try:
        active_assignments = resolve_dag_check_assignments(run_root, plan)
    except GuardValidationError:
        active_assignments = None
    if active_assignments is not None:
        owner_map = active_assignments["owner_by_check"]
        foreign_runtime = sorted(
            chk for chk in set(runtime_checks) if chk in owner_map and owner_map[chk] != task_id
        )
        if foreign_runtime:
            raise GuardValidationError(
                "UNAUTHORIZED_CHECK_OWNER",
                f"Task {task_id!r} emitted checks owned by other tasks: {foreign_runtime}",
            )

    smoke_path = out_dir / "smoke.csv"
    smoke_rows: list[dict] = []
    if smoke_path.is_file() or not (is_prerequisite_loader_only or fit_only):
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

    decl_stage_report: dict | None = None
    if plan.get("declarative_checks"):
        from declarative_checks import DeclarativeCheckError, assert_declarative_checks_pass

        up_dirs = _resolve_upstream_out_dirs_for_declarative(run_root, task_id)
        try:
            decl_stage_report = assert_declarative_checks_pass(
                plan,
                task_id=task_id,
                out_dir=out_dir,
                mode="check",
                upstream_out_dirs=up_dirs,
                is_final=(stage_info is None),
                produced_artifact_ids=_produces_for_task(run_root, task_id),
                claimed_artifact_ids=_claimed_artifact_ids(run_root),
            )
        except DeclarativeCheckError as exc:
            raise GuardValidationError(exc.error_code, str(exc)) from exc

    if stage_info is None:
        from structured_results import StructuredResultError, load_and_verify_result_manifest

        try:
            load_and_verify_result_manifest(out_dir, plan, mode="check")
        except StructuredResultError as exc:
            raise GuardValidationError(exc.error_code, str(exc)) from exc

    # 4) Evaluate `ReadyForFull` explicitly so `run_check(full=False)` is NEVER conflated with full readiness.
    ready_info = evaluate_ready_for_full(
        code_dir=staging_dir,
        out_dir=out_dir,
        plan=plan,
        assets=assets,
        run_root=run_root,
        check_scope_files=effective_scope,
        task_id=task_id,
        lease_id=lease_id,
    )

    dag_evidence = ready_info.pop("dag_check_evidence", None)
    dag_evidence_artifact: str | None = None
    dag_evidence_sha256: str | None = None
    if write_report and isinstance(dag_evidence, dict):
        leases_dir = work_dir / "leases"
        leases_dir.mkdir(parents=True, exist_ok=True)
        ev_name = f"{lease_id}.dag_check_evidence.json"
        ev_path = leases_dir / ev_name
        atomic_json(ev_path, dag_evidence)
        dag_evidence_artifact = ev_name
        dag_evidence_sha256 = sha256_file(ev_path)
        ready_info["dag_check_evidence_artifact"] = ev_name
        ready_info["dag_check_evidence_sha256"] = dag_evidence_sha256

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
            "out_dir": out_dir.resolve().relative_to(Path(run_root).resolve()).as_posix(),
            "out_artifacts": out_artifacts,
            "out_tree_hash": canonical_sha256(out_artifacts),
            "performance": {
                "wall_seconds": round(wall_s, 4),
                "cpu_user_seconds": round(ru_diff["cpu_user_seconds"], 4),
                "cpu_system_seconds": round(ru_diff["cpu_system_seconds"], 4),
                "max_rss_mb": ru_diff["max_rss_mb"],
                "input_bytes": in_bytes,
                "output_bytes": out_bytes,
                "output_file_count": out_count,
            },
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
        **({"declarative_checks_verification": decl_stage_report} if decl_stage_report is not None else {}),
        **({
            "dag_check_evidence_artifact": dag_evidence_artifact,
            "dag_check_evidence_sha256": dag_evidence_sha256,
        } if dag_evidence_artifact is not None else {}),
    }

    report_path: Path | None = None
    test_report_sha256: str | None = None
    if write_report:
        leases_dir = work_dir / "leases"
        leases_dir.mkdir(parents=True, exist_ok=True)
        fname = report_filename or f"{lease_id}.test_report.json"
        if Path(fname).name != fname or "/" in fname or "\\" in fname:
            raise ValueError(f"Invalid report_filename: {fname!r}")
        report_path = leases_dir / fname
        atomic_json(report_path, report_payload)
        test_report_sha256 = sha256_file(report_path)

    return {
        "report_path": report_path,
        "test_report_sha256": test_report_sha256,
        "contract_slices_sha256": contract_slices_sha256,
        "ready_for_full": ready_info,
        "out_dir": out_dir,
        "out_artifacts": out_artifacts,
        "log": exec_result.get("log"),
        "tail": str(exec_result.get("tail") or "")[-1500:],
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
    logs_dir = resolved_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    result = _guarded_runner_call(
        resolved_root, (full_out_dir, shards_dir, logs_dir), runner,
        resolved_code, full_out_dir, shards_dir, "full",
    )
    if canonical_sha256(_local_file_map(resolved_code)) != code_tree_hash:
        raise GuardValidationError("CODE_TREE_MUTATED", "Code tree changed during full experiment")
    if result.get("exit_code") != 0:
        raise GuardValidationError(
            "FULL_EXPERIMENT_FAILED",
            f"`bash reproduce.sh full` failed (exit {result.get('exit_code')}): {str(result.get('tail', ''))[-500:]}",
        )

    out_artifacts = _local_file_map(full_out_dir)
    guards = verify_pipeline_guards(
        resolved_root,
        full_out_dir,
        plan,
        full=True,
        code_dir=resolved_code,
        mode="full",
        dag_evidence=result.get("dag_check_evidence"),
    )
    rows = ra.load_results(full_out_dir / "results.csv", plan, full=True)
    from structured_results import StructuredResultError, load_and_verify_result_manifest

    try:
        structured_manifest = load_and_verify_result_manifest(full_out_dir, plan, mode="full")
    except StructuredResultError as exc:
        raise GuardValidationError(exc.error_code, str(exc)) from exc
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
        "structured_results": structured_manifest,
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
    logs_dir = resolved_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    result = _guarded_runner_call(
        resolved_root, (out_dir, clean_shards, logs_dir, replay_copy), runner,
        replay_copy, out_dir, clean_shards, "full",
    )
    if result.get("exit_code") != 0:
        raise RuntimeError(f"Independent replay failed ({result.get('log')}): {str(result.get('tail', ''))[-600:]}")

    artifacts = _local_file_map(out_dir)
    guards = verify_pipeline_guards(
        resolved_root,
        out_dir,
        plan,
        full=True,
        code_dir=replay_copy,
        mode="clean_verify",
        dag_evidence=result.get("dag_check_evidence"),
    )
    rows = ra.load_results(out_dir / "results.csv", plan, full=True)
    from structured_results import load_and_verify_result_manifest, verify_replay_numerical_equivalence

    clean_struct_manifest = load_and_verify_result_manifest(out_dir, plan, mode="clean_verify")
    replay_equiv = None
    done_marker = resolved_root / "execution.done.json"
    if clean_struct_manifest is not None and done_marker.is_file():
        done_doc = read_json(done_marker) or {}
        ref_path_str = done_doc.get("path")
        if not isinstance(ref_path_str, str) or not ref_path_str or not Path(ref_path_str).is_dir():
            raise ValueError("Cannot verify replay numerical equivalence: execution.done.json path is missing")
        replay_equiv = verify_replay_numerical_equivalence(
            Path(ref_path_str), out_dir, plan, clean_manifest=clean_struct_manifest
        )
    if plan.get("require_figures") and not list((out_dir / "figures").glob("*.png")):
        raise ValueError("Independent replay did not produce figures under figures/")

    return {
        "code": code_map,
        "code_tree_hash": canonical_sha256(code_map),
        "out_dir": out_dir,
        "artifacts": artifacts,
        "guards": guards,
        "rows": rows,
        "structured_results": clean_struct_manifest,
        "replay_equivalence": replay_equiv,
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
