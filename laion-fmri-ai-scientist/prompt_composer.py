"""T06-F Composable Prompt Assembly and Unified Locked Experiment Context.

Assembles modular prompt components from `prompts/{core,modalities,methods,datasets}/`
strictly from verified catalog modalities and plan methods (never leaking LAION rules into
non-LAION runs), and produces a single hash-bound `execution/experiment_context.json`
shared across Planner, Reviewer, Coordinator, Worker, and Reporter agents.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from primitives import atomic_json, canonical_sha256, read_json, sha256_file
from repo_contract import REPO_CONTRACT_FILENAME, ROOT

PROMPT_COMPOSER_VERSION = "t06f-v1"
EXPERIMENT_CONTEXT_FILENAME = "experiment_context.json"
VALID_ROLES = ("planner", "reviewer", "worker", "reporter")

_METHOD_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("methods/rsa.md", ("rsa", "rdm", "dissimilarity", "representational_similarity")),
    ("methods/connectivity.md", ("connectivity", "connectome", "fc_", "_fc", "network_contrast", "functional_connectivity")),
    (
        "methods/computational_modeling.md",
        ("simulation", "ddm", "drift", "reinforcement", "rl_", "mle", "parameter_recovery", "model_fit", "bayesian", "cognitive_model"),
    ),
    ("methods/encoding.md", ("encoding", "decoding", "ridge", "regression", "predict_roi", "cross_val")),
)


def _extract_method_corpus(plan: Mapping[str, Any] | None, catalog: Mapping[str, Any] | None) -> str:
    tokens: list[str] = []
    if isinstance(plan, Mapping):
        design = plan.get("design")
        if isinstance(design, Mapping) and isinstance(design.get("type"), str):
            tokens.append(design["type"])
        for a in plan.get("analyses") or []:
            if isinstance(a, Mapping):
                for k in ("id", "method"):
                    if isinstance(a.get(k), str):
                        tokens.append(a[k])
                for seq in ("outputs", "derives"):
                    for item in a.get(seq) or []:
                        if isinstance(item, str):
                            tokens.append(item)
        for s in plan.get("statistics") or []:
            if isinstance(s, Mapping) and isinstance(s.get("test"), str):
                tokens.append(s["test"])
        for obs in plan.get("observations") or []:
            if isinstance(obs, Mapping) and isinstance(obs.get("extensions"), Mapping):
                if "parameter_space" in obs["extensions"]:
                    tokens.append("parameter_recovery")
    if isinstance(catalog, Mapping):
        for mod in catalog.get("modalities") or []:
            if isinstance(mod, str):
                tokens.append(mod)
        for cap_id, info in (catalog.get("capabilities") or {}).items():
            if isinstance(info, Mapping) and info.get("status") == "AVAILABLE":
                if cap_id in {"connectivity_matrix", "pretrained_brain_encoder"}:
                    tokens.append(cap_id)
    return " ".join(tokens).lower()


def select_prompt_components(
    *,
    role: str,
    catalog: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    domain: str | None = None,
) -> list[str]:
    """Select only the relevant prompt components under `prompts/` for the run."""
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported prompt role {role!r}; expected one of {list(VALID_ROLES)}")

    selected: list[str] = [f"core/{role}.md"]

    # Collect verified modalities from catalog + resources.
    mods: set[str] = set()
    assets_seen: set[str] = set()
    if isinstance(catalog, Mapping):
        for m in catalog.get("modalities") or []:
            if isinstance(m, str) and m.strip():
                mods.add(m.strip().lower())
        for r in catalog.get("resources") or []:
            if isinstance(r, Mapping):
                if isinstance(r.get("modality"), str):
                    mods.add(r["modality"].strip().lower())
                for tag in r.get("modality_tags") or []:
                    if isinstance(tag, str):
                        mods.add(tag.strip().lower())
        for a in catalog.get("assets") or []:
            if isinstance(a, str):
                assets_seen.add(a.strip().lower())
    if isinstance(plan, Mapping):
        for a in (plan.get("data_access") or {}).keys():
            assets_seen.add(str(a).strip().lower())

    if mods & {"fmri", "fmri_laion"}:
        selected.append("modalities/fmri.md")
    if mods & {"eeg", "meg", "eeg_meg"}:
        selected.append("modalities/eeg_meg.md")
    if "behavioral" in mods:
        selected.append("modalities/behavioral.md")

    # Select method components from plan analyses/design/stats and catalog signals.
    corpus = _extract_method_corpus(plan, catalog)
    for rel_path, keywords in _METHOD_KEYWORDS:
        if any(kw in corpus for kw in keywords):
            if rel_path not in selected:
                selected.append(rel_path)

    # Dataset-specific LAION adapter module ONLY when LAION is actually present/requested (never leaked to non-LAION!).
    is_laion = (
        "fmri_laion" in mods
        or bool(assets_seen & {"laion", "laion_main"})
        or (domain == "laion_fmri" and not (mods - {"fmri_laion", "generic"}))
    )
    if is_laion and domain != "generic":
        selected.append("datasets/laion_fmri.md")

    return selected


def compose_prompt(
    *,
    role: str,
    catalog: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    domain: str | None = None,
    prompts_root: Path | str | None = None,
) -> dict[str, Any]:
    """Read and assemble selected prompt components with per-file SHA256 provenance."""
    p_root = Path(prompts_root).resolve() if prompts_root is not None else (ROOT / "prompts").resolve()
    rel_paths = select_prompt_components(role=role, catalog=catalog, plan=plan, domain=domain)
    components: list[dict[str, str]] = []
    blocks: list[str] = []
    for rel in rel_paths:
        target = (p_root / rel).resolve()
        if not target.is_relative_to(p_root) or not target.is_file() or target.is_symlink():
            raise FileNotFoundError(f"Prompt component missing or unsafe: {rel!r}")
        text = target.read_text(encoding="utf-8").strip()
        components.append({
            "path": f"prompts/{rel}",
            "sha256": sha256_file(target),
        })
        blocks.append(text)
    full_text = "\n\n---\n\n".join(blocks)
    return {
        "role": role,
        "version": PROMPT_COMPOSER_VERSION,
        "components": components,
        "text": full_text,
        "prompt_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
    }


def build_experiment_context(
    run_root: Path | str,
    *,
    plan: Mapping[str, Any],
    catalog: Mapping[str, Any] | None = None,
    binding: Mapping[str, Any] | None = None,
    domain: str | None = None,
    prompts_root: Path | str | None = None,
) -> dict[str, Any]:
    """Build one unified, hash-bound Locked Experiment Context shared across all agents."""
    from capability_catalog import get_registered_adapters

    root = Path(run_root).resolve()
    inputs_path = root / "inputs.json"
    plan_path = root / "plan.locked.json"
    rc_path = root / REPO_CONTRACT_FILENAME

    inputs_sha = sha256_file(inputs_path) if inputs_path.is_file() and not inputs_path.is_symlink() else None
    rc_sha = sha256_file(rc_path) if rc_path.is_file() and not rc_path.is_symlink() else None
    plan_sha = (
        sha256_file(plan_path)
        if plan_path.is_file() and not plan_path.is_symlink()
        else canonical_sha256(plan)
    )

    eff_catalog = dict(catalog or {})
    if not eff_catalog and (root / "execution" / "capability_catalog.json").is_file():
        try:
            eff_catalog = read_json(root / "execution" / "capability_catalog.json") or {}
        except (OSError, ValueError):
            eff_catalog = {}

    eff_binding = dict(binding or {})
    if not eff_binding and (root / "execution" / "plan_binding.json").is_file():
        try:
            eff_binding = read_json(root / "execution" / "plan_binding.json") or {}
        except (OSError, ValueError):
            eff_binding = {}

    role_prompts: dict[str, dict[str, Any]] = {}
    for role in VALID_ROLES:
        comp = compose_prompt(
            role=role,
            catalog=eff_catalog,
            plan=plan,
            domain=domain or plan.get("domain"),
            prompts_root=prompts_root,
        )
        role_prompts[role] = {
            "components": comp["components"],
            "prompt_sha256": comp["prompt_sha256"],
        }

    base_interfaces = [
        "primitives.load_input_array",
        "primitives.load_input_npz",
        "primitives.load_input_npy",
        "primitives.load_input_h5",
        "primitives.load_input_table",
        "primitives.load_input_json",
        "primitives.save_stage_artifact",
        "primitives.load_stage_artifact",
        "primitives.save_structured_result",
        "primitives.record_analysis_check",
        "primitives.record_deferred_statistic",
        "primitives.paired_inference",
        "primitives.holm_adjust",
        "primitives.structured_permutation",
        "primitives.mantel_permutation",
    ]
    if "fmri_laion" in (eff_catalog.get("modalities") or []):
        base_interfaces.extend([
            "primitives.load_metadata",
            "primitives.load_responses",
            "primitives.load_noise_ceiling",
            "primitives.load_nc_values",
        ])

    context_body: dict[str, Any] = {
        "version": 1,
        "composer_version": PROMPT_COMPOSER_VERSION,
        "bindings": {
            "inputs_sha256": inputs_sha,
            "repo_contract_sha256": rc_sha,
            "plan_sha256": plan_sha,
            "catalog_sha256": eff_catalog.get("catalog_sha256"),
            "contract_sha256": eff_binding.get("contract_sha256"),
        },
        "catalog_summary": {
            "modalities": eff_catalog.get("modalities") or [],
            "assets": eff_catalog.get("assets") or [],
            "resource_ids": [r.get("id") for r in (eff_catalog.get("resources") or []) if isinstance(r, Mapping)],
            "relations": eff_catalog.get("relations") or [],
            "unsupported_resources": eff_catalog.get("unsupported_resources") or [],
        },
        "feasibility_summary": {
            "plan_version": eff_binding.get("plan_version", plan.get("plan_version", 1)),
            "feasible": eff_binding.get("feasible", True),
            "state_counts": eff_binding.get("state_counts") or {},
            "claim_feasibility": eff_binding.get("claim_feasibility") or [],
        },
        "experiment_summary": {
            "plan_version": plan.get("plan_version", 1),
            "experimental_units": plan.get("experimental_units"),
            "design": plan.get("design"),
            "claim_ids": [c.get("id") for c in (plan.get("claims") or []) if isinstance(c, Mapping)],
            "analysis_ids": [a.get("id") for a in (plan.get("analyses") or []) if isinstance(a, Mapping)],
            "checks": list(plan.get("checks") or []),
            "declarative_checks_count": len(plan.get("declarative_checks") or []),
            "result_specs": list(plan.get("result_specs") or []),
            "execution_policy": plan.get("execution_policy") or {},
        },
        "allowed_interfaces": base_interfaces,
        "prompt_components": role_prompts,
        "adapter_versions": [
            {"adapter": a.adapter_name, "modality": a.modality, "priority": a.priority}
            for a in get_registered_adapters()
        ],
    }
    context_body["context_sha256"] = canonical_sha256(context_body)
    return context_body


def write_experiment_context(
    run_root: Path | str,
    *,
    plan: Mapping[str, Any],
    catalog: Mapping[str, Any] | None = None,
    binding: Mapping[str, Any] | None = None,
    domain: str | None = None,
    prompts_root: Path | str | None = None,
) -> dict[str, Any]:
    """Build and atomically persist `execution/experiment_context.json`."""
    root = Path(run_root).resolve()
    exec_dir = root / "execution"
    exec_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_experiment_context(
        root,
        plan=plan,
        catalog=catalog,
        binding=binding,
        domain=domain,
        prompts_root=prompts_root,
    )
    atomic_json(exec_dir / EXPERIMENT_CONTEXT_FILENAME, ctx)
    return ctx
