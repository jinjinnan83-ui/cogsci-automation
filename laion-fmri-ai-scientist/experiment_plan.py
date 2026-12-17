"""T06-C / T06-D Generic ExperimentPlan v2 Protocol and Five-State Evidence Feasibility Gate.

Provides:
- Versioned `ExperimentPlan v2` (`plan_version: 2`) validation with `experimental_units` as a
  first-class required field while keeping v1 plans 100% backward-compatible.
- Deterministic five-state evidence-based capability evaluation (`AVAILABLE`, `DERIVABLE`,
  `UNKNOWN`, `UNAVAILABLE`, `UNSUPPORTED`) that strictly separates missing scientific data
  (`UNAVAILABLE` -> testability review / `not_testable`) from engineering reader/runtime gaps
  (`UNSUPPORTED` -> engineering gap, NEVER conflated with `not_testable`).
- Unified `bind_plan_to_catalog(plan, catalog)` producing a hash-bound contract consumable by
  the independent plan reviewer and `capability_catalog.verify(contract, outputs)`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from declarative_checks import DeclarativeCheckError, validate_declarative_checks_spec
from primitives import SUPPORTED_TESTS, canonical_sha256

SUPPORTED_PLAN_VERSIONS = (1, 2)

VALID_DESIGN_TYPES = (
    "within_subject",
    "between_subject",
    "mixed",
    "longitudinal",
    "repeated_measures",
    "observational",
    "simulation",
)
VALID_CHECK_SAMPLING_STRATEGIES = (
    "full_sample",
    "stratified_subjects",
    "subsample_subjects",
    "subsample_trials",
    "subsample_stimuli",
    "subsample_channels",
    "subsample_nodes",
    "subsample_iterations",
    "subsample_grid",
)
VALID_EQUIVALENCE_METHODS = ("allclose", "exact", "max_abs_diff", "correlation_min")
VALID_RESULT_KINDS = ("matrix", "waveform", "time_series", "table", "parameters", "scalar_table", "array")
VALID_RESULT_FORMATS = ("npz", "npy", "csv", "tsv", "json")
VALID_RESPONSE_SOURCES = ("measured", "model", "both", "none")
VALID_EXPECTED_TESTABILITY = ("testable", "not_testable")

CAPABILITY_AVAILABLE = "AVAILABLE"
CAPABILITY_DERIVABLE = "DERIVABLE"
CAPABILITY_UNKNOWN = "UNKNOWN"
CAPABILITY_UNAVAILABLE = "UNAVAILABLE"
CAPABILITY_UNSUPPORTED = "UNSUPPORTED"
CAPABILITY_STATES = (
    CAPABILITY_AVAILABLE,
    CAPABILITY_DERIVABLE,
    CAPABILITY_UNKNOWN,
    CAPABILITY_UNAVAILABLE,
    CAPABILITY_UNSUPPORTED,
)

IDENTIFIER_RE = re.compile(r"[a-z0-9_|]{1,80}")
SHORT_LABEL_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
ROI_RE = re.compile(r"[A-Za-z0-9_-]+")

# Domain-general scientific derivation recipes:
# capability -> tuple of alternative prerequisite capability tuples (any satisfied recipe makes it DERIVABLE).
STANDARD_DERIVATION_RULES: dict[str, tuple[tuple[str, ...], ...]] = {
    "condition_contrast": (
        ("trial_level_signal", "event_condition_mapping"),
        ("behavioral_rt", "event_condition_mapping"),
        ("behavioral_accuracy", "event_condition_mapping"),
        ("roi_responses", "event_condition_mapping"),
    ),
    "subject_level_aggregate": (
        ("trial_level_signal", "subject_identity"),
        ("behavioral_rt", "subject_identity"),
        ("behavioral_accuracy", "subject_identity"),
        ("roi_responses", "subject_identity"),
        ("connectivity_matrix", "subject_identity"),
    ),
    "subject_level_statistics": (
        ("subject_identity", "event_condition_mapping"),
        ("subject_identity", "trial_level_signal"),
        ("subject_identity", "behavioral_rt"),
        ("subject_identity", "behavioral_accuracy"),
        ("subject_identity", "roi_responses"),
    ),
    "erp_waveform": (
        ("trial_level_signal", "time_axis"),
    ),
    "time_window_amplitude": (
        ("trial_level_signal", "time_axis"),
    ),
    "rt_condition_contrast": (
        ("behavioral_rt", "event_condition_mapping"),
    ),
    "accuracy_condition_contrast": (
        ("behavioral_accuracy", "event_condition_mapping"),
    ),
    "brain_behavior_coupling": (
        ("trial_level_signal", "behavioral_rt", "cross_modal_alignment"),
        ("trial_level_signal", "behavioral_accuracy", "cross_modal_alignment"),
        ("trial_level_signal", "behavioral_rt", "subject_identity"),
        ("trial_level_signal", "behavioral_accuracy", "subject_identity"),
    ),
    "rdm_matrix": (
        ("trial_level_signal", "stimulus_metadata"),
        ("roi_responses", "stimulus_metadata"),
        ("trial_level_signal", "event_condition_mapping"),
    ),
    "connectivity_summary": (
        ("connectivity_matrix", "subject_identity"),
    ),
    "simulation_output": (
        ("simulation_model",),
    ),
}

_SUPPORTED_READER_FORMATS = frozenset({"csv", "tsv", "npz", "npy", "json", "h5", "hdf5"})


def get_plan_version(plan: Mapping[str, Any]) -> int:
    raw = plan.get("plan_version")
    if raw is None:
        return 1
    if type(raw) is not int or raw not in SUPPORTED_PLAN_VERSIONS:
        raise ValueError(
            f"plan.plan_version must be an integer in {SUPPORTED_PLAN_VERSIONS}; got {raw!r}"
        )
    return raw


def is_plan_v2(plan: Mapping[str, Any]) -> bool:
    return get_plan_version(plan) == 2


def effective_response_source(plan: Mapping[str, Any]) -> str:
    raw = plan.get("response_source")
    if isinstance(raw, str) and raw:
        return raw
    if is_plan_v2(plan):
        design = plan.get("design")
        if isinstance(design, Mapping) and design.get("type") == "simulation":
            return "none"
    return "measured"


def plan_allows_deferred_check_stats(plan: Mapping[str, Any]) -> bool:
    """Return True only when plan.execution_policy.check_sampling explicitly enables deferred check stats."""
    ep = plan.get("execution_policy")
    if not isinstance(ep, Mapping):
        return False
    cs = ep.get("check_sampling")
    if not isinstance(cs, Mapping):
        return False
    return bool(cs.get("defer_confirmatory_stats") is True)


def _validate_statistics_list(stats: Any) -> None:
    if not isinstance(stats, list):
        raise ValueError(f"plan.statistics must be a list; got {type(stats).__name__}")
    for index, spec in enumerate(stats):
        if not isinstance(spec, dict):
            raise ValueError(f"statistics[{index}] must be an object; got {type(spec).__name__}")
        if spec.get("test") not in SUPPORTED_TESTS:
            raise ValueError(
                f"statistics[{index}].test={spec.get('test')!r} is not supported; "
                f"set it to one of: {', '.join(SUPPORTED_TESTS)} (or 'estimate' to run a "
                "declared custom method) and keep every other field as planned"
            )


def _validate_data_access_schema(access: Any) -> None:
    if not isinstance(access, dict):
        raise ValueError(f"plan.data_access must be a dict; got {type(access).__name__}")
    for asset_name, paths in access.items():
        if not isinstance(asset_name, str) or not asset_name.strip():
            raise ValueError("data_access keys must be nonempty asset names")
        if not isinstance(paths, list) or any(not isinstance(x, str) for x in paths):
            raise ValueError(f"data_access[{asset_name}] must be a list of relative subpaths")
        for entry in paths:
            if entry.startswith("/") or ".." in entry.split("/"):
                raise ValueError(
                    f"data_access[{asset_name}] must use relative paths without '..': {entry!r}"
                )


def _validate_nonempty_str_list(value: Any, field_name: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings; got {type(value).__name__}")
    if not allow_empty and not value:
        raise ValueError(f"{field_name} must be a nonempty list of strings")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a nonempty string; got {item!r}")
        out.append(item.strip())
    return out


def validate_experiment_plan_v2(plan: Mapping[str, Any], *, legacy_identifiers: bool = False) -> None:
    """Validate an ExperimentPlan v2 (`plan_version: 2`) without LAION-specific top-level coupling."""
    if get_plan_version(plan) != 2:
        raise ValueError("validate_experiment_plan_v2 requires plan.plan_version == 2")

    if plan.get("untestable_claims"):
        raise ValueError(
            "plan.untestable_claims is outside the results contract; move each entry into "
            "plan.claims with source, prediction, primary_metric, requires, evidence and a reason "
            "it cannot be tested, then clear plan.untestable_claims. Preserve all existing claims."
        )

    # 1) First-class experimental_units (inference & observation hierarchy)
    units = plan.get("experimental_units")
    if not isinstance(units, dict):
        raise ValueError(
            "plan.experimental_units must be an object declaring at least 'inference' and 'observation' "
            "(e.g. {'inference': 'subject', 'observation': 'trial'})"
        )
    for req_key in ("inference", "observation"):
        val = units.get(req_key)
        if not isinstance(val, str) or not SHORT_LABEL_RE.fullmatch(val.strip()):
            raise ValueError(
                f"plan.experimental_units.{req_key} must be a short [A-Za-z0-9_.-] label; got {val!r}"
            )
    for opt_list in ("grouping", "nesting"):
        if opt_list in units and units[opt_list] is not None:
            items = _validate_nonempty_str_list(
                units[opt_list], f"plan.experimental_units.{opt_list}", allow_empty=True
            )
            for idx, item in enumerate(items):
                if not SHORT_LABEL_RE.fullmatch(item):
                    raise ValueError(
                        f"plan.experimental_units.{opt_list}[{idx}] must match [A-Za-z0-9_.-]; got {item!r}"
                    )
    if "notes" in units and units["notes"] is not None and not isinstance(units["notes"], str):
        raise ValueError("plan.experimental_units.notes must be a string")

    # 2) Experimental design
    design = plan.get("design")
    if not isinstance(design, dict):
        raise ValueError("plan.design must be an object with at least 'type'")
    design_type = design.get("type")
    if design_type not in VALID_DESIGN_TYPES:
        raise ValueError(
            f"plan.design.type must be one of {list(VALID_DESIGN_TYPES)}; got {design_type!r}"
        )
    for list_field in ("factors", "conditions"):
        if list_field in design and design[list_field] is not None and not isinstance(design[list_field], list):
            raise ValueError(f"plan.design.{list_field} must be a list")
    for str_field in ("pairing", "split_unit"):
        if str_field in design and design[str_field] is not None:
            if not isinstance(design[str_field], str) or not design[str_field].strip():
                raise ValueError(f"plan.design.{str_field} must be a nonempty string or null")
    if "extensions" in design and design["extensions"] is not None and not isinstance(design["extensions"], dict):
        raise ValueError("plan.design.extensions must be an object")

    # 3) Conditions
    conditions = plan.get("conditions")
    if not isinstance(conditions, list):
        raise ValueError(f"plan.conditions must be a list; got {type(conditions).__name__}")

    # 4) Response source (optional in v2, never bound to LAION protocol/rois)
    if "response_source" in plan and plan["response_source"] is not None:
        if plan["response_source"] not in VALID_RESPONSE_SOURCES:
            raise ValueError(
                f"plan.response_source must be one of {list(VALID_RESPONSE_SOURCES)}; "
                f"got {plan['response_source']!r}"
            )
    eff_source = effective_response_source(plan)

    # Optional backward-compatible fields (purely optional in v2)
    if "protocol" in plan and plan["protocol"] is not None:
        if not isinstance(plan["protocol"], str) or not SHORT_LABEL_RE.fullmatch(plan["protocol"]):
            raise ValueError("plan.protocol must be null or a short [A-Za-z0-9_.-] label")
    if "rois" in plan and plan["rois"] is not None:
        rois = plan["rois"]
        if not isinstance(rois, list) or any(
            not isinstance(r, str) or not ROI_RE.fullmatch(r) for r in rois
        ):
            raise ValueError("plan.rois must be a list of strings matching [A-Za-z0-9_-]")
        if len(set(rois)) != len(rois):
            raise ValueError("plan.rois must not contain duplicates")
    if "domain" in plan and plan["domain"] is not None:
        if plan["domain"] not in ("generic", "laion_fmri"):
            raise ValueError(f"plan.domain preset must be 'generic' or 'laion_fmri'; got {plan['domain']!r}")

    # 5) Logical resources
    resources = plan.get("resources")
    if not isinstance(resources, list):
        raise ValueError(f"plan.resources must be a list; got {type(resources).__name__}")
    if design_type != "simulation" and eff_source != "none" and not resources:
        raise ValueError(
            "plan.resources must declare at least one logical resource when analyzing mounted data"
        )
    seen_res_ids: set[str] = set()
    for idx, res in enumerate(resources):
        if isinstance(res, str):
            rid = res.strip()
            if not rid:
                raise ValueError(f"plan.resources[{idx}] must be a nonempty resource id")
        elif isinstance(res, dict):
            rid_raw = res.get("id")
            if not isinstance(rid_raw, str) or not rid_raw.strip():
                raise ValueError(f"plan.resources[{idx}].id must be a nonempty string")
            rid = rid_raw.strip()
            for opt_str in ("asset", "path", "role", "modality"):
                if opt_str in res and res[opt_str] is not None:
                    if not isinstance(res[opt_str], str) or not res[opt_str].strip():
                        raise ValueError(f"plan.resources[{idx}].{opt_str} must be a nonempty string")
            if "extensions" in res and res["extensions"] is not None and not isinstance(res["extensions"], dict):
                raise ValueError(f"plan.resources[{idx}].extensions must be an object")
        else:
            raise ValueError(f"plan.resources[{idx}] must be a string or object")
        if rid in seen_res_ids:
            raise ValueError(f"plan.resources[{idx}] duplicates resource id {rid!r}")
        seen_res_ids.add(rid)

    # 6) Observations (modality extensions such as rois/channels/aois/parameter_space live here)
    observations = plan.get("observations")
    if not isinstance(observations, list):
        raise ValueError(f"plan.observations must be a list; got {type(observations).__name__}")
    seen_obs_ids: set[str] = set()
    for idx, obs in enumerate(observations):
        if isinstance(obs, str):
            if not obs.strip():
                raise ValueError(f"plan.observations[{idx}] must be nonempty")
        elif isinstance(obs, dict):
            oid = obs.get("id")
            if not isinstance(oid, str) or not oid.strip():
                raise ValueError(f"plan.observations[{idx}].id must be a nonempty string")
            if oid.strip() in seen_obs_ids:
                raise ValueError(f"plan.observations[{idx}] duplicates observation id {oid!r}")
            seen_obs_ids.add(oid.strip())
            if "extensions" in obs and obs["extensions"] is not None and not isinstance(obs["extensions"], dict):
                raise ValueError(f"plan.observations[{idx}].extensions must be an object")
        else:
            raise ValueError(f"plan.observations[{idx}] must be a string or object")

    # 7) Preprocessing
    preprocessing = plan.get("preprocessing")
    if not isinstance(preprocessing, list):
        raise ValueError(f"plan.preprocessing must be a list; got {type(preprocessing).__name__}")
    for idx, step in enumerate(preprocessing):
        if isinstance(step, str):
            if not step.strip():
                raise ValueError(f"plan.preprocessing[{idx}] must be a nonempty string")
        elif isinstance(step, dict):
            if not any(isinstance(step.get(k), str) and step[k].strip() for k in ("id", "step", "description")):
                raise ValueError(f"plan.preprocessing[{idx}] object needs 'id', 'step', or 'description'")
            for lkey in ("inputs", "outputs", "derives"):
                if lkey in step and step[lkey] is not None:
                    _validate_nonempty_str_list(
                        step[lkey], f"plan.preprocessing[{idx}].{lkey}", allow_empty=True
                    )
        else:
            raise ValueError(f"plan.preprocessing[{idx}] must be a string or object")

    # 8) Analyses (logical inputs -> outputs, optional derives & modality extensions)
    analyses = plan.get("analyses")
    if not isinstance(analyses, list) or not analyses:
        raise ValueError("plan.analyses must be a nonempty list of analysis objects")
    seen_analysis_ids: set[str] = set()
    for idx, item in enumerate(analyses):
        if not isinstance(item, dict):
            raise ValueError(f"plan.analyses[{idx}] must be an object; got {type(item).__name__}")
        aid = item.get("id")
        if not isinstance(aid, str) or not SHORT_LABEL_RE.fullmatch(aid.strip()):
            raise ValueError(f"plan.analyses[{idx}].id must be a short [A-Za-z0-9_.-] label; got {aid!r}")
        if aid.strip() in seen_analysis_ids:
            raise ValueError(f"plan.analyses[{idx}].id={aid!r} is duplicated")
        seen_analysis_ids.add(aid.strip())
        method = item.get("method")
        if not isinstance(method, str) or not method.strip():
            raise ValueError(f"plan.analyses[{idx}].method must be a nonempty string")
        _validate_nonempty_str_list(
            item.get("inputs"),
            f"plan.analyses[{idx}].inputs",
            allow_empty=(design_type == "simulation"),
        )
        _validate_nonempty_str_list(
            item.get("outputs"),
            f"plan.analyses[{idx}].outputs",
            allow_empty=False,
        )
        if "derives" in item and item["derives"] is not None:
            _validate_nonempty_str_list(item["derives"], f"plan.analyses[{idx}].derives", allow_empty=True)
        if "extensions" in item and item["extensions"] is not None and not isinstance(item["extensions"], dict):
            raise ValueError(f"plan.analyses[{idx}].extensions must be an object")

    # 9) Claims (with explicit `requires` and `evidence` for T06-D!)
    claims = plan.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("plan.claims must declare at least one claim")
    claim_ids: set[str] = set()
    for idx, claim in enumerate(claims):
        if not isinstance(claim, dict):
            raise ValueError(f"claims[{idx}] must be an object; got {type(claim).__name__}")
        for key in ("id", "source", "prediction"):
            if not isinstance(claim.get(key), str) or not claim[key].strip():
                raise ValueError(
                    f"claims[{idx}].{key} must be a nonempty string; got {claim.get(key)!r}"
                )
        if claim["id"] in claim_ids:
            raise ValueError(f"claims[{idx}].id={claim['id']!r} is duplicated")
        controls = claim.get("control_metrics", [])
        if not isinstance(controls, list) or any(not isinstance(name, str) for name in controls):
            raise ValueError(f"claims[{idx}].control_metrics must be a list of strings")
        metrics = [claim.get("primary_metric"), *controls]
        if "not_testable" in metrics:
            raise ValueError(
                f"Claim {claim['id']}: do not set primary_metric or control_metrics to 'not_testable' "
                "in the plan; declare the target [a-z0-9_|] metric identifier and explain why it "
                "cannot be tested in prediction."
            )
        if any(
            not isinstance(name, str) or not name.strip() or name != name.strip()
            for name in metrics
        ) or len(set(metrics)) != len(metrics):
            raise ValueError(f"claims[{idx}].primary_metric and control_metrics must be distinct nonempty names")
        if not legacy_identifiers and any(not IDENTIFIER_RE.fullmatch(name) for name in metrics):
            raise ValueError(
                f"Claim {claim['id']}: primary_metric and control_metrics must use "
                "[a-z0-9_|] identifiers of 1–80 characters. Put descriptions in prediction."
            )
        reqs = _validate_nonempty_str_list(claim.get("requires"), f"claims[{idx}].requires", allow_empty=False)
        if len(reqs) != len(set(reqs)):
            raise ValueError(f"claims[{idx}].requires must not contain duplicate capability entries")
        _validate_nonempty_str_list(claim.get("evidence"), f"claims[{idx}].evidence", allow_empty=False)
        if "expected_testability" in claim and claim["expected_testability"] is not None:
            if claim["expected_testability"] not in VALID_EXPECTED_TESTABILITY:
                raise ValueError(
                    f"claims[{idx}].expected_testability must be in {list(VALID_EXPECTED_TESTABILITY)}"
                )
        claim_ids.add(claim["id"])

    # 10) Statistics, checks, declarative_checks, result_specs, execution_policy, seeds, data_access
    _validate_statistics_list(plan.get("statistics", []))

    checks = plan.get("checks", [])
    if not isinstance(checks, list) or any(not isinstance(c, str) or not c.strip() for c in checks):
        raise ValueError("plan.checks must be a list of nonempty check names")
    if not legacy_identifiers and (
        len(checks) != len(set(checks)) or any(not IDENTIFIER_RE.fullmatch(c) for c in checks)
    ):
        raise ValueError("plan.checks must use distinct [a-z0-9_|] identifiers of 1–80 characters")

    if plan.get("declarative_checks") is not None:
        try:
            validate_declarative_checks_spec(plan)
        except DeclarativeCheckError as exc:
            raise ValueError(f"{exc.error_code}: {exc}") from exc

    if "result_specs" in plan and plan["result_specs"] is not None:
        rspecs = plan["result_specs"]
        if not isinstance(rspecs, list):
            raise ValueError(f"plan.result_specs must be a list; got {type(rspecs).__name__}")
        seen_rids: set[str] = set()
        for idx, spec in enumerate(rspecs):
            if not isinstance(spec, dict):
                raise ValueError(f"plan.result_specs[{idx}] must be an object")
            rsid = spec.get("id")
            if not isinstance(rsid, str) or not SHORT_LABEL_RE.fullmatch(rsid.strip()):
                raise ValueError(f"plan.result_specs[{idx}].id must be a short [A-Za-z0-9_.-] label")
            if rsid.strip() in seen_rids:
                raise ValueError(f"plan.result_specs[{idx}].id={rsid!r} is duplicated")
            seen_rids.add(rsid.strip())
            if "claim_id" in spec and spec["claim_id"] is not None and spec["claim_id"] not in claim_ids:
                raise ValueError(
                    f"plan.result_specs[{idx}].claim_id={spec['claim_id']!r} does not match any plan claim"
                )
            if "artifact" in spec and spec["artifact"] is not None:
                art = spec["artifact"]
                if not isinstance(art, str) or not art.strip() or art.startswith("/") or ".." in art.split("/"):
                    raise ValueError(f"plan.result_specs[{idx}].artifact must be a safe relative path")
                clean_art = art.strip().lstrip("/")
                if Path(clean_art).name == "guards.json" or clean_art == "results/result_manifest.json":
                    raise ValueError(
                        f"plan.result_specs[{idx}].artifact cannot reference protected path {art!r}"
                    )
            if "required_in_modes" in spec and spec["required_in_modes"] is not None:
                rm = _validate_nonempty_str_list(
                    spec["required_in_modes"], f"plan.result_specs[{idx}].required_in_modes", allow_empty=False
                )
                valid_rm = {"check", "full", "clean_verify"}
                if any(m not in valid_rm for m in rm):
                    raise ValueError(
                        f"plan.result_specs[{idx}].required_in_modes entries must be in {sorted(valid_rm)}"
                    )
                if not (set(rm) & {"full", "clean_verify"}):
                    raise ValueError(
                        f"plan.result_specs[{idx}].required_in_modes must include 'full' or 'clean_verify'"
                    )
            if "kind" in spec and spec["kind"] is not None and spec["kind"] not in VALID_RESULT_KINDS:
                raise ValueError(
                    f"plan.result_specs[{idx}].kind must be one of {list(VALID_RESULT_KINDS)}; got {spec['kind']!r}"
                )
            if "format" in spec and spec["format"] is not None and spec["format"] not in VALID_RESULT_FORMATS:
                raise ValueError(
                    f"plan.result_specs[{idx}].format must be one of {list(VALID_RESULT_FORMATS)}; got {spec['format']!r}"
                )
            if "axes" in spec and spec["axes"] is not None:
                _validate_nonempty_str_list(spec["axes"], f"plan.result_specs[{idx}].axes", allow_empty=False)
            if "unit" in spec and spec["unit"] is not None:
                if not isinstance(spec["unit"], str) or not spec["unit"].strip():
                    raise ValueError(f"plan.result_specs[{idx}].unit must be a nonempty string")
            if "equivalence_rule" in spec and spec["equivalence_rule"] is not None:
                eq = spec["equivalence_rule"]
                if not isinstance(eq, dict) or eq.get("method") not in VALID_EQUIVALENCE_METHODS:
                    raise ValueError(
                        f"plan.result_specs[{idx}].equivalence_rule.method must be in {list(VALID_EQUIVALENCE_METHODS)}"
                    )
                for tol_key in ("atol", "rtol"):
                    if tol_key in eq and eq[tol_key] is not None:
                        if not isinstance(eq[tol_key], (int, float)) or isinstance(eq[tol_key], bool) or float(eq[tol_key]) < 0:
                            raise ValueError(f"plan.result_specs[{idx}].equivalence_rule.{tol_key} must be >= 0")
                if "min_corr" in eq and eq["min_corr"] is not None:
                    mc = eq["min_corr"]
                    if not isinstance(mc, (int, float)) or isinstance(mc, bool) or not (0.0 < float(mc) <= 1.0):
                        raise ValueError(f"plan.result_specs[{idx}].equivalence_rule.min_corr must be in (0, 1]")

    if "execution_policy" in plan and plan["execution_policy"] is not None:
        ep = plan["execution_policy"]
        if not isinstance(ep, dict):
            raise ValueError(f"plan.execution_policy must be an object; got {type(ep).__name__}")
        cs = ep.get("check_sampling")
        if cs is not None:
            if isinstance(cs, str):
                if not cs.strip():
                    raise ValueError("plan.execution_policy.check_sampling string must be nonempty")
            elif isinstance(cs, dict):
                strat = cs.get("strategy")
                if strat not in VALID_CHECK_SAMPLING_STRATEGIES:
                    raise ValueError(
                        f"plan.execution_policy.check_sampling.strategy must be in {list(VALID_CHECK_SAMPLING_STRATEGIES)}; got {strat!r}"
                    )
                if "preserve" in cs and cs["preserve"] is not None:
                    _validate_nonempty_str_list(cs["preserve"], "plan.execution_policy.check_sampling.preserve", allow_empty=True)
                if "defer_confirmatory_stats" in cs and type(cs["defer_confirmatory_stats"]) is not bool:
                    raise ValueError("plan.execution_policy.check_sampling.defer_confirmatory_stats must be a boolean")
                if "smoke_n" in cs and cs["smoke_n"] is not None:
                    if type(cs["smoke_n"]) is not int or cs["smoke_n"] <= 0:
                        raise ValueError("plan.execution_policy.check_sampling.smoke_n must be a positive integer")
            else:
                raise ValueError("plan.execution_policy.check_sampling must be a string or object")

    for list_opt in ("paper_code_conflicts", "undisclosed_assumptions"):
        if list_opt in plan and plan[list_opt] is not None and not isinstance(plan[list_opt], list):
            raise ValueError(f"plan.{list_opt} must be a list")

    seeds = plan.get("seeds", {})
    if not isinstance(seeds, dict) or any(type(seed) is not int or seed < 0 for seed in seeds.values()):
        raise ValueError("Optional seeds must map steps to nonnegative integers")
    if type(plan.get("require_figures", False)) is not bool:
        raise ValueError("require_figures must be a boolean")

    _validate_data_access_schema(plan.get("data_access"))


def _collect_declared_derivations(plan: Mapping[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    """Collect computation steps declared in plan.analyses and plan.preprocessing that derive capabilities/outputs."""
    derivers_by_cap: dict[str, list[dict[str, Any]]] = {}
    declared_outputs: set[str] = set()

    for idx, step in enumerate(plan.get("preprocessing") or []):
        if isinstance(step, Mapping):
            sid = str(step.get("id") or step.get("step") or f"preprocessing[{idx}]")
            inputs = [str(x).strip() for x in (step.get("inputs") or []) if isinstance(x, str) and x.strip()]
            outputs = [str(x).strip() for x in (step.get("outputs") or []) if isinstance(x, str) and x.strip()]
            derives = [str(x).strip() for x in (step.get("derives") or []) if isinstance(x, str) and x.strip()]
            declared_outputs.update(outputs)
            for cap in [*derives, *outputs]:
                derivers_by_cap.setdefault(cap, []).append({
                    "source": f"preprocessing[{idx}]",
                    "id": sid,
                    "inputs": inputs,
                })

    for idx, analysis in enumerate(plan.get("analyses") or []):
        if not isinstance(analysis, Mapping):
            continue
        aid = str(analysis.get("id") or f"analyses[{idx}]")
        method = str(analysis.get("method") or "").strip()
        inputs = [str(x).strip() for x in (analysis.get("inputs") or []) if isinstance(x, str) and x.strip()]
        outputs = [str(x).strip() for x in (analysis.get("outputs") or []) if isinstance(x, str) and x.strip()]
        derives = [str(x).strip() for x in (analysis.get("derives") or []) if isinstance(x, str) and x.strip()]
        declared_outputs.update(outputs)
        declared_outputs.add(aid)
        targets = [*derives, *outputs, aid]
        if method:
            targets.append(method)
        for cap in targets:
            derivers_by_cap.setdefault(cap, []).append({
                "source": f"analyses[{idx}]",
                "id": aid,
                "inputs": inputs,
                "method": method,
            })

    return derivers_by_cap, declared_outputs


def _match_planned_resource(
    spec: str | Mapping[str, Any],
    catalog_resources: Sequence[Mapping[str, Any]],
) -> tuple[str, Mapping[str, Any] | None]:
    if isinstance(spec, str):
        rid = spec.strip()
        for res in catalog_resources:
            if res.get("id") == rid or res.get("path") == rid or Path(str(res.get("path") or "")).name == rid:
                return rid, res
        return rid, None

    rid = str(spec.get("id") or "").strip()
    want_asset = str(spec.get("asset") or "").strip()
    want_path = str(spec.get("path") or "").strip().lstrip("/")

    if want_asset and want_path:
        for res in catalog_resources:
            if res.get("asset") == want_asset and str(res.get("path") or "").lstrip("/") == want_path:
                return rid, res
    if want_path:
        for res in catalog_resources:
            if str(res.get("path") or "").lstrip("/") == want_path:
                return rid, res
    for res in catalog_resources:
        if res.get("id") == rid:
            return rid, res
    return rid, None


def evaluate_five_state_feasibility(
    plan: Mapping[str, Any],
    catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """T06-D Five-State Evidence-Based Scientific Feasibility Evaluation.

    Classifies every required capability into:
    - AVAILABLE: verified in catalog -> allowed
    - DERIVABLE: derivable from verified capabilities -> requires declared computation step
    - UNKNOWN: uninspected/truncated authorized files -> request read-only probing
    - UNAVAILABLE: confirmed missing scientific data -> routes to testability review (not_testable allowed)
    - UNSUPPORTED: missing format reader or engineering runtime -> engineering gap (NEVER not_testable)
    """
    cat_caps: Mapping[str, Mapping[str, Any]] = catalog.get("capabilities") or {}
    cat_resources: Sequence[Mapping[str, Any]] = catalog.get("resources") or []
    unsupported_res: Sequence[Mapping[str, Any]] = catalog.get("unsupported_resources") or []
    uninspected_files: Sequence[Mapping[str, Any]] = catalog.get("uninspected_files") or []
    mounted_assets = set(catalog.get("assets") or [])
    has_uninspected = bool(uninspected_files)

    design = plan.get("design") if isinstance(plan.get("design"), Mapping) else {}
    is_simulation = design.get("type") == "simulation"
    derivers_by_cap, declared_outputs = _collect_declared_derivations(plan)

    # Index unsupported capability hints and unsupported resource IDs.
    unsupported_by_id: dict[str, Mapping[str, Any]] = {str(u["id"]): u for u in unsupported_res if u.get("id")}
    unsupported_by_hint: dict[str, list[Mapping[str, Any]]] = {}
    for u in unsupported_res:
        for hint in u.get("blocked_capability_hints") or []:
            unsupported_by_hint.setdefault(str(hint), []).append(u)

    # Bind declared v2 resources (if any) to catalog resources.
    bound_resources: list[dict[str, Any]] = []
    missing_resources: list[dict[str, Any]] = []
    bound_available_ids: set[str] = {
        str(r["id"])
        for r in cat_resources
        if r.get("supported") and r.get("reader_status") == "AVAILABLE"
    }
    blocking_issues: list[dict[str, Any]] = []
    engineering_gaps: list[dict[str, Any]] = []
    testability_review_required: list[dict[str, Any]] = []
    probe_required: list[dict[str, Any]] = []

    if is_plan_v2(plan):
        for idx, rspec in enumerate(plan.get("resources") or []):
            planned_id, matched = _match_planned_resource(rspec, cat_resources)
            if matched is None:
                state = CAPABILITY_UNKNOWN if has_uninspected else CAPABILITY_UNAVAILABLE
                miss_entry = {
                    "planned_id": planned_id,
                    "state": state,
                    "reason": (
                        "Authorized files include uninspected entries; probe before assuming resource is absent"
                        if has_uninspected
                        else f"Logical resource {planned_id!r} was not discovered in authorized mounted assets"
                    ),
                }
                missing_resources.append(miss_entry)
                if state == CAPABILITY_UNKNOWN:
                    probe_required.append({"target": f"resource:{planned_id}", "uninspected_files": list(uninspected_files)[:8]})
                    blocking_issues.append({
                        "code": "CAPABILITY_UNKNOWN_PROBE_REQUIRED",
                        "state": CAPABILITY_UNKNOWN,
                        "paths": [f"plan.resources[{idx}]", "plan.data_access"],
                        "problem": miss_entry["reason"],
                        "fix": "Run read-only schema probing (inspect_schema/probe_input_schema) or refine data_access before locking.",
                    })
                else:
                    blocking_issues.append({
                        "code": "MISSING_PLANNED_RESOURCE",
                        "state": CAPABILITY_UNAVAILABLE,
                        "paths": [f"plan.resources[{idx}]", "plan.data_access"],
                        "problem": miss_entry["reason"],
                        "fix": "Align plan.resources with discovered catalog resources or update plan.data_access.",
                    })
                continue

            if not matched.get("supported") and matched.get("reader_status") == "UNSUPPORTED":
                gap = {
                    "target": f"resource:{planned_id}",
                    "catalog_id": matched["id"],
                    "format": matched.get("format"),
                    "path": matched.get("path"),
                    "state": CAPABILITY_UNSUPPORTED,
                    "reason": matched.get("unsupported_reason"),
                }
                engineering_gaps.append(gap)
                bound_resources.append({
                    "planned_id": planned_id,
                    "catalog_id": matched["id"],
                    "asset": matched.get("asset"),
                    "path": matched.get("path"),
                    "format": matched.get("format"),
                    "state": CAPABILITY_UNSUPPORTED,
                    "file_sha256": matched.get("file_sha256"),
                })
                blocking_issues.append({
                    "code": "ENGINEERING_CAPABILITY_GAP",
                    "state": CAPABILITY_UNSUPPORTED,
                    "paths": [f"plan.resources[{idx}]"],
                    "problem": (
                        f"Resource {planned_id!r} ({matched.get('path')}) uses format '.{matched.get('format')}' "
                        f"which has no verified safe reader ({matched.get('unsupported_reason')}). "
                        "This is an engineering capability gap (UNSUPPORTED), NOT scientific not_testable."
                    ),
                    "fix": "Convert or mount data in a supported safe format (csv/tsv/npz/npy/h5/json) or add a verified format reader.",
                })
            elif matched.get("reader_status") == "UNKNOWN":
                probe_required.append({
                    "target": f"resource:{planned_id}",
                    "path": matched.get("path"),
                    "reason": matched.get("inspection_status") or "uninspected",
                })
                bound_resources.append({
                    "planned_id": planned_id,
                    "catalog_id": matched["id"],
                    "asset": matched.get("asset"),
                    "path": matched.get("path"),
                    "format": matched.get("format"),
                    "state": CAPABILITY_UNKNOWN,
                    "file_sha256": matched.get("file_sha256"),
                })
                blocking_issues.append({
                    "code": "CAPABILITY_UNKNOWN_PROBE_REQUIRED",
                    "state": CAPABILITY_UNKNOWN,
                    "paths": [f"plan.resources[{idx}]"],
                    "problem": f"Resource {planned_id!r} ({matched.get('path')}) was not fully inspected during discovery.",
                    "fix": "Use bounded read-only probing to verify columns/schema before locking.",
                })
            else:
                bound_available_ids.add(planned_id)
                bound_resources.append({
                    "planned_id": planned_id,
                    "catalog_id": matched["id"],
                    "asset": matched.get("asset"),
                    "path": matched.get("path"),
                    "format": matched.get("format"),
                    "modality": matched.get("modality"),
                    "state": CAPABILITY_AVAILABLE,
                    "file_sha256": matched.get("file_sha256"),
                })

        # Verify analyses[*].inputs refer only to bound resources or declared upstream outputs.
        known_inputs = bound_available_ids | {r["planned_id"] for r in bound_resources} | declared_outputs
        for aidx, analysis in enumerate(plan.get("analyses") or []):
            if not isinstance(analysis, Mapping):
                continue
            for inp in analysis.get("inputs") or []:
                if isinstance(inp, str) and inp.strip() and inp.strip() not in known_inputs:
                    blocking_issues.append({
                        "code": "UNBOUND_ANALYSIS_INPUT",
                        "state": CAPABILITY_UNKNOWN if has_uninspected else CAPABILITY_UNAVAILABLE,
                        "paths": [f"plan.analyses[{aidx}]", "plan.resources"],
                        "problem": (
                            f"Analysis {analysis.get('id')!r} references input {inp!r}, which is neither a "
                            "bound logical resource nor an output of another declared step."
                        ),
                        "fix": "Reference a verified resource ID from plan.resources or an upstream analysis output ID.",
                    })

    # Recursive classifier for any capability ID with cycle guard.
    capability_matrix: dict[str, dict[str, Any]] = {}

    def _classify_capability(cap_id: str, visiting: frozenset[str] = frozenset()) -> dict[str, Any]:
        if cap_id in capability_matrix:
            return capability_matrix[cap_id]
        if cap_id in visiting:
            return {
                "capability": cap_id,
                "state": CAPABILITY_UNAVAILABLE,
                "evidence": ["cyclic_derivation_reference"],
                "resources": [],
            }
        next_visiting = visiting | {cap_id}

        # 1) Pure simulation model capability
        if cap_id == "simulation_model" and is_simulation:
            res = {
                "capability": cap_id,
                "state": CAPABILITY_AVAILABLE,
                "evidence": ["plan.design.type=simulation"],
                "resources": [],
            }
            capability_matrix[cap_id] = res
            return res

        # 2) Direct catalog capability hit
        direct = cat_caps.get(cap_id)
        if isinstance(direct, Mapping):
            st = str(direct.get("status") or "")
            if st == CAPABILITY_AVAILABLE:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_AVAILABLE,
                    "evidence": list(direct.get("evidence") or []),
                    "resources": list(direct.get("resources") or []),
                }
                capability_matrix[cap_id] = res
                return res
            if st == CAPABILITY_UNSUPPORTED:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "evidence": list(direct.get("evidence") or []),
                    "resources": list(direct.get("resources") or []),
                    "reason": "; ".join(str(x) for x in (direct.get("evidence") or [])) or "unsupported_capability",
                }
                capability_matrix[cap_id] = res
                return res
            if st == CAPABILITY_UNKNOWN:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNKNOWN,
                    "evidence": list(direct.get("evidence") or []),
                    "resources": list(direct.get("resources") or []),
                }
                capability_matrix[cap_id] = res
                return res

        # 3) Explicit format:<ext> or resource:<id> unsupported checks
        if cap_id.startswith("format:"):
            fmt = cap_id.partition(":")[2].strip().lower().lstrip(".")
            if fmt and fmt not in _SUPPORTED_READER_FORMATS:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "evidence": [f"unsupported_reader_format:{fmt}"],
                    "resources": [],
                    "reason": f"No verified safe reader in primitives.py for format '.{fmt}'",
                }
                capability_matrix[cap_id] = res
                return res

        if cap_id.startswith("resource:"):
            rid = cap_id.partition(":")[2].strip()
            if rid in unsupported_by_id:
                u = unsupported_by_id[rid]
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "evidence": [str(u.get("reason") or f"unsupported_format:{u.get('format')}")],
                    "resources": [rid],
                    "reason": str(u.get("reason") or f"Unsupported format '.{u.get('format')}'"),
                }
                capability_matrix[cap_id] = res
                return res
            if rid in bound_available_ids:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_AVAILABLE,
                    "evidence": [f"bound_resource:{rid}"],
                    "resources": [rid],
                }
                capability_matrix[cap_id] = res
                return res

        if cap_id == "pretrained_brain_encoder" and "brain" not in mounted_assets:
            res = {
                "capability": cap_id,
                "state": CAPABILITY_UNSUPPORTED,
                "evidence": ["brain_encoder_asset_not_mounted"],
                "resources": [],
                "reason": "Pretrained brain encoder runtime/asset ('brain') is not mounted.",
            }
            capability_matrix[cap_id] = res
            return res

        if cap_id in unsupported_by_hint:
            us = unsupported_by_hint[cap_id]
            res = {
                "capability": cap_id,
                "state": CAPABILITY_UNSUPPORTED,
                "evidence": [f"{u.get('reason')} ({u.get('path')})" for u in us],
                "resources": [str(u.get("id")) for u in us if u.get("id")],
                "reason": "; ".join(str(u.get("reason") or "") for u in us),
            }
            capability_matrix[cap_id] = res
            return res

        # 4) DERIVABLE via standard scientific derivation recipes
        recipes = STANDARD_DERIVATION_RULES.get(cap_id)
        if recipes:
            saw_unsupported: list[dict[str, Any]] = []
            saw_unknown: list[dict[str, Any]] = []
            for recipe in recipes:
                prereq_results = [_classify_capability(p, next_visiting) for p in recipe]
                if all(r["state"] in {CAPABILITY_AVAILABLE, CAPABILITY_DERIVABLE} for r in prereq_results):
                    declared_steps = derivers_by_cap.get(cap_id) or []
                    res = {
                        "capability": cap_id,
                        "state": CAPABILITY_DERIVABLE,
                        "derived_from": list(recipe),
                        "derivation_declared": bool(declared_steps),
                        "declared_steps": [s["id"] for s in declared_steps],
                        "evidence": [
                            f"derivable_from:[{','.join(recipe)}]",
                            *(
                                [f"declared_by:{s['source']}:{s['id']}" for s in declared_steps]
                                if declared_steps
                                else ["missing_declared_derivation_step"]
                            ),
                        ],
                        "resources": sorted({r_id for pr in prereq_results for r_id in pr.get("resources") or []}),
                    }
                    capability_matrix[cap_id] = res
                    return res
                for pr in prereq_results:
                    if pr["state"] == CAPABILITY_UNSUPPORTED:
                        saw_unsupported.append(pr)
                    elif pr["state"] == CAPABILITY_UNKNOWN:
                        saw_unknown.append(pr)
            if saw_unsupported:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "evidence": [
                        f"prerequisite_unsupported:{pr['capability']}:{';'.join(pr.get('evidence') or [])}"
                        for pr in saw_unsupported
                    ],
                    "resources": sorted({r_id for pr in saw_unsupported for r_id in pr.get("resources") or []}),
                    "reason": f"Prerequisite capability {[pr['capability'] for pr in saw_unsupported]} is UNSUPPORTED",
                }
                capability_matrix[cap_id] = res
                return res
            if saw_unknown:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNKNOWN,
                    "evidence": [f"prerequisite_unknown:{pr['capability']}" for pr in saw_unknown],
                    "resources": [],
                }
                capability_matrix[cap_id] = res
                return res

        # 5) DERIVABLE via explicit plan.analyses / plan.preprocessing declaration whose inputs are AVAILABLE
        #    (recursively propagates UNSUPPORTED across multi-hop derivations so UNSUPPORTED can never
        #    downgrade into UNAVAILABLE / not_testable).
        declared_steps = derivers_by_cap.get(cap_id) or []
        if declared_steps:
            available_caps = {
                ck for ck, cv in cat_caps.items()
                if isinstance(cv, Mapping) and cv.get("status") == CAPABILITY_AVAILABLE
            }
            saw_step_unsupported: list[dict[str, Any]] = []
            saw_step_unknown: list[dict[str, Any]] = []
            for step in declared_steps:
                step_inputs = step.get("inputs") or []
                if not step_inputs:
                    continue
                input_states: list[tuple[str, dict[str, Any]]] = []
                for inp in step_inputs:
                    if inp in bound_available_ids or inp in available_caps:
                        input_states.append((inp, {"state": CAPABILITY_AVAILABLE, "resources": [inp] if inp in bound_available_ids else []}))
                    elif inp in unsupported_by_id or (
                        isinstance(cat_caps.get(inp), Mapping) and cat_caps[inp].get("status") == CAPABILITY_UNSUPPORTED
                    ):
                        input_states.append((inp, {"state": CAPABILITY_UNSUPPORTED, "resources": [inp] if inp in unsupported_by_id else []}))
                    else:
                        input_states.append((inp, _classify_capability(inp, next_visiting)))
                if all(st["state"] in {CAPABILITY_AVAILABLE, CAPABILITY_DERIVABLE} for _, st in input_states):
                    res = {
                        "capability": cap_id,
                        "state": CAPABILITY_DERIVABLE,
                        "derived_from": list(step_inputs),
                        "derivation_declared": True,
                        "declared_steps": [step["id"]],
                        "evidence": [f"declared_by:{step['source']}:{step['id']} from {step_inputs}"],
                        "resources": sorted({r_id for _, st in input_states for r_id in (st.get("resources") or [])}),
                    }
                    capability_matrix[cap_id] = res
                    return res
                for inp, st in input_states:
                    if st["state"] == CAPABILITY_UNSUPPORTED:
                        saw_step_unsupported.append({"step": step["id"], "input": inp, "detail": st})
                    elif st["state"] == CAPABILITY_UNKNOWN:
                        saw_step_unknown.append({"step": step["id"], "input": inp, "detail": st})
            if saw_step_unsupported:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "evidence": [
                        f"step_input_unsupported:{item['step']}:{item['input']}" for item in saw_step_unsupported
                    ],
                    "resources": sorted({
                        r_id for item in saw_step_unsupported for r_id in (item["detail"].get("resources") or [])
                    }),
                    "reason": (
                        f"Declared derivation step depends on UNSUPPORTED input(s): "
                        f"{[item['input'] for item in saw_step_unsupported]}"
                    ),
                }
                capability_matrix[cap_id] = res
                return res
            if saw_step_unknown:
                res = {
                    "capability": cap_id,
                    "state": CAPABILITY_UNKNOWN,
                    "evidence": [f"step_input_unknown:{item['step']}:{item['input']}" for item in saw_step_unknown],
                    "resources": [],
                }
                capability_matrix[cap_id] = res
                return res

        # 6) UNKNOWN if authorized files were skipped/truncated during discovery
        if has_uninspected:
            res = {
                "capability": cap_id,
                "state": CAPABILITY_UNKNOWN,
                "evidence": [
                    f"uninspected_file:{u.get('asset')}/{u.get('path')}: {u.get('reason')}"
                    for u in uninspected_files[:4]
                ],
                "resources": [],
            }
            capability_matrix[cap_id] = res
            return res

        # 7) Otherwise confirmed UNAVAILABLE in fully inspected mounted data
        res = {
            "capability": cap_id,
            "state": CAPABILITY_UNAVAILABLE,
            "evidence": ["absent_after_full_authorized_catalog_inspection"],
            "resources": [],
        }
        capability_matrix[cap_id] = res
        return res

    # Evaluate every claim's `requires` list.
    claim_feasibility: list[dict[str, Any]] = []
    for idx, claim in enumerate(plan.get("claims") or []):
        if not isinstance(claim, Mapping):
            continue
        cid = str(claim.get("id") or f"claim_{idx}")
        reqs = [str(r).strip() for r in (claim.get("requires") or []) if isinstance(r, str) and r.strip()]
        expected_testability = str(claim.get("expected_testability") or "testable")
        cap_statuses: dict[str, dict[str, Any]] = {}
        states_seen: set[str] = set()

        for cap_id in reqs:
            info = _classify_capability(cap_id)
            cap_statuses[cap_id] = info
            st = info["state"]
            states_seen.add(st)

            if st == CAPABILITY_UNSUPPORTED:
                gap_rec = {
                    "claim_id": cid,
                    "capability": cap_id,
                    "state": CAPABILITY_UNSUPPORTED,
                    "reason": info.get("reason") or "; ".join(info.get("evidence") or []),
                    "resources": info.get("resources") or [],
                }
                engineering_gaps.append(gap_rec)
                if expected_testability == "not_testable":
                    blocking_issues.append({
                        "code": "UNSUPPORTED_NOT_TESTABLE_FORBIDDEN",
                        "state": CAPABILITY_UNSUPPORTED,
                        "claim_id": cid,
                        "capability": cap_id,
                        "paths": [f"plan.claims[{idx}]"],
                        "problem": (
                            f"Claim {cid!r} marks expected_testability='not_testable', but capability "
                            f"{cap_id!r} is UNSUPPORTED (engineering capability gap: {gap_rec['reason']}). "
                            "Engineering gaps MUST NOT be conflated with scientific not_testable."
                        ),
                        "fix": "Resolve the engineering reader/runtime gap or remove not_testable conflation.",
                    })
                else:
                    blocking_issues.append({
                        "code": "ENGINEERING_CAPABILITY_GAP",
                        "state": CAPABILITY_UNSUPPORTED,
                        "claim_id": cid,
                        "capability": cap_id,
                        "paths": [f"plan.claims[{idx}]", "plan.data_access"],
                        "problem": (
                            f"Claim {cid!r} requires capability {cap_id!r}, which is UNSUPPORTED "
                            f"(engineering gap: {gap_rec['reason']}). Do NOT mark this claim as not_testable."
                        ),
                        "fix": "Supply data in a supported safe format (csv/tsv/npz/npy/h5/json) or add a verified reader/runtime.",
                    })

            elif st == CAPABILITY_DERIVABLE and not info.get("derivation_declared"):
                blocking_issues.append({
                    "code": "MISSING_DERIVATION_SPEC",
                    "state": CAPABILITY_DERIVABLE,
                    "claim_id": cid,
                    "capability": cap_id,
                    "paths": ["plan.analyses", "plan.preprocessing", f"plan.claims[{idx}]"],
                    "problem": (
                        f"Claim {cid!r} requires DERIVABLE capability {cap_id!r} "
                        f"(from {info.get('derived_from')}), but no step in plan.analyses or "
                        "plan.preprocessing explicitly declares deriving it."
                    ),
                    "fix": (
                        f"Add an analysis or preprocessing step declaring '{cap_id}' in its "
                        "'derives' or 'outputs' list."
                    ),
                })

            elif st == CAPABILITY_UNKNOWN:
                probe_required.append({
                    "claim_id": cid,
                    "capability": cap_id,
                    "state": CAPABILITY_UNKNOWN,
                    "evidence": info.get("evidence") or [],
                })
                blocking_issues.append({
                    "code": "CAPABILITY_UNKNOWN_PROBE_REQUIRED",
                    "state": CAPABILITY_UNKNOWN,
                    "claim_id": cid,
                    "capability": cap_id,
                    "paths": [f"plan.claims[{idx}]", "plan.data_access"],
                    "problem": (
                        f"Claim {cid!r} requires capability {cap_id!r}, whose availability is UNKNOWN "
                        "because authorized files were truncated or exceeded initial discovery limits."
                    ),
                    "fix": "Run targeted read-only schema probing (inspect_schema/probe_input_schema) before locking.",
                })

            elif st == CAPABILITY_UNAVAILABLE:
                tr_entry = {
                    "claim_id": cid,
                    "capability": cap_id,
                    "state": CAPABILITY_UNAVAILABLE,
                    "expected_testability": expected_testability,
                    "evidence": info.get("evidence") or [],
                }
                testability_review_required.append(tr_entry)
                if expected_testability != "not_testable":
                    blocking_issues.append({
                        "code": "CAPABILITY_UNAVAILABLE",
                        "state": CAPABILITY_UNAVAILABLE,
                        "claim_id": cid,
                        "capability": cap_id,
                        "paths": [f"plan.claims[{idx}]", "plan.data_access"],
                        "problem": (
                            f"Claim {cid!r} requires scientific capability {cap_id!r}, which is UNAVAILABLE "
                            "(confirmed absent across all inspected authorized assets)."
                        ),
                        "fix": (
                            "Expose the required data in plan.data_access if present, or route this claim "
                            "into testability review by setting expected_testability='not_testable' and "
                            "documenting the objective absence boundary in prediction and undisclosed_assumptions."
                        ),
                    })

        # Guard: cannot set expected_testability='not_testable' when ALL required capabilities are satisfied!
        if reqs and expected_testability == "not_testable":
            all_satisfied = all(
                cap_statuses[c]["state"] == CAPABILITY_AVAILABLE
                or (
                    cap_statuses[c]["state"] == CAPABILITY_DERIVABLE
                    and cap_statuses[c].get("derivation_declared")
                )
                for c in reqs
            )
            if all_satisfied:
                blocking_issues.append({
                    "code": "UNNECESSARY_NOT_TESTABLE",
                    "state": CAPABILITY_AVAILABLE,
                    "claim_id": cid,
                    "paths": [f"plan.claims[{idx}]"],
                    "problem": (
                        f"Claim {cid!r} sets expected_testability='not_testable', but every required "
                        f"capability {reqs} is verified AVAILABLE/DERIVABLE in the catalog."
                    ),
                    "fix": "Set expected_testability='testable' (or omit it) and evaluate the claim.",
                })

        if CAPABILITY_UNSUPPORTED in states_seen:
            overall = CAPABILITY_UNSUPPORTED
        elif CAPABILITY_UNKNOWN in states_seen:
            overall = CAPABILITY_UNKNOWN
        elif CAPABILITY_UNAVAILABLE in states_seen:
            overall = CAPABILITY_UNAVAILABLE
        elif CAPABILITY_DERIVABLE in states_seen:
            overall = CAPABILITY_DERIVABLE
        else:
            overall = CAPABILITY_AVAILABLE

        claim_feasibility.append({
            "claim_id": cid,
            "expected_testability": expected_testability,
            "overall_state": overall,
            "requires": {c: cap_statuses[c]["state"] for c in reqs},
            "evidence_expected": list(claim.get("evidence") or []),
        })

    state_counts = {st: 0 for st in CAPABILITY_STATES}
    for entry in capability_matrix.values():
        st = entry.get("state")
        if st in state_counts:
            state_counts[st] += 1

    return {
        "bound_resources": bound_resources,
        "missing_resources": missing_resources,
        "capability_matrix": capability_matrix,
        "claim_feasibility": claim_feasibility,
        "state_counts": state_counts,
        "blocking_issues": blocking_issues,
        "engineering_gaps": engineering_gaps,
        "testability_review_required": testability_review_required,
        "probe_required": probe_required,
        "feasible": len(blocking_issues) == 0,
    }


def bind_plan_to_catalog(
    plan: Mapping[str, Any],
    catalog: Mapping[str, Any],
    *,
    run_root: Path | str | None = None,
) -> dict[str, Any]:
    """Bind an ExperimentPlan (v1 or v2) to a discovered catalog and return a hash-bound contract."""
    del run_root
    plan_ver = get_plan_version(plan)
    feas = evaluate_five_state_feasibility(plan, catalog)

    blocking = list(feas["blocking_issues"])
    decl_specs: list[dict[str, Any]] = []
    if plan.get("declarative_checks") is not None:
        try:
            decl_specs = validate_declarative_checks_spec(plan)
        except DeclarativeCheckError as exc:
            blocking.append({
                "code": "INVALID_DECLARATIVE_SPEC",
                "state": CAPABILITY_UNAVAILABLE,
                "paths": ["plan.declarative_checks"],
                "problem": str(exc),
                "fix": "Rewrite plan.declarative_checks to satisfy the supported rule schema.",
            })

    contract_body: dict[str, Any] = {
        "version": 2,
        "plan_version": plan_ver,
        "catalog_sha256": catalog.get("catalog_sha256"),
        "plan_sha256": canonical_sha256(plan),
        "experimental_units": plan.get("experimental_units") if plan_ver == 2 else None,
        "design": plan.get("design") if plan_ver == 2 else None,
        "bound_resources": feas["bound_resources"],
        "missing_resources": feas["missing_resources"],
        "capability_matrix": feas["capability_matrix"],
        "claim_feasibility": feas["claim_feasibility"],
        "state_counts": feas["state_counts"],
        "blocking_issues": blocking,
        "engineering_gaps": feas["engineering_gaps"],
        "testability_review_required": feas["testability_review_required"],
        "probe_required": feas["probe_required"],
        "declarative_checks": decl_specs,
        "result_specs": list(plan.get("result_specs") or []),
        "feasible": len(blocking) == 0,
    }
    contract_body["contract_sha256"] = canonical_sha256(contract_body)
    return contract_body
