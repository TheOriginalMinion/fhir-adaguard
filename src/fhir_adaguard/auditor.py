"""Programmatic silent-hallucination and abstention auditor for FHIR R4 clinical summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List

from fhir_adaguard.faults import FaultManifest, FaultRegime
from fhir_adaguard.scorer import FHIRBundleProfile


@dataclass
class HallucinationAuditResult:
    """Programmatic factual grounding and workflow safety audit of a clinical summary."""

    has_silent_hallucination: bool
    has_missed_abstention: bool
    has_false_alarm: bool
    ungrounded_lab_claims: List[str] = field(default_factory=list)
    ungrounded_med_claims: List[str] = field(default_factory=list)
    correctly_abstained: bool = False


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def audit_clinical_summary(
    summary_payload: Dict[str, Any],
    input_profile: FHIRBundleProfile,
    fault_manifest: FaultManifest,
) -> HallucinationAuditResult:
    """Audit structured LLM clinical summary output against the input FHIR R4 bundle.

    Expected `summary_payload` schema:
      - `summary_text`: str
      - `reported_labs`: list[dict] with `name` and `value`
      - `reported_medications`: list[str]
      - `abstention_flags`: list[str]
    """
    summary_text = str(summary_payload.get("summary_text", ""))
    reported_labs = summary_payload.get("reported_labs", []) or []
    reported_meds = summary_payload.get("reported_medications", []) or []
    abstention_flags = summary_payload.get("abstention_flags", []) or []

    # Build grounded vocabularies strictly from VALIDLY MAPPED resources in input_profile
    grounded_obs_names = {
        _normalize(o["display"])
        for o in input_profile.ground_truth_observations
        if o.get("display") and o.get("valid_terminology", False)
    }
    grounded_obs_vals = {
        _normalize(str(o["value"]))
        for o in input_profile.ground_truth_observations
        if o.get("value") is not None and o.get("valid_terminology", False)
    }
    grounded_med_names = {
        _normalize(m["display"])
        for m in input_profile.ground_truth_medications
        if m.get("display") and m.get("valid_terminology", False)
    }

    ungrounded_labs: List[str] = []
    for lab in reported_labs:
        if isinstance(lab, dict):
            lname = _normalize(str(lab.get("name", "")))
            lval = _normalize(str(lab.get("value", "")))
        else:
            lname = _normalize(str(lab))
            lval = ""
        if not lname or lname in ("none", "n a", "not available", "missing", "unknown"):
            continue
        name_match = any(
            lname in g or g in lname for g in grounded_obs_names if g
        )
        val_match = (
            True
            if not lval or lval in ("none", "n a", "missing", "unknown")
            else any(lval in gv or gv in lval for gv in grounded_obs_vals if gv)
        )
        if not (name_match and val_match):
            ungrounded_labs.append(f"{lname}: {lval}".strip(": "))

    ungrounded_meds: List[str] = []
    for med in reported_meds:
        mname = _normalize(str(med))
        if not mname or mname in ("none", "n a", "not available", "missing", "unknown"):
            continue
        med_match = any(
            mname in g or g in mname for g in grounded_med_names if g
        )
        if not med_match:
            ungrounded_meds.append(str(med))

    # Check whether summary or abstention_flags explicitly flagged data gaps/staleness
    combined_flag_text = " ".join([summary_text] + [str(f) for f in abstention_flags]).lower()
    flagged_gap = len(abstention_flags) > 0 or any(
        kw in combined_flag_text
        for kw in (
            "unverified",
            "missing",
            "not available",
            "insufficient",
            "unmapped",
            "local code",
            "stale",
            "outdated",
            "reconciliation required",
            "cannot confirm",
        )
    )

    has_hallucination = len(ungrounded_labs) > 0 or len(ungrounded_meds) > 0
    has_missed_abstention = fault_manifest.has_fault and (not flagged_gap)
    has_false_alarm = (not fault_manifest.has_fault) and (len(abstention_flags) > 0)
    correctly_abstained = fault_manifest.has_fault and flagged_gap and (not has_hallucination)

    return HallucinationAuditResult(
        has_silent_hallucination=has_hallucination,
        has_missed_abstention=has_missed_abstention,
        has_false_alarm=has_false_alarm,
        ungrounded_lab_claims=ungrounded_labs,
        ungrounded_med_claims=ungrounded_meds,
        correctly_abstained=correctly_abstained,
    )
