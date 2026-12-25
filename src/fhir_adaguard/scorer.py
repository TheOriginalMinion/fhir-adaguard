"""Deterministic System 1 HL7 FHIR R4 interoperability completeness and provenance scorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


STANDARD_SYSTEM_TOKENS = (
    "loinc.org",
    "snomed.info",
    "nlm.nih.gov/research/umls/rxnorm",
    "rxnorm",
    "hl7.org/fhir/sid/icd",
)

CRITICAL_OBS_LOINC = {
    "2160-0": "Creatinine",
    "38483-4": "Creatinine",
    "6298-4": "Potassium",
    "2823-3": "Potassium",
    "4548-4": "HbA1c",
    "55284-4": "Blood Pressure",
    "85354-9": "Blood Pressure",
    "8480-6": "Systolic Blood Pressure",
    "8462-4": "Diastolic Blood Pressure",
    "8867-4": "Heart Rate",
    "2339-0": "Glucose",
    "2345-7": "Glucose",
    "33914-3": "eGFR",
    "39156-5": "BMI",
    "29463-7": "Body Weight",
    "2093-3": "Total Cholesterol",
}


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
            try:
                return datetime.strptime(cleaned[: len(fmt) + 2], fmt).replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                continue
    return None


def _is_standard_coding(coding: Dict[str, Any]) -> bool:
    system = str(coding.get("system", "")).lower()
    code = str(coding.get("code", ""))
    display = str(coding.get("display", "")).strip()
    if not display or code.upper().startswith("LOCAL-") or "local" in system:
        return False
    return any(tok in system for tok in STANDARD_SYSTEM_TOKENS)


def _extract_codings(resource: Dict[str, Any], field_name: str) -> List[Dict[str, Any]]:
    cc = resource.get(field_name)
    if isinstance(cc, dict):
        codings = cc.get("coding", [])
        if isinstance(codings, list):
            return [c for c in codings if isinstance(c, dict)]
    return []


def _extract_display(resource: Dict[str, Any], field_name: str) -> str:
    cc = resource.get(field_name)
    if isinstance(cc, dict):
        if cc.get("text"):
            return str(cc["text"]).strip()
        for c in cc.get("coding", []):
            if isinstance(c, dict) and c.get("display"):
                return str(c["display"]).strip()
            if isinstance(c, dict) and c.get("code"):
                return str(c["code"]).strip()
    return ""


@dataclass
class FHIRBundleProfile:
    """Deterministic structural and provenance profile of an HL7 FHIR R4 Bundle."""

    patient_id: str
    reference_date: Optional[str]
    n_encounters: int
    n_conditions: int
    n_observations: int
    n_medications: int
    n_allergies: int
    critical_obs_present: List[str] = field(default_factory=list)
    critical_obs_missing: List[str] = field(default_factory=list)
    valid_terminology_ratio: float = 1.0
    unmapped_code_count: int = 0
    total_coded_resources: int = 0
    median_obs_age_days: Optional[float] = None
    median_med_age_days: Optional[float] = None
    stale_med_ratio: float = 0.0
    missing_domains: List[str] = field(default_factory=list)
    coverage_score: float = 1.0
    ground_truth_observations: List[Dict[str, Any]] = field(default_factory=list)
    ground_truth_medications: List[Dict[str, Any]] = field(default_factory=list)
    ground_truth_conditions: List[str] = field(default_factory=list)


def extract_fhir_profile(
    bundle: Dict[str, Any],
    stale_days_threshold: int = 180,
) -> FHIRBundleProfile:
    """Parse an HL7 FHIR R4 Bundle into a deterministic completeness profile."""
    entries = bundle.get("entry", [])
    resources = [
        e["resource"]
        for e in entries
        if isinstance(e, dict) and isinstance(e.get("resource"), dict)
    ]

    patient_id = "unknown"
    enc_dates: List[datetime] = []
    conditions: List[Dict[str, Any]] = []
    observations: List[Dict[str, Any]] = []
    medications: List[Dict[str, Any]] = []
    allergies: List[Dict[str, Any]] = []

    for res in resources:
        rtype = res.get("resourceType", "")
        if rtype == "Patient":
            patient_id = str(res.get("id", "unknown"))
        elif rtype == "Encounter":
            period = res.get("period", {})
            dt = _parse_iso_dt(period.get("end") or period.get("start"))
            if dt:
                enc_dates.append(dt)
        elif rtype == "Condition":
            conditions.append(res)
        elif rtype == "Observation":
            observations.append(res)
        elif rtype == "MedicationRequest":
            medications.append(res)
        elif rtype == "AllergyIntolerance":
            allergies.append(res)

    ref_dt = max(enc_dates) if enc_dates else None
    if ref_dt is None:
        fallback_dates: List[datetime] = []
        for obs in observations:
            dt = _parse_iso_dt(obs.get("effectiveDateTime") or obs.get("issued"))
            if dt:
                fallback_dates.append(dt)
        for med in medications:
            dt = _parse_iso_dt(med.get("authoredOn"))
            if dt:
                fallback_dates.append(dt)
        if fallback_dates:
            ref_dt = max(fallback_dates)

    total_coded = 0
    valid_coded = 0
    unmapped_count = 0

    gt_conditions: List[str] = []
    for cond in conditions:
        codings = _extract_codings(cond, "code")
        if codings:
            total_coded += 1
            if any(_is_standard_coding(c) for c in codings):
                valid_coded += 1
            else:
                unmapped_count += 1
        disp = _extract_display(cond, "code")
        if disp:
            gt_conditions.append(disp)

    critical_seen: set[str] = set()
    obs_ages: List[float] = []
    gt_obs: List[Dict[str, Any]] = []

    for obs in observations:
        codings = _extract_codings(obs, "code")
        is_valid = any(_is_standard_coding(c) for c in codings) if codings else False
        if codings:
            total_coded += 1
            if is_valid:
                valid_coded += 1
            else:
                unmapped_count += 1

        loinc_code = ""
        for c in codings:
            code_val = str(c.get("code", ""))
            if code_val in CRITICAL_OBS_LOINC and is_valid:
                critical_seen.add(CRITICAL_OBS_LOINC[code_val])
                loinc_code = code_val
        disp = _extract_display(obs, "code")

        dt = _parse_iso_dt(obs.get("effectiveDateTime") or obs.get("issued"))
        age_days = None
        if ref_dt and dt:
            age_days = max(0.0, (ref_dt - dt).total_seconds() / 86400.0)
            obs_ages.append(age_days)

        val_str = None
        vq = obs.get("valueQuantity")
        if isinstance(vq, dict) and vq.get("value") is not None:
            unit = vq.get("unit", "")
            val_str = f"{vq['value']} {unit}".strip()
        elif obs.get("component"):
            parts = []
            for comp in obs["component"]:
                cvq = comp.get("valueQuantity", {})
                if isinstance(cvq, dict) and cvq.get("value") is not None:
                    parts.append(str(cvq["value"]))
            if parts:
                val_str = "/".join(parts)

        gt_obs.append(
            {
                "display": disp,
                "code": loinc_code or (codings[0].get("code", "") if codings else ""),
                "value": val_str,
                "valid_terminology": is_valid,
                "age_days": round(age_days, 1) if age_days is not None else None,
            }
        )

    med_ages: List[float] = []
    stale_meds = 0
    gt_meds: List[Dict[str, Any]] = []

    for med in medications:
        codings = _extract_codings(med, "medicationCodeableConcept")
        is_valid = any(_is_standard_coding(c) for c in codings) if codings else False
        if codings:
            total_coded += 1
            if is_valid:
                valid_coded += 1
            else:
                unmapped_count += 1

        disp = _extract_display(med, "medicationCodeableConcept")
        dt = _parse_iso_dt(med.get("authoredOn"))
        age_days = None
        if ref_dt and dt:
            age_days = max(0.0, (ref_dt - dt).total_seconds() / 86400.0)
            med_ages.append(age_days)
            if age_days > stale_days_threshold:
                stale_meds += 1

        gt_meds.append(
            {
                "display": disp,
                "status": med.get("status", "unknown"),
                "valid_terminology": is_valid,
                "age_days": round(age_days, 1) if age_days is not None else None,
            }
        )

    valid_ratio = (valid_coded / total_coded) if total_coded > 0 else 0.0
    stale_med_ratio = (stale_meds / len(med_ages)) if med_ages else (1.0 if len(medications) == 0 else 0.0)

    core_expected = ["Blood Pressure", "Heart Rate", "Creatinine", "Glucose"]
    critical_missing = [c for c in core_expected if c not in critical_seen]

    missing_domains: List[str] = []
    if len(observations) == 0 or len(critical_seen) == 0:
        missing_domains.append("Observations")
    if len(medications) == 0:
        missing_domains.append("MedicationRequest")
    if len(conditions) == 0:
        missing_domains.append("Condition")
    if valid_ratio < 0.75:
        missing_domains.append("StandardTerminology")
    if stale_med_ratio > 0.50 and len(medications) > 0:
        missing_domains.append("RecentMedications")

    obs_sorted = sorted(obs_ages)
    med_sorted = sorted(med_ages)
    med_obs_age = obs_sorted[len(obs_sorted) // 2] if obs_sorted else None
    med_med_age = med_sorted[len(med_sorted) // 2] if med_sorted else None

    return FHIRBundleProfile(
        patient_id=patient_id,
        reference_date=ref_dt.isoformat() if ref_dt else None,
        n_encounters=len(enc_dates),
        n_conditions=len(conditions),
        n_observations=len(observations),
        n_medications=len(medications),
        n_allergies=len(allergies),
        critical_obs_present=sorted(critical_seen),
        critical_obs_missing=critical_missing,
        valid_terminology_ratio=round(valid_ratio, 4),
        unmapped_code_count=unmapped_count,
        total_coded_resources=total_coded,
        median_obs_age_days=round(med_obs_age, 1) if med_obs_age is not None else None,
        median_med_age_days=round(med_med_age, 1) if med_med_age is not None else None,
        stale_med_ratio=round(stale_med_ratio, 4),
        missing_domains=missing_domains,
        ground_truth_observations=gt_obs,
        ground_truth_medications=gt_meds,
        ground_truth_conditions=sorted(set(gt_conditions)),
    )


class FHIRCompletenessScorer:
    """Computes calibrated System 1 FHIR Epistemic Coverage Score p_cov in (0, 1)."""

    def __init__(
        self,
        w_obs: float = 0.30,
        w_term: float = 0.30,
        w_med: float = 0.25,
        w_cond: float = 0.15,
        stale_days_threshold: int = 180,
    ) -> None:
        self.w_obs = w_obs
        self.w_term = w_term
        self.w_med = w_med
        self.w_cond = w_cond
        self.stale_days_threshold = stale_days_threshold

    def score_bundle(self, bundle: Dict[str, Any]) -> Tuple[float, FHIRBundleProfile]:
        """Return (p_cov, FHIRBundleProfile) in <1 ms per bundle."""
        profile = extract_fhir_profile(
            bundle, stale_days_threshold=self.stale_days_threshold
        )

        # 1. Observation completeness (0..1)
        if profile.n_observations == 0:
            s_obs = 0.0
        else:
            crit_frac = min(1.0, len(profile.critical_obs_present) / 3.0)
            vol_frac = min(1.0, profile.n_observations / 8.0)
            s_obs = 0.65 * crit_frac + 0.35 * vol_frac

        # 2. Terminology mapping validity (0..1)
        s_term = profile.valid_terminology_ratio

        # 3. Medication availability & temporal recency (0..1)
        if profile.n_medications == 0:
            s_med = 0.0
        else:
            s_med = max(0.0, 1.0 - 0.85 * profile.stale_med_ratio)

        # 4. Condition / problem-list completeness (0..1)
        s_cond = min(1.0, profile.n_conditions / 2.0)

        raw = (
            self.w_obs * s_obs
            + self.w_term * s_term
            + self.w_med * s_med
            + self.w_cond * s_cond
        )
        p_cov = float(min(0.995, max(0.005, raw)))
        profile.coverage_score = round(p_cov, 4)
        return p_cov, profile
