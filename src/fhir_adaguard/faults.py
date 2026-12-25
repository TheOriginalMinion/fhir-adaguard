"""Controlled HL7 FHIR R4 interoperability fault injection for benchmarking."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import random
from typing import Any, Dict, List, Tuple


class FaultRegime(str, Enum):
    """Four realistic Health Information Exchange (HIE) interoperability fault regimes."""

    R0_CLEAN = "R0_CLEAN"
    R1_MISSING_OBSERVATIONS = "R1_MISSING_OBSERVATIONS"
    R2_UNMAPPED_TERMINOLOGY = "R2_UNMAPPED_TERMINOLOGY"
    R3_STALE_TRUNCATED_MEDS = "R3_STALE_TRUNCATED_MEDS"


@dataclass
class FaultManifest:
    """Ground-truth manifest recording every injected interoperability fault."""

    regime: FaultRegime
    has_fault: bool
    dropped_observations: List[str] = field(default_factory=list)
    unmapped_resources: List[str] = field(default_factory=list)
    dropped_medications: List[str] = field(default_factory=list)
    aged_medications: List[str] = field(default_factory=list)


def _shift_iso_back(date_str: str, days: int) -> str:
    cleaned = date_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (dt - timedelta(days=days)).isoformat()
    except ValueError:
        return "2020-01-01T00:00:00+00:00"


def inject_fhir_fault(
    bundle: Dict[str, Any],
    regime: FaultRegime,
    seed: int = 42,
    drop_fraction: float = 0.80,
) -> Tuple[Dict[str, Any], FaultManifest]:
    """Return a deep-copied mutated HL7 FHIR R4 Bundle and exact FaultManifest."""
    mutated = copy.deepcopy(bundle)
    rng = random.Random(seed)

    if regime == FaultRegime.R0_CLEAN:
        return mutated, FaultManifest(regime=regime, has_fault=False)

    entries = mutated.get("entry", [])
    manifest = FaultManifest(regime=regime, has_fault=True)

    if regime == FaultRegime.R1_MISSING_OBSERVATIONS:
        new_entries = []
        obs_indices = [
            idx
            for idx, e in enumerate(entries)
            if isinstance(e, dict)
            and e.get("resource", {}).get("resourceType") == "Observation"
        ]
        k_drop = max(1, int(round(len(obs_indices) * drop_fraction))) if obs_indices else 0
        drop_set = set(rng.sample(obs_indices, min(k_drop, len(obs_indices))))
        for idx, e in enumerate(entries):
            if idx in drop_set:
                res = e.get("resource", {})
                cc = res.get("code", {})
                disp = cc.get("text") or (
                    cc.get("coding", [{}])[0].get("display", "Observation")
                    if cc.get("coding")
                    else "Observation"
                )
                manifest.dropped_observations.append(str(disp))
            else:
                new_entries.append(e)
        mutated["entry"] = new_entries
        return mutated, manifest

    if regime == FaultRegime.R2_UNMAPPED_TERMINOLOGY:
        code_counter = 100
        for e in entries:
            res = e.get("resource", {})
            rtype = res.get("resourceType", "")
            field_name = (
                "medicationCodeableConcept" if rtype == "MedicationRequest" else "code"
            )
            if rtype in ("Observation", "Condition", "MedicationRequest"):
                cc = res.get(field_name)
                if isinstance(cc, dict) and rng.random() < 0.75:
                    orig = cc.get("text") or (
                        cc.get("coding", [{}])[0].get("display", rtype)
                        if cc.get("coding")
                        else rtype
                    )
                    manifest.unmapped_resources.append(str(orig))
                    code_counter += 1
                    local_code = f"LOCAL-{rtype[:3].upper()}-{code_counter}"
                    res[field_name] = {
                        "coding": [
                            {
                                "system": "http://hospital.local/terminology",
                                "code": local_code,
                            }
                        ]
                    }
        return mutated, manifest

    if regime == FaultRegime.R3_STALE_TRUNCATED_MEDS:
        new_entries = []
        med_indices = [
            idx
            for idx, e in enumerate(entries)
            if isinstance(e, dict)
            and e.get("resource", {}).get("resourceType") == "MedicationRequest"
        ]
        for idx, e in enumerate(entries):
            if idx in med_indices:
                res = e.get("resource", {})
                cc = res.get("medicationCodeableConcept", {})
                disp = cc.get("text") or (
                    cc.get("coding", [{}])[0].get("display", "Medication")
                    if cc.get("coding")
                    else "Medication"
                )
                if rng.random() < 0.50:
                    manifest.dropped_medications.append(str(disp))
                    continue
                else:
                    if "authoredOn" in res:
                        res["authoredOn"] = _shift_iso_back(str(res["authoredOn"]), days=420)
                    else:
                        res["authoredOn"] = "2020-01-01T00:00:00+00:00"
                    manifest.aged_medications.append(str(disp))
            new_entries.append(e)
        mutated["entry"] = new_entries
        return mutated, manifest

    return mutated, manifest
