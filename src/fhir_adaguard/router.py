"""AdaRoute threshold-calibrated epistemic decision-entropy gate for HL7 FHIR R4 workflows.

Extends the AdaRoute framework (Amanna, 2026; doi:10.5281/zenodo.24781759) to
three-way clinical summarization governance: AUTO_PASS, ROUTE_SYSTEM2_VERIFY,
and DETERMINISTIC_ABSTAIN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Sequence, Union

from fhir_adaguard.scorer import FHIRBundleProfile


class WorkflowAction(str, Enum):
    """Three-way human-in-the-loop clinical summarization workflow actions."""

    AUTO_PASS = "AUTO_PASS"
    ROUTE_SYSTEM2_VERIFY = "ROUTE_SYSTEM2_VERIFY"
    DETERMINISTIC_ABSTAIN = "DETERMINISTIC_ABSTAIN"


def _logit_scalar(x: float) -> float:
    xc = min(1.0 - 1e-6, max(1e-6, float(x)))
    return math.log(xc / (1.0 - xc))


def _expit_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def adaroute_decision_entropy(
    p: Union[float, Sequence[float]],
    tau_star: float = 0.72,
    scale: float = 0.60,
) -> Union[float, List[float]]:
    """Compute AdaRoute threshold-calibrated decision entropy H_{tau*}(p) in [0, 1] bits."""
    tau_logit = _logit_scalar(tau_star)
    inv_s = 1.0 / float(scale)

    def _single(val: float) -> float:
        p_tilde = _expit_scalar((_logit_scalar(val) - tau_logit) * inv_s)
        p_tilde = min(1.0 - 1e-12, max(1e-12, p_tilde))
        h = -(p_tilde * math.log2(p_tilde) + (1.0 - p_tilde) * math.log2(1.0 - p_tilde))
        return min(1.0, max(0.0, h))

    if isinstance(p, (int, float)):
        return _single(float(p))
    return [_single(float(v)) for v in p]


@dataclass
class RoutingDecision:
    """Output of the System 1 FHIR-AdaGuard epistemic gate."""

    action: WorkflowAction
    coverage_score: float
    decision_entropy: float
    safety_banners: List[str] = field(default_factory=list)
    invoke_system2_verifier: bool = False


class FHIRAdaGuardRouter:
    """Dual-process clinical summarization router anchored on FHIR coverage threshold tau*."""

    def __init__(
        self,
        tau_star: float = 0.72,
        scale: float = 0.60,
        entropy_gate: float = 0.45,
        abstain_floor: float = 0.52,
    ) -> None:
        self.tau_star = tau_star
        self.scale = scale
        self.entropy_gate = entropy_gate
        self.abstain_floor = abstain_floor

    def route(
        self,
        coverage_score: float,
        profile: FHIRBundleProfile,
    ) -> RoutingDecision:
        """Dispatch a FHIR R4 bundle across AUTO_PASS, ROUTE_SYSTEM2_VERIFY, or DETERMINISTIC_ABSTAIN."""
        h_val = float(
            adaroute_decision_entropy(
                coverage_score, tau_star=self.tau_star, scale=self.scale
            )
        )
        banners = self._build_safety_banners(profile)

        # Critical interoperability deficit -> deterministic pre-LLM abstention
        if (
            coverage_score < self.abstain_floor
            or "Observations" in profile.missing_domains
            or profile.valid_terminology_ratio < 0.50
        ):
            return RoutingDecision(
                action=WorkflowAction.DETERMINISTIC_ABSTAIN,
                coverage_score=round(coverage_score, 4),
                decision_entropy=round(h_val, 4),
                safety_banners=banners,
                invoke_system2_verifier=False,
            )

        # Boundary ambiguity near tau* -> selective System 2 verification
        if h_val >= self.entropy_gate or len(profile.missing_domains) > 0:
            return RoutingDecision(
                action=WorkflowAction.ROUTE_SYSTEM2_VERIFY,
                coverage_score=round(coverage_score, 4),
                decision_entropy=round(h_val, 4),
                safety_banners=banners,
                invoke_system2_verifier=True,
            )

        # High coverage & low decision entropy -> auto-pass (0 verifier tokens)
        return RoutingDecision(
            action=WorkflowAction.AUTO_PASS,
            coverage_score=round(coverage_score, 4),
            decision_entropy=round(h_val, 4),
            safety_banners=[],
            invoke_system2_verifier=False,
        )

    @staticmethod
    def _build_safety_banners(profile: FHIRBundleProfile) -> List[str]:
        banners: List[str] = []
        if "Observations" in profile.missing_domains or profile.critical_obs_missing:
            missing_str = ", ".join(profile.critical_obs_missing) or "Laboratory/Vital Observations"
            banners.append(
                f"UNVERIFIED OBSERVATIONS: Missing or incomplete FHIR R4 measurements ({missing_str}); clinician chart verification required."
            )
        if "StandardTerminology" in profile.missing_domains:
            banners.append(
                f"TERMINOLOGY GAP: {profile.unmapped_code_count}/{profile.total_coded_resources} FHIR resources use unmapped local codes without standard LOINC/SNOMED/RxNorm mappings."
            )
        if "MedicationRequest" in profile.missing_domains:
            banners.append(
                "UNVERIFIED MEDICATIONS: No MedicationRequest resources present in FHIR bundle; manual medication reconciliation required."
            )
        elif "RecentMedications" in profile.missing_domains:
            banners.append(
                f"STALE MEDICATION LIST: {int(round(profile.stale_med_ratio * 100))}% of MedicationRequest entries exceed 180 days old; confirm active regimen."
            )
        return banners
