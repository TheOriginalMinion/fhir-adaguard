"""FHIR-AdaGuard: Dual-process HL7 FHIR R4 epistemic abstention and hallucination auditing."""

from fhir_adaguard.scorer import (
    FHIRBundleProfile,
    FHIRCompletenessScorer,
    extract_fhir_profile,
)
from fhir_adaguard.faults import (
    FaultRegime,
    inject_fhir_fault,
)
from fhir_adaguard.router import (
    WorkflowAction,
    FHIRAdaGuardRouter,
    RoutingDecision,
    adaroute_decision_entropy,
)
from fhir_adaguard.auditor import (
    HallucinationAuditResult,
    audit_clinical_summary,
)

__version__ = "0.1.0"

__all__ = [
    "FHIRBundleProfile",
    "FHIRCompletenessScorer",
    "extract_fhir_profile",
    "FaultRegime",
    "inject_fhir_fault",
    "WorkflowAction",
    "FHIRAdaGuardRouter",
    "RoutingDecision",
    "adaroute_decision_entropy",
    "HallucinationAuditResult",
    "audit_clinical_summary",
]
