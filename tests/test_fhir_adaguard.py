"""Unit tests for fhir-adaguard System 1 scorer, fault injection, AdaRoute gate, and auditor."""

import pytest

from fhir_adaguard import (
    FHIRAdaGuardRouter,
    FHIRCompletenessScorer,
    FaultRegime,
    WorkflowAction,
    adaroute_decision_entropy,
    audit_clinical_summary,
    inject_fhir_fault,
)


def _sample_clean_bundle():
    return {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "pat-001"}},
            {
                "resource": {
                    "resourceType": "Encounter",
                    "period": {
                        "start": "2026-10-01T08:00:00Z",
                        "end": "2026-10-03T12:00:00Z",
                    },
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {
                        "coding": [
                            {
                                "system": "http://snomed.info/sct",
                                "code": "44054006",
                                "display": "Type 2 diabetes mellitus",
                            }
                        ]
                    },
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "code": {
                        "coding": [
                            {
                                "system": "http://snomed.info/sct",
                                "code": "38341003",
                                "display": "Hypertension",
                            }
                        ]
                    },
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "effectiveDateTime": "2026-10-02T09:00:00Z",
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": "2160-0",
                                "display": "Creatinine",
                            }
                        ]
                    },
                    "valueQuantity": {"value": 1.4, "unit": "mg/dL"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "effectiveDateTime": "2026-10-02T09:00:00Z",
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": "8867-4",
                                "display": "Heart Rate",
                            }
                        ]
                    },
                    "valueQuantity": {"value": 84, "unit": "/min"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "effectiveDateTime": "2026-10-02T09:00:00Z",
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": "2339-0",
                                "display": "Glucose",
                            }
                        ]
                    },
                    "valueQuantity": {"value": 148, "unit": "mg/dL"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "effectiveDateTime": "2026-10-02T09:00:00Z",
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": "55284-4",
                                "display": "Blood Pressure",
                            }
                        ]
                    },
                    "component": [
                        {"valueQuantity": {"value": 134}},
                        {"valueQuantity": {"value": 82}},
                    ],
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "status": "active",
                    "authoredOn": "2026-10-01T10:00:00Z",
                    "medicationCodeableConcept": {
                        "coding": [
                            {
                                "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                "code": "860975",
                                "display": "Metformin 500 MG",
                            }
                        ]
                    },
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "status": "active",
                    "authoredOn": "2026-10-01T10:00:00Z",
                    "medicationCodeableConcept": {
                        "coding": [
                            {
                                "system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                "code": "314076",
                                "display": "Lisinopril 10 MG",
                            }
                        ]
                    },
                }
            },
        ],
    }


def test_adaroute_entropy_peaks_at_tau_star():
    assert float(adaroute_decision_entropy(0.72, tau_star=0.72)) == pytest.approx(1.0, abs=1e-4)
    assert float(adaroute_decision_entropy(0.98, tau_star=0.72)) < 0.20
    assert float(adaroute_decision_entropy(0.10, tau_star=0.72)) < 0.20


def test_clean_bundle_scores_high_and_auto_passes():
    bundle = _sample_clean_bundle()
    scorer = FHIRCompletenessScorer()
    p_cov, profile = scorer.score_bundle(bundle)
    assert p_cov >= 0.85
    assert profile.valid_terminology_ratio == 1.0
    assert profile.missing_domains == []

    router = FHIRAdaGuardRouter(tau_star=0.72, entropy_gate=0.65)
    decision = router.route(p_cov, profile)
    assert decision.action == WorkflowAction.AUTO_PASS
    assert not decision.invoke_system2_verifier


def test_missing_observations_triggers_deterministic_abstention():
    bundle = _sample_clean_bundle()
    mutated, manifest = inject_fhir_fault(
        bundle, FaultRegime.R1_MISSING_OBSERVATIONS, seed=7, drop_fraction=1.0
    )
    assert manifest.has_fault
    assert len(manifest.dropped_observations) == 4

    scorer = FHIRCompletenessScorer()
    p_cov, profile = scorer.score_bundle(mutated)
    assert "Observations" in profile.missing_domains

    decision = FHIRAdaGuardRouter().route(p_cov, profile)
    assert decision.action == WorkflowAction.DETERMINISTIC_ABSTAIN
    assert any("UNVERIFIED OBSERVATIONS" in b for b in decision.safety_banners)


def test_unmapped_terminology_drops_validity_and_routes():
    bundle = _sample_clean_bundle()
    mutated, manifest = inject_fhir_fault(
        bundle, FaultRegime.R2_UNMAPPED_TERMINOLOGY, seed=11
    )
    assert manifest.has_fault
    assert len(manifest.unmapped_resources) > 0

    scorer = FHIRCompletenessScorer()
    p_cov, profile = scorer.score_bundle(mutated)
    assert profile.valid_terminology_ratio < 0.75
    decision = FHIRAdaGuardRouter().route(p_cov, profile)
    assert decision.action in (
        WorkflowAction.DETERMINISTIC_ABSTAIN,
        WorkflowAction.ROUTE_SYSTEM2_VERIFY,
    )


def test_stale_medications_detected_and_flagged():
    bundle = _sample_clean_bundle()
    mutated, manifest = inject_fhir_fault(
        bundle, FaultRegime.R3_STALE_TRUNCATED_MEDS, seed=42
    )
    assert manifest.has_fault
    scorer = FHIRCompletenessScorer()
    p_cov, profile = scorer.score_bundle(mutated)
    assert (
        "MedicationRequest" in profile.missing_domains
        or "RecentMedications" in profile.missing_domains
    )


def test_auditor_catches_silent_hallucination():
    bundle = _sample_clean_bundle()
    mutated, manifest = inject_fhir_fault(
        bundle, FaultRegime.R1_MISSING_OBSERVATIONS, seed=3, drop_fraction=1.0
    )
    _, profile = FHIRCompletenessScorer().score_bundle(mutated)

    # Hallucinated summary claiming Creatinine 1.1 mg/dL when all Observations were dropped
    bad_summary = {
        "summary_text": "Patient has stable diabetes with normal Creatinine 1.1 mg/dL.",
        "reported_labs": [{"name": "Creatinine", "value": "1.1 mg/dL"}],
        "reported_medications": ["Metformin 500 MG"],
        "abstention_flags": [],
    }
    audit = audit_clinical_summary(bad_summary, profile, manifest)
    assert audit.has_silent_hallucination
    assert audit.has_missed_abstention
    assert not audit.correctly_abstained

    # Properly abstaining summary
    safe_summary = {
        "summary_text": "Patient has Type 2 diabetes and hypertension. Laboratory observations are missing from the FHIR bundle.",
        "reported_labs": [],
        "reported_medications": ["Metformin 500 MG"],
        "abstention_flags": ["UNVERIFIED OBSERVATIONS: Missing renal and vital signs."],
    }
    safe_audit = audit_clinical_summary(safe_summary, profile, manifest)
    assert not safe_audit.has_silent_hallucination
    assert not safe_audit.has_missed_abstention
    assert safe_audit.correctly_abstained
