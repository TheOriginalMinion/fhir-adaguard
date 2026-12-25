# FHIR-AdaGuard: Dual-Process Epistemic Abstention & Interoperability Auditing for HL7 FHIR R4 Clinical Summarization

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**`FHIR-AdaGuard`** is a lightweight, open-source Python framework that mitigates silent clinical hallucinations when cloud-based Large Language Models (LLMs) summarize fragmented HL7 FHIR R4 patient bundles.

Built directly on the **`AdaRoute`** threshold-calibrated decision-entropy framework ([Amanna, 2026 — Zenodo DOI `10.5281/zenodo.24781759`](https://doi.org/10.5281/zenodo.24781759); [Research Square `10.21203/rs.3.rs-12143665/v1`](https://doi.org/10.21203/rs.3.rs-12143665/v1)), `FHIR-AdaGuard` couples a deterministic `<1 ms` HL7 FHIR R4 symbolic completeness & provenance scorer (**System 1**) with a three-way clinical workflow gate (`AUTO_PASS`, `ROUTE_SYSTEM2_VERIFY`, `DETERMINISTIC_ABSTAIN`) and a programmatic silent-hallucination auditor.

## Installation

```bash
pip install -e ".[test]"
```

## Quickstart

```python
from fhir_adaguard import (
    FHIRCompletenessScorer,
    FHIRAdaGuardRouter,
    FaultRegime,
    inject_fhir_fault,
)

# 1. Score a live or Synthea HL7 FHIR R4 Bundle in <1 ms
scorer = FHIRCompletenessScorer()
p_cov, profile = scorer.score_bundle(fhir_bundle)

# 2. Dispatch via AdaRoute threshold-calibrated epistemic gate
router = FHIRAdaGuardRouter(tau_star=0.72, scale=0.60)
decision = router.route(p_cov, profile)
print(decision.action, decision.safety_banners)
```

## Running Tests

```bash
pytest -v
```

## Citation

If you use `FHIR-AdaGuard` in your research or healthcare cloud pipelines, please cite this repository and the foundational `AdaRoute` work:

- Amanna, A. (2026). *AdaRoute: Threshold-Calibrated Decision-Entropy Routing and Bayesian Virtual Evidence Pooling for Hybrid Neuro-Symbolic Inference* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24781759
- Amanna, A. (2026). *Bridging the Semantic and Epistemic Gaps in Sepsis Risk Stratification: An AdaRoute Uncertainty-Routed Neuro-Symbolic Dynamic Bayesian Network with Test-Time Deliberation on MIMIC-IV v3.1*. Research Square. https://doi.org/10.21203/rs.3.rs-12143665/v1
