# Cutivanta AI | research prototype

Cutivanta AI is a student-built research prototype for skin-lesion and skin-condition analysis. It is not a clinical diagnostic product. The current local work is an Azure-first rebuild around an earlier training engine.

The rebuild's goals include reproducible training artifacts, dataset provenance and evaluation beyond aggregate accuracy. Dataset readiness is still pending, and this portfolio does not claim clinical readiness or model performance.

The included training bridge is a non-standalone code excerpt: it configures paths and settings for the earlier trainer and packages training artifacts. The legacy trainer, other modules, datasets and model weights are not included, so this is not a runnable model.

The local rebuild includes Codex-assisted code. The contribution breakdown should be reviewed before external sharing.

[View the training bridge](train_legacy_baseline.py)
