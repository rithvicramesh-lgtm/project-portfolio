# Cutivanta AI

Cutivanta AI is a student-led research project exploring skin-lesion image classification. One challenge in moving from notebooks to Azure ML is preserving a training run after the session ends. Can someone recover the model, check the files and reproduce the recorded score?

**The offline demo tests that recovery process using synthetic images.** It trains a small logistic regression classifier to distinguish horizontal and vertical bars. The full skin-lesion trainer, medical datasets and research model weights remain outside this repository. The demo measures performance only on generated shapes and has no diagnostic use.

## Run the demo

From the repository root, use Python 3.10 or newer. No packages, cloud account, GPU or data downloads are required.

```sh
cd cutivanta-ai
python train_legacy_baseline.py --demo
```

The script prints the training loss and validation accuracy for eight epochs, then verifies both file hashes and checks that the restored model reproduces the validation score. It prints the ZIP and manifest paths in a fresh temporary directory. To keep the files, add `--output-root demo-output` and choose a new or empty folder for each run.

## What to inspect

1. [The demo trainer](demo_trainer.py) generates 128 training images and 32 separate validation images with fixed random seeds. Each grayscale image is 16 × 16 pixels. The bar position, brightness and background noise vary.
2. [The training bridge](train_legacy_baseline.py) saves the latest checkpoint and its metrics together after each epoch. It uses the same checkpoint hook for the demo and the separate research trainer.
3. [The artifact packager](survival_bundle.py) writes a final ZIP containing `checkpoints/demo_model.json`, `logs/demo_metrics.csv` and a manifest with file sizes and SHA-256 hashes. The demo reads the model back from this ZIP to check recovery.

Run the [automated tests](test_demo.py) from this folder with `python -m unittest -v test_demo`.

## Research scope

The broader rebuild focuses on dataset provenance, calibration and per-class evaluation. Dataset review is ongoing. Codex assisted with the rebuild and this demo.
