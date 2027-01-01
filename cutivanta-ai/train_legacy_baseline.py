"""Azure ML bridge for the Cutivanta AI baseline trainer.

This module keeps the Azure-facing project as Cutivanta AI while allowing the
previous training engine to run during the rebuild. The bridge configures data
paths, output paths, short-run settings, and persistent artifact bundling.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from cutivanta_ai.artifacts.survival_bundle import write_survival_bundle


EXPECTED_DATASET_FOLDERS = [
    "HAM10000",
    "ISIC_2019",
    "PAD-UFES-20",
    "DDI",
]

VERIFIED_LEGACY_SOURCES = {
    "ham10000",
    "isic_2019",
    "pad_ufes_20",
}


LOG_PATH_OVERRIDES = {
    "HARD_EXAMPLE_REGISTRY_CSV": "logs/hard_examples_registry.csv",
    "AUDIT_TRAIL_CSV": "logs/audit_trail.csv",
    "REVIEW_QUEUE_CSV": "logs/review_queue.csv",
    "ERROR_TAXONOMY_CSV": "logs/error_taxonomy.csv",
    "PER_CLASS_CALIBRATION_CSV": "logs/per_class_calibration.csv",
    "DECISION_CURVE_CSV": "logs/decision_curve.csv",
    "LEAKAGE_REPORT_CSV": "logs/leakage_report.csv",
    "PROVENANCE_MANIFEST_CSV": "logs/provenance_manifest.csv",
    "ACCEPTANCE_GATES_CSV": "logs/acceptance_gates.csv",
    "REPORTING_CHECKLIST_PATH": "logs/clear_stard_ai_checklist.md",
    "BOOTSTRAP_CI_CSV": "logs/bootstrap_confidence_intervals.csv",
    "ARTIFACT_REPORT_CSV": "logs/artifact_shortcut_report.csv",
    "CAPTURE_PACKET_CSV": "logs/clinical_capture_packets.csv",
    "OPERATING_POINT_REGISTRY_JSON": "logs/operating_point_registry.json",
    "PROSPECTIVE_SHADOW_MODE_CSV": "logs/prospective_shadow_mode_template.csv",
    "DRIFT_BASELINE_JSON": "logs/drift_baseline.json",
    "SECURITY_REPRO_BUNDLE_JSON": "logs/security_reproducibility_bundle.json",
    "RISK_REGISTER_CSV": "logs/risk_register_fmea.csv",
    "CLINICIAN_FEEDBACK_QUARANTINE_CSV": "logs/clinician_feedback_quarantine.csv",
    "CLINICIAN_FEEDBACK_AUDIT_CSV": "logs/clinician_feedback_integrity_audit.csv",
    "MODEL_CARD_PATH": "logs/model_card.md",
    "PROSPECTIVE_VALIDATION_PLAN_PATH": "logs/prospective_validation_plan.md",
    "HUMAN_AI_TEAM_TEST_PLAN_PATH": "logs/human_ai_team_test_plan.md",
}


CHECKPOINT_PATH_OVERRIDES = {
    "CALIBRATION_SAVE_PATH": "checkpoints/calibration.json",
    "CONFORMAL_SAVE_PATH": "checkpoints/conformal.json",
}


def bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def load_legacy_trainer(path: Path) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"Legacy trainer not found: {path}")
    spec = importlib.util.spec_from_file_location("cutivanta_legacy_trainer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load legacy trainer from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve_data_root(data_root: Path) -> Path:
    data_root = data_root.resolve()
    if all((data_root / folder).exists() for folder in EXPECTED_DATASET_FOLDERS):
        return data_root

    children = [path for path in data_root.iterdir() if path.is_dir()] if data_root.exists() else []
    for child in children:
        if all((child / folder).exists() for folder in EXPECTED_DATASET_FOLDERS):
            return child

    expected = ", ".join(EXPECTED_DATASET_FOLDERS)
    raise FileNotFoundError(f"Could not find Cutivanta dataset root under {data_root}. Expected folders: {expected}")


def set_if_present(module: ModuleType, name: str, value: Any) -> None:
    if hasattr(module, name):
        setattr(module, name, value)


def configure_trainer(module: ModuleType, args: argparse.Namespace) -> Path:
    data_root = resolve_data_root(args.data_root)
    output_root = args.output_root.resolve()
    checkpoint_dir = output_root / "checkpoints"
    log_dir = output_root / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    module.DATA_ROOT = str(data_root / "HAM10000")
    module.MODEL_SAVE_PATH = str(checkpoint_dir)
    module.LOG_DIR = str(log_dir)

    for name, relative_path in LOG_PATH_OVERRIDES.items():
        set_if_present(module, name, str(output_root / relative_path))
    for name, relative_path in CHECKPOINT_PATH_OVERRIDES.items():
        set_if_present(module, name, str(output_root / relative_path))

    module.DATASET_SOURCE_ROOTS.update(
        {
            "pad_ufes_20": str(data_root / "PAD-UFES-20"),
            "ddi": str(data_root / "DDI"),
            "isic_2019": str(data_root / "ISIC_2019"),
            "ham10000": str(data_root / "HAM10000"),
        }
    )
    for source in module.MULTI_DATASET_SOURCES:
        source_name = str(source.get("name", source.get("kind", "")))
        if source_name in module.DATASET_SOURCE_ROOTS:
            source["root"] = module.DATASET_SOURCE_ROOTS[source_name]
        source["enabled"] = source_name in VERIFIED_LEGACY_SOURCES

    module.EXTERNAL_DATA_ROOTS = [str(data_root / "DDI")]

    module.EPOCHS = args.epochs
    module.BATCH_SIZE = args.batch_size
    module.NUM_WORKERS = args.num_workers
    module.IMAGE_SIZE = args.image_size
    module.DETAIL_IMAGE_SIZE = args.detail_image_size
    module.ENABLE_COT_GROUNDING = args.enable_cot_grounding
    module.BIOMEDCLIP_TEXT_DEVICE = args.biomedclip_text_device
    module.ENABLE_LATEST_CHECKPOINT = True
    module.ENABLE_CHECKPOINT_ARTIFACT_BACKUP = True
    module.CHECKPOINT_ARTIFACT_BACKUP_PREFIX = "cutivanta"
    module.CHECKPOINT_ARTIFACT_BACKUP_DIR = str(output_root / "survival_bundles" / "checkpoint_backups")
    module.CHECKPOINT_ARTIFACT_ZIP_LATEST = True
    module.RESUME_SEARCH_ROOTS = [str(root) for root in args.resume_search_roots]

    if args.enable_fast_mode:
        module.ENABLE_LEAKAGE_SCANNER = False
        module.ENABLE_LEAKAGE_SCANNER_V2 = False
        module.ENABLE_PROVENANCE_MANIFEST = False
        module.ENABLE_CLINICAL_CAPTURE_PACKET = False
        module.ENABLE_ARTIFACT_SHORTCUT_SCANNER = False
        module.ENABLE_BOOTSTRAP_CONFIDENCE_INTERVALS = False

    return output_root


def install_survival_hook(module: ModuleType, output_root: Path) -> None:
    original_save = module.save_checkpoint_payload_atomic

    def save_and_bundle(payload: dict[str, Any], path: Path, logger: Any) -> str:
        digest = original_save(payload, path, logger)
        try:
            checkpoint_name = Path(path).stem
            result = write_survival_bundle(
                output_root=output_root,
                bundle_dir=output_root / "survival_bundles",
                bundle_name=f"cutivanta_{checkpoint_name}_artifacts.zip",
                extra_manifest={
                    "trigger": "checkpoint_save",
                    "checkpoint_path": str(path),
                    "checkpoint_sha256": digest,
                },
            )
            logger.info(
                "[CutivantaArtifacts] Bundle written: %s files=%d size=%.2fMB",
                result.bundle_path,
                result.file_count,
                result.size_mb,
            )
        except Exception as exc:
            logger.warning("[CutivantaArtifacts] Bundle creation skipped: %s", exc)
        return digest

    module.save_checkpoint_payload_atomic = save_and_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cutivanta AI baseline training on Azure ML.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--legacy-trainer", type=Path, default=Path("legacy/training/cutivanta_legacy_trainer.py"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--detail-image-size", type=int, default=256)
    parser.add_argument("--enable-cot-grounding", type=bool_arg, default=True)
    parser.add_argument("--enable-fast-mode", type=bool_arg, default=False)
    parser.add_argument("--biomedclip-text-device", default="cpu")
    parser.add_argument("--resume-search-roots", type=Path, nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("CUTIVANTA_AI_RESEARCH_ONLY", "true")
    os.environ.setdefault("CUTIVANTA_AI_CLINICIAN_REVIEW_REQUIRED", "true")

    trainer = load_legacy_trainer(args.legacy_trainer)
    output_root = configure_trainer(trainer, args)
    install_survival_hook(trainer, output_root)

    try:
        trainer.train()
    finally:
        result = write_survival_bundle(
            output_root=output_root,
            bundle_dir=output_root / "survival_bundles",
            bundle_name="cutivanta_final_training_artifacts.zip",
            extra_manifest={"trigger": "finalize"},
        )
        print(f"[CutivantaArtifacts] final_bundle={result.bundle_path}")
        print(f"[CutivantaArtifacts] final_manifest={result.manifest_path}")
        print(f"[CutivantaArtifacts] final_files={result.file_count}")
        print(f"[CutivantaArtifacts] final_size_mb={result.size_mb:.2f}")


if __name__ == "__main__":
    main()
