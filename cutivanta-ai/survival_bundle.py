"""Create durable Cutivanta AI training artifact bundles.

The bundle is intentionally independent of Azure ML. Azure can persist the
output folder, while this module also creates a single download-ready zip and a
manifest with hashes for audit and recovery.
"""

from __future__ import annotations

import hashlib
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEMO_FILES = ("checkpoints/demo_model.json", "logs/demo_metrics.csv")
MANIFEST = "CUTIVANTA_ARTIFACT_MANIFEST.json"

CRITICAL_RELATIVE_PATHS = [
    "checkpoints/best_model_b4.pth",
    "checkpoints/latest_model_b4.pth",
    "checkpoints/calibration.json",
    "checkpoints/conformal.json",
    "logs/model_card.md",
    "logs/security_reproducibility_bundle.json",
    "logs/clear_stard_ai_checklist.md",
    "logs/operating_point_registry.json",
    "logs/bootstrap_confidence_intervals.csv",
    "logs/acceptance_gates.csv",
    "logs/review_queue.csv",
    "logs/audit_trail.csv",
]


@dataclass(frozen=True)
class BundleResult:
    bundle_path: Path
    manifest_path: Path
    file_count: int
    size_mb: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing(paths: Iterable[Path]) -> list[Path]:
    return [path for path in paths if path.exists() and path.is_file()]


def collect_artifacts(output_root: Path, latest_log_count: int = 3) -> list[Path]:
    output_root = output_root.resolve()
    artifacts: list[Path] = []

    artifacts.extend(_existing(output_root / rel for rel in CRITICAL_RELATIVE_PATHS))

    checkpoints = output_root / "checkpoints"
    logs = output_root / "logs"
    if checkpoints.exists():
        artifacts.extend(_existing(checkpoints.glob("*.sha256")))
        artifacts.extend(_existing(checkpoints.glob("*.sha")))

    if logs.exists():
        artifacts.extend(_existing(sorted(logs.glob("train_*.log"))[-latest_log_count:]))
        artifacts.extend(_existing(logs.glob("*metrics*.csv")))
        artifacts.extend(_existing(logs.glob("*summary*.json")))

    unique: dict[str, Path] = {}
    for artifact in artifacts:
        resolved = artifact.resolve()
        if output_root in resolved.parents or resolved == output_root:
            unique[str(resolved)] = resolved
    return sorted(unique.values(), key=lambda p: str(p).lower())


def write_survival_bundle(
    output_root: Path,
    bundle_name: str,
    extra_manifest: dict[str, Any],
    *,
    demo: bool = False,
) -> BundleResult:
    output_root = output_root.resolve()
    bundle_dir = output_root / "survival_bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = bundle_dir / bundle_name
    manifest_path = bundle_dir / f"{Path(bundle_name).stem}_manifest.json"

    # Never scan a demo run for logs or weights from other experiments.
    artifacts = [output_root / name for name in DEMO_FILES] if demo else collect_artifacts(output_root)
    expected = DEMO_FILES if demo else CRITICAL_RELATIVE_PATHS
    manifest: dict[str, Any] = {
        "project": "Cutivanta AI",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "research_only": True,
        "clinician_review_required": True,
        "extra": {**extra_manifest, "mode": "synthetic_demo" if demo else "legacy"},
        "files": [],
        "missing_critical_files": [
            rel for rel in expected if not (output_root / rel).is_file()
        ],
    }

    temp_path = bundle_path.with_suffix(bundle_path.suffix + ".tmp")
    with zipfile.ZipFile(temp_path, "w") as archive:
        for artifact in artifacts:
            arcname = artifact.resolve().relative_to(output_root).as_posix()
            stored = artifact.suffix in {".pth", ".pt", ".ckpt"}
            archive.write(artifact, arcname, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
            manifest["files"].append(
                {
                    "path": arcname,
                    "size_bytes": artifact.stat().st_size,
                    "sha256": sha256_file(artifact),
                }
            )
        serialized = json.dumps(manifest, indent=2)
        archive.writestr(MANIFEST, serialized, compress_type=zipfile.ZIP_DEFLATED)

    temp_path.replace(bundle_path)
    manifest_path.write_text(serialized, encoding="utf-8")
    return BundleResult(
        bundle_path=bundle_path,
        manifest_path=manifest_path,
        file_count=len(artifacts),
        size_mb=bundle_path.stat().st_size / 1024 / 1024,
    )


def read_demo_checkpoint(bundle_path: Path) -> dict:
    """Verify the demo archive in memory before reading the saved classifier."""
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        if sorted(item["path"] for item in manifest["files"]) != list(DEMO_FILES):
            raise ValueError("Unexpected demo file list")
        for item in manifest["files"]:
            data = archive.read(item["path"])
            if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Integrity check failed for {item['path']}")
        return json.loads(archive.read(DEMO_FILES[0]))
