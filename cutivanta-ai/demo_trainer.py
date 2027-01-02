"""Small, deterministic image experiment for exercising the training bridge."""

from __future__ import annotations

import csv
import json
import logging
import math
import random
from pathlib import Path

from survival_bundle import sha256_file


SIDE = 16
LABELS = ("horizontal", "vertical")
OFFSET = 0.25


def examples(count: int, seed: int) -> list[tuple[list[float], int]]:
    """Generate balanced, noisy grayscale images with a shifted, bright bar."""
    rng = random.Random(seed)
    samples = []
    for i in range(count):
        label = i % 2
        center = rng.randrange(4, 12)
        contrast = rng.uniform(0.35, 0.65)
        pixels = []
        for y in range(SIDE):
            for x in range(SIDE):
                on_bar = abs((x if label else y) - center) <= 1
                pixels.append(rng.uniform(0, 0.35) + contrast * on_bar)
        samples.append((pixels, label))
    return samples


def probability(weights: list[float], pixels: list[float]) -> float:
    """Probability of a vertical bar under a linear model on centered pixels."""
    score = sum(w * (p - OFFSET) for w, p in zip(weights, pixels, strict=True))
    return 1 / (1 + math.exp(-score))


def validation_accuracy(weights: list[float]) -> float:
    samples = examples(32, seed=42)
    correct = sum((probability(weights, pixels) >= 0.5) == label for pixels, label in samples)
    return correct / len(samples)


def save_checkpoint_payload_atomic(payload: dict, path: Path, logger: logging.Logger) -> str:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    return sha256_file(path)


def train(output_root: Path, epochs: int) -> float:
    training = examples(128, seed=41)
    weights = [0.0] * (SIDE * SIDE)
    checkpoint = output_root / "checkpoints" / "demo_model.json"
    log = output_root / "logs" / "demo_metrics.csv"
    logger = logging.getLogger(__name__)
    print("Synthetic demo | horizontal vs. vertical bars | 128 training, 32 validation")

    with log.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_accuracy"])
        for epoch in range(1, epochs + 1):
            # One full-batch gradient step on binary cross-entropy.
            gradient = [0.0] * len(weights)
            for pixels, label in training:
                error = probability(weights, pixels) - label
                for index, pixel in enumerate(pixels):
                    gradient[index] += error * (pixel - OFFSET)
            weights = [w - g / len(training) for w, g in zip(weights, gradient)]

            loss = 0.0
            for pixels, label in training:
                p = probability(weights, pixels)
                loss -= math.log(max(p if label else 1 - p, 1e-15))
            loss /= len(training)
            score = validation_accuracy(weights)
            writer.writerow([epoch, loss, score])
            handle.flush()  # The checkpoint bundle must include this epoch's metrics.
            print(f"Epoch {epoch:2d} | loss {loss:.4f} | synthetic validation {score:.1%}")
            payload = {
                "task": "synthetic_bars", "labels": LABELS, "side": SIDE,
                "epoch": epoch, "pixel_offset": OFFSET, "weights": weights,
            }
            save_checkpoint_payload_atomic(payload, checkpoint, logger)
    return score
