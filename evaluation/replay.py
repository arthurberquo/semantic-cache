"""Replay real bank support questions and count right hits, wrong hits and calls avoided.

    uv run python -m evaluation.replay

A cached answer is right when the stored question has the same intent as the new one. The
threshold is chosen on the training questions and measured on the test questions.
"""

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from semantic_cache.embedding import CACHE_DIR, MODEL, embed
from semantic_cache.matching import Operating, best_match, pick_threshold

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results" / "replay.json"
START, END = "<!-- replay:start -->", "<!-- replay:end -->"
THRESHOLDS = [round(t, 3) for t in np.arange(0.80, 0.991, 0.01)]
MAX_WRONG_RATE = 0.01
CALIBRATION_SIZE = 3000
COMMON_GUESS = 0.90


def load(name: str) -> tuple[list[str], np.ndarray]:
    with (ROOT / "data" / f"{name}.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [row["text"] for row in rows], np.array([row["category"] for row in rows])


def cached_vectors(texts: list[str]) -> np.ndarray:
    digest = hashlib.sha256("\0".join([MODEL, *texts]).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"vectors-{digest}.npy"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path, embed(texts))
    return np.load(path)


def replay(vectors: np.ndarray, intents: np.ndarray, threshold: float) -> Operating:
    """Send the questions one by one to an empty cache. Only misses are stored."""
    stored = np.empty_like(vectors)
    stored_intents: list[str] = []
    hits = wrong = 0
    for vector, intent in zip(vectors, intents, strict=True):
        count = len(stored_intents)
        row = best_match(vector, stored[:count], threshold)
        if row is None:
            stored[count] = vector
            stored_intents.append(intent)
        else:
            hits += 1
            wrong += stored_intents[row] != intent
    return Operating(threshold, hits / len(vectors), wrong / len(vectors))


def prepare(name: str, size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle once with a fixed seed: the files are sorted by intent, real traffic is not."""
    texts, intents = load(name)
    order = np.random.default_rng(0).permutation(len(texts))[:size]
    return cached_vectors([texts[i] for i in order]), intents[order]


def main() -> None:
    curve = [replay(*prepare("train", CALIBRATION_SIZE), t) for t in THRESHOLDS]
    chosen = pick_threshold(curve, MAX_WRONG_RATE)
    test = prepare("test")
    rows = {f"Common guess, {COMMON_GUESS:.2f}": replay(*test, COMMON_GUESS)}
    if chosen:
        rows[f"Chosen on training data, {chosen.threshold:.2f}"] = replay(*test, chosen.threshold)
    lines = [
        "| Similarity threshold | Model calls avoided | Wrong answers, of all requests "
        "| Wrong answers, of cache hits |",
        "|---|---|---|---|",
    ]
    for label, point in rows.items():
        of_hits = point.wrong_rate / point.hit_rate if point.hit_rate else 0
        lines.append(f"| {label} | {point.hit_rate:.1%} | {point.wrong_rate:.1%} | {of_hits:.1%} |")
    if not chosen:
        lines += ["", f"No threshold kept wrong answers under {MAX_WRONG_RATE:.0%}."]
    table = "\n".join(lines)

    RESULTS.parent.mkdir(exist_ok=True)
    report = {
        "max_wrong_rate": MAX_WRONG_RATE,
        "chosen": asdict(chosen) if chosen else None,
        "calibration_curve": [asdict(point) for point in curve],
        "test": {label: asdict(point) for label, point in rows.items()},
    }
    RESULTS.write_text(json.dumps(report, indent=2) + "\n")
    readme = (ROOT / "README.md").read_text()
    before, rest = readme.split(START, 1)
    (ROOT / "README.md").write_text(f"{before}{START}\n{table}\n{END}{rest.split(END, 1)[1]}")
    print(table)


if __name__ == "__main__":
    main()
