"""
2-fold cross-validation of a prior (bias) correction for the accent model.

The CommonAccent ECAPA model was trained on imbalanced Common Voice data,
so it over-predicts frequent accents (US, England). The correction
subtracts a per-accent bias, estimated as the model's average cosine score
on a balanced set of clips:

    corrected_cosine[c] = cosine[c] - strength * mean_cosine[c]

The bias is estimated on fold A (one clip per accent) and tested on fold B,
then swapped, so no clip is scored with a bias learned from itself.

Run after:  python -m evaluation.evaluate_accents --no-llm --output accent_results_audio
            python -m evaluation.prior_correction_cv
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from typing import Dict, List

import numpy as np

from config.settings import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "evaluation" / "results" / "accent_results_audio.csv"


def load() -> List[Dict]:
    rows = []
    seen: Dict[str, int] = defaultdict(int)
    with open(RESULTS, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("error") or not row.get("audio_cosines"):
                continue
            cos = json.loads(row["audio_cosines"])
            if not cos:
                continue
            row["fold"] = seen[row["expected_accent"]] % 2
            seen[row["expected_accent"]] += 1
            row["cos"] = cos
            rows.append(row)
    return rows


def bias_from(rows: List[Dict], labels: List[str]) -> np.ndarray:
    """Mean cosine per accent, averaged per expected accent first (balanced)."""

    per_accent: Dict[str, List[np.ndarray]] = defaultdict(list)
    for row in rows:
        per_accent[row["expected_accent"]].append(np.array([row["cos"][l] for l in labels]))
    means = [np.mean(v, axis=0) for v in per_accent.values()]
    return np.mean(means, axis=0)


def evaluate(rows: List[Dict], labels: List[str], strength: float) -> Dict[str, object]:
    correct, top3 = 0, 0
    per_accent: Dict[str, List[bool]] = defaultdict(list)
    for fold in (0, 1):
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold]
        bias = bias_from(train, labels) if strength else np.zeros(len(labels))
        for row in test:
            cos = np.array([row["cos"][l] for l in labels]) - strength * bias
            order = [labels[i] for i in np.argsort(-cos)]
            ok = order[0] == row["expected_accent"]
            correct += ok
            top3 += row["expected_accent"] in order[:3]
            per_accent[row["expected_accent"]].append(ok)
    return {
        "strength": strength,
        "top1": correct,
        "top3": top3,
        "n": len(rows),
        "per_accent": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per_accent.items())},
    }


def main() -> None:
    rows = load()
    labels = sorted(rows[0]["cos"])
    print(f"{len(rows)} clips, {len({r['expected_accent'] for r in rows})} accents\n")
    results = [evaluate(rows, labels, s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for r in results:
        print(f"strength {r['strength']:.2f}: top-1 {r['top1']}/{r['n']}  top-3 {r['top3']}/{r['n']}")
    print()
    accents = list(results[0]["per_accent"])
    print("accent          " + "  ".join(f"s={r['strength']:.2f}" for r in results))
    for accent in accents:
        print(f"{accent:15s} " + "  ".join(f"{r['per_accent'][accent]:>6s}" for r in results))

    full_bias = bias_from(rows, labels)
    print("\nBias estimated on all clips (mean cosine per accent):")
    print(json.dumps({l: round(float(b), 4) for l, b in zip(labels, full_bias)}, indent=1))


if __name__ == "__main__":
    main()
