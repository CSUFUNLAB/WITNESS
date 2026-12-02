"""Calibrate state activation on the training set and report held-out WEF1."""

import numpy as np

from .data import STATES
from .state_rules import FEATURE_NAMES


def weighted_scores(overlap, activated, reference_mass):
    precision = overlap / activated if activated else 0.0
    recall = overlap / reference_mass if reference_mass else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"WEP": float(precision), "WER": float(recall), "WEF1": float(f1)}


def find_best_threshold(scores, references):
    candidates = sorted(set(scores))
    candidates.append(candidates[-1] + 1e-6)
    actual = sum(references)
    best = (-1.0, -1.0, -1.0, float("-inf"), candidates[0])
    for threshold in candidates:
        selected = [ref for score, ref in zip(scores, references) if score >= threshold]
        result = weighted_scores(sum(selected), len(selected), actual)
        best = max(best, (result["WEF1"], result["WEP"], result["WER"], -len(selected), threshold))
    return round(best[-1], 6)


def matched_scores(part, predictions, scores):
    by_hash = {sid: i for i, sid in enumerate(scores["ids"])}
    part_idx = sorted(
        (i for i, sid in enumerate(part["hashes"]) if sid in by_hash),
        key=lambda i: part["ids"][i],
    )
    if not part_idx:
        raise ValueError("No saved LLM output matches this partition.")
    llm_idx = [by_hash[part["hashes"][i]] for i in part_idx]
    mask = part["mask"][part_idx]
    llm = scores["scores"][llm_idx]
    # Use the original node summation order for threshold ties and rounding.
    ref = [np.minimum(1.0, sum(row[m])).tolist() for row, m in zip(predictions[part_idx], mask)]
    llm = [sum(row[m]).tolist() for row, m in zip(llm, mask)]
    return ref, llm


def assess(data, references, scores):
    train_ref, train_llm = matched_scores(data["train"], references["train"], scores)
    thresholds = np.asarray([
        find_best_threshold([row[j] for row in train_llm], [row[j] for row in train_ref])
        for j in range(STATES)
    ])
    test_ref, test_llm = matched_scores(data["test"], references["test"], scores)
    expected = np.asarray(test_ref, dtype=np.float64)
    active = np.asarray(test_llm, dtype=np.float64) >= thresholds
    overlap = expected * active
    return {
        "calibration_samples": len(train_llm),
        "test_samples": len(test_llm),
        "micro": weighted_scores(overlap.sum(), active.sum(), expected.sum()),
        "by_state": {
            name: {
                "threshold": float(thresholds[j]),
                **weighted_scores(overlap[:, j].sum(), active[:, j].sum(), expected[:, j].sum()),
            }
            for j, name in enumerate(FEATURE_NAMES)
        },
    }
