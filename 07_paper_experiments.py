"""07_paper_experiments.py — paper-grade experiments on top of the frozen pipeline.

This script does NOT change the model, the data splits, or the labeling rule in
`common.is_match`. It re-reads the artifacts produced by 01-05 and adds the
analyses a paper needs:

  1. Seed study  — probe refit under 3 seeds, per-layer test (TriviaQA) and OOD
                   (NQ-Open) AUROC reported as mean +/- std across seeds.
  2. Uncertainty — 95% bootstrap CIs (1000 resamples) for AUROC, ECE and
                   accuracy at 90/80/70/60% coverage, for the probe and every
                   baseline, plus paired probe-vs-baseline differences.
  3. Baselines   — max token probability, length-normalized sequence
                   log-probability, mean token entropy of the greedy answer,
                   evaluated on exactly the same examples as the probe.
  4. Calibration — ECE (15 equal-width bins) and reliability diagrams before and
                   after Platt scaling. Platt is fitted on the VALIDATION split
                   only and never on test/OOD; the OOD effect is reported.
  5. Risk-coverage curves for every scorer + AURC on test and OOD.
  6. Label-noise check — 200 random test answers re-labeled with an alternative
                   rule (normalized exact match only), reporting AUROC and
                   wrong/correct rate changes, plus 100 random labeled examples
                   exported to results/manual_check.csv for hand-checking.
  7. Writes results/paper_metrics.json and results/figures/*.pdf + *.png.

Every number in the output is computed here from the pipeline artifacts. Nothing
is hard-coded, and a rerun with the same flags reproduces the same numbers (all
randomness flows through explicit seeds).

Runtime: ~15-25 min on a free Colab T4 with the default flags. The answer-stats
forward pass is the only part that needs the LLM and is cached, so reruns are
fast. See `--help` for the flags that trade runtime for detail.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: Colab and CI have no display
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from config import (  # noqa: E402
    ACTS_DIR,
    COVERAGES,
    C_VALUES,
    DATA_DIR,
    MODEL_ID,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SMOKE_MODEL_ID,
    SYSTEM_PROMPT,
)
from common import (  # noqa: E402
    build_prompt,
    is_match,
    label_from_match,
    load_jsonl,
    normalize_answer,
    set_seed,
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FIG_DIR = RESULTS_DIR / "figures"
SPLITS = ["test", "ood"]          # evaluated splits
VAL_SPLIT = "val"                 # calibration split (Platt scaling only)
TRAIN_SPLIT = "train"             # seed-study split
SCORERS = ["probe", "max_token_prob", "length_norm_logprob", "mean_entropy"]

SCORER_LABELS = {
    "probe": "Hidden-state probe",
    "max_token_prob": "Max token prob",
    "length_norm_logprob": "Length-norm. log-prob",
    "mean_entropy": "Mean token entropy",
}

# Categorical palette (validated with the dataviz validator on a white surface:
# slots 1-4 pass lightness, chroma, adjacent-pair CVD (worst dE 11.8) and
# normal-vision (worst dE 23.8) gates in light mode). Identity is carried by
# colour AND line style AND marker, so the figure survives greyscale printing
# and CVD readers.
COLOR_TEXT = "#191919"
COLOR_SECONDARY = "#666666"
COLOR_GRID = "#e6e6e6"
COLOR_REF = "#8c8c8c"
SCORER_COLORS = {
    "probe": "#257de0",             # slot 1 (blue)
    "max_token_prob": "#f47230",    # slot 2 (orange)
    "length_norm_logprob": "#00b894",  # slot 3 (aqua)
    "mean_entropy": "#f2a600",      # slot 4 (yellow)
}
SCORER_LINESTYLES = {
    "probe": "-",
    "max_token_prob": "--",
    "length_norm_logprob": ":",
    "mean_entropy": "-.",
}
SCORER_MARKERS = {
    "probe": "o",
    "max_token_prob": "s",
    "length_norm_logprob": "^",
    "mean_entropy": "D",
}
COLOR_BEFORE = SCORER_COLORS["probe"]
COLOR_AFTER = SCORER_COLORS["max_token_prob"]

CACHE_VERSION = 1  # bump when the answer-stats cache schema changes

# The exact key set of the answer-stats bundle produced by compute_answer_stats
# (and therefore of the acts/answer_stats_<split>.json cache). "mean_logprob" is
# deliberately NOT in here: 02 stores it on the labeled rows and 07 recomputes it
# as "mean_logprob_recomputed" for validation only. Every consumer of the bundle
# must read mean_logprob from Split.stats instead. make_synthetic_splits uses
# this constant so the synthetic code path cannot drift from the real schema.
ANSWER_STATS_KEYS = (
    "mean_logprob_recomputed",
    "max_token_prob",
    "min_token_prob",
    "mean_entropy",
    "n_tokens",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                        help="seeds for the probe seed study (default: 42 43 44)")
    parser.add_argument("--n_bootstrap", type=int, default=1000,
                        help="bootstrap resamples for every CI (default: 1000)")
    parser.add_argument("--ci_level", type=float, default=0.95,
                        help="CI level (default: 0.95, i.e. a 95%% interval)")
    parser.add_argument("--ece_bins", type=int, default=15,
                        help="number of equal-width ECE bins (default: 15)")
    parser.add_argument("--label_noise_n", type=int, default=200,
                        help="test answers re-labeled in the label-noise check")
    parser.add_argument("--manual_check_n", type=int, default=100,
                        help="rows exported to results/manual_check.csv")
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="subset of hidden-state indices for the seed study "
                             "(default: every layer)")
    parser.add_argument("--probe_seed_mode",
                        choices=["resample", "refit"], default="resample",
                        help="resample: each seed refits on a bootstrap resample of "
                             "the TRAIN split (real seed variance). refit: identical "
                             "training data per seed, i.e. a determinism check "
                             "(lbfgs logistic regression is deterministic).")
    parser.add_argument("--probe_c_mode", choices=["per_layer_val", "grid"],
                        default="per_layer_val",
                        help="per_layer_val: reuse the val-selected C per layer from "
                             "results/layer_val_auroc.json (fast). grid: re-search the "
                             "full C grid per layer per seed (matches 04, slow).")
    parser.add_argument("--answer_stats_batch_size", type=int, default=8)
    parser.add_argument("--recompute_answer_stats", action="store_true",
                        help="ignore the cached answer statistics and redo the "
                             "teacher-forced forward pass")
    parser.add_argument("--skip_seed_study", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="use the 0.5B smoke model for the answer-stats pass")
    parser.add_argument("--quick", action="store_true",
                        help="LOCAL SMOKE ONLY: 200 bootstrap resamples. Never use "
                             "this for the numbers that go in the paper.")
    parser.add_argument("--synthetic", action="store_true",
                        help="run the whole analysis on synthetic in-memory data "
                             "(no GPU, no model, no data/ artifacts). For testing "
                             "the code path; output is stamped as synthetic.")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="output directory (default: results/, or "
                             "results/_synthetic when --synthetic)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────
def n_keep_for(coverage: float, n: int) -> int:
    """Number of examples retained at a given coverage.

    Rounded to the nearest integer (not truncated) so that e.g. 0.7 * 1000 keeps
    exactly 700 examples rather than 699.
    """
    return int(max(1, min(n, round(coverage * n))))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into plain Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def describe(x: np.ndarray) -> dict:
    """Summary of a per-row statistic (used for the validation diagnostics)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metrics (pure functions — unit-tested in tests/test_paper_metrics.py)
#
# Convention throughout: y = 1 means the model's answer is WRONG (this is the
# repo-wide convention from common.label_from_match), and `risk` is a score where
# a HIGHER value means MORE likely to be wrong. `prob_correct` is a probability
# in [0, 1] that the answer is correct, and correctness = (y == 0).
# ─────────────────────────────────────────────────────────────────────────────
def ece_bins(
    y_true: np.ndarray,
    prob_correct: np.ndarray,
    n_bins: int = 15,
) -> dict:
    """Expected Calibration Error with equal-width bins.

    ECE = sum_b (n_b / N) * |mean_confidence(b) - accuracy(b)|, where the bins are
    the n_bins equal-width intervals of [0, 1] on the predicted probability that
    the answer is correct. Returns the scalar plus the per-bin table used to draw
    the reliability diagram (empty bins are reported with count 0).
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    conf = np.clip(np.asarray(prob_correct, dtype=np.float64).ravel(), 0.0, 1.0)
    if y_true.shape != conf.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs conf {conf.shape}")
    if y_true.size == 0:
        raise ValueError("ece_bins needs at least one example")

    correct = (y_true == 0).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # digitize on the interior edges -> bin i covers [edges[i], edges[i+1]),
    # with the final bin closed on the right so confidence == 1.0 lands in it.
    bin_idx = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, n_bins - 1)

    n = y_true.size
    ece = 0.0
    table = []
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            table.append({
                "bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                "count": 0, "mean_confidence": None, "accuracy": None, "gap": None,
            })
            continue
        mean_conf = float(conf[mask].mean())
        acc = float(correct[mask].mean())
        ece += (count / n) * abs(mean_conf - acc)
        table.append({
            "bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
            "count": count, "mean_confidence": mean_conf, "accuracy": acc,
            "gap": mean_conf - acc,
        })
    return {"ece": float(ece), "n": int(n), "n_bins": int(n_bins), "bins": table}


def risk_coverage_curve(
    y_true: np.ndarray,
    risk: np.ndarray,
    n_points: int = 101,
) -> dict:
    """Risk-coverage curve: sort by risk (ascending), keep the safest prefix.

    Returns coverage, accuracy-on-answered and risk (error rate on answered) for
    each retained prefix. Points run from the smallest non-empty prefix to full
    coverage, so the curve always ends at exact 100% coverage.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    if y_true.shape != risk.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs risk {risk.shape}")
    n = y_true.size
    if n == 0:
        raise ValueError("risk_coverage_curve needs at least one example")

    order = np.argsort(risk, kind="stable")
    err = (y_true[order] == 1).astype(np.float64)
    cum = np.cumsum(err)
    ks = np.unique(np.round(np.linspace(1, n, min(n_points, n))).astype(int))
    err_rate = cum[ks - 1] / ks
    return {
        "coverage": (ks / n).tolist(),
        "accuracy": (1.0 - err_rate).tolist(),
        "risk": err_rate.tolist(),
    }


def accuracy_at_coverage(y_true: np.ndarray, risk: np.ndarray, coverage: float) -> float:
    """Accuracy on the retained (safest) `coverage` fraction of examples."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    order = np.argsort(risk, kind="stable")
    k = n_keep_for(coverage, y_true.size)
    kept = y_true[order[:k]]
    return float(1.0 - kept.mean())


def aurc_exact(y_true: np.ndarray, risk: np.ndarray) -> float:
    """Exact AURC: the mean of the cumulative error curve over all n coverage levels.

    AURC = (1/n) * sum_{k=1..n} (1/k) * sum_{i<=k} e_i, with e_i the error
    indicator ordered by increasing risk. Lower is better; the area under the
    risk-coverage curve with a fine grid converges to this value.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    if y_true.size == 0:
        raise ValueError("aurc_exact needs at least one example")
    order = np.argsort(risk, kind="stable")
    err = (y_true[order] == 1).astype(np.float64)
    cum = np.cumsum(err)
    k = np.arange(1, err.size + 1, dtype=np.float64)
    return float(np.mean(cum / k))


def aurc_trapezoid(y_true: np.ndarray, risk: np.ndarray,
                   coverages: list[float] | None = None) -> float:
    """05-compatible AURC: trapezoid over a handful of coverage points.

    Reproduces the quadrature in 05_evaluate.compute_risk_coverage (coverage
    points [1.0] + COVERAGES + [0.0], error rate of the retained set, first
    non-empty prefix at coverage 0). Reported only so the new numbers can be
    reconciled with results/metrics.json; `aurc_exact` is the paper number.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    order = np.argsort(risk, kind="stable")
    y_sorted = y_true[order]

    cov_points = [1.0] + list(coverages if coverages is not None else COVERAGES) + [0.0]
    error_rates = []
    for cov in cov_points:
        k = int(max(1, int(len(y_sorted) * cov)))
        error_rates.append(float(y_sorted[:k].mean()))

    aurc = 0.0
    for i in range(len(cov_points) - 1):
        width = cov_points[i] - cov_points[i + 1]
        aurc += width * (error_rates[i] + error_rates[i + 1]) / 2
    return float(aurc)


def score_auroc(y_true: np.ndarray, risk: np.ndarray) -> float:
    """AUROC for the wrongness risk (higher risk -> more likely wrong)."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    return float(roc_auc_score(y_true, risk))


# ─────────────────────────────────────────────────────────────────────────────
# Platt scaling (fitted on val only)
# ─────────────────────────────────────────────────────────────────────────────
def fit_platt_scaling(risk: np.ndarray, y_true: np.ndarray,
                      max_iter: int = 500) -> dict | None:
    """Fit Platt scaling p(wrong) = sigmoid(A * risk + B) on the given split.

    Follows Platt's original formulation with the standard target smoothing
    t+ = (N+ + 1) / (N+ + 2) and t- = 1 / (N- + 2), minimizing the smoothed
    logistic loss with L-BFGS. The problem is convex in (A, B).

    Returns {"A": float, "B": float} or None when the split has a single class
    (nothing to fit).
    """
    from scipy.optimize import minimize

    risk = np.asarray(risk, dtype=np.float64).ravel()
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    hi = (n_pos + 1.0) / (n_pos + 2.0)
    lo = 1.0 / (n_neg + 2.0)
    target = np.where(y_true == 1, hi, lo)

    def objective(ab: np.ndarray) -> float:
        f = risk * ab[0] + ab[1]
        return float(np.sum(np.logaddexp(0.0, f) - target * f))

    def gradient(ab: np.ndarray) -> np.ndarray:
        f = risk * ab[0] + ab[1]
        p = sigmoid(f)
        d = p - target
        return np.array([float(np.dot(risk, d)), float(d.sum())])

    res = minimize(
        objective, np.array([1.0, 0.0]), jac=gradient, method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    return {
        "A": float(res.x[0]),
        "B": float(res.x[1]),
        "n_val": int(risk.size),
        "n_val_wrong": n_pos,
        "converged": bool(res.success),
        "n_iter": int(res.nit),
    }


def apply_platt_scaling(risk: np.ndarray, params: dict) -> np.ndarray:
    """Apply fitted Platt parameters -> calibrated P(wrong)."""
    risk = np.asarray(risk, dtype=np.float64).ravel()
    return np.asarray(sigmoid(params["A"] * risk + params["B"]), dtype=np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def make_bootstrap_indices(
    y_true: np.ndarray,
    n_boot: int,
    seed: int,
    max_attempts_factor: int = 100,
) -> list[np.ndarray]:
    """Draw paired bootstrap resamples that contain both classes.

    The same index arrays are reused for every scorer and every metric of a
    split, which keeps the CIs comparable and makes the probe-vs-baseline
    differences genuinely paired. Resamples that collapse to one class are
    discarded (they cannot yield an AUROC).
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    n = y_true.size
    rng = np.random.default_rng(seed)
    if np.unique(y_true).size < 2:
        return []

    indices: list[np.ndarray] = []
    attempts = 0
    max_attempts = max_attempts_factor * n_boot
    while len(indices) < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        if np.unique(y_true[idx]).size == 2:
            indices.append(idx)
    return indices


def bootstrap_metric_blocks(
    y_true: np.ndarray,
    risk: np.ndarray,
    prob_correct: np.ndarray,
    coverages: list[float],
    boot_idx: list[np.ndarray],
    n_bins: int,
    prob_correct_after: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-resample AUROC / ECE / accuracy@coverage / AURC for one scorer.

    prob_correct_after, when given, is the recalibrated confidence; its ECE is
    added as "ece_recalibrated". The Platt parameters were fitted on val, so the
    recalibrated scores are fixed and only the evaluation rows are resampled.
    """
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    prob_correct = np.asarray(prob_correct, dtype=np.float64).ravel()

    out: dict[str, list[float]] = {
        "auroc": [], "ece": [], "aurc": [],
        **{f"acc_at_{int(c * 100)}": [] for c in coverages},
    }
    if prob_correct_after is not None:
        prob_correct_after = np.asarray(prob_correct_after, dtype=np.float64).ravel()
        out["ece_recalibrated"] = []

    for idx in boot_idx:
        yb, rb, pb = y_true[idx], risk[idx], prob_correct[idx]
        out["auroc"].append(score_auroc(yb, rb))
        out["ece"].append(ece_bins(yb, pb, n_bins=n_bins)["ece"])
        out["aurc"].append(aurc_exact(yb, rb))
        for c in coverages:
            out[f"acc_at_{int(c * 100)}"].append(accuracy_at_coverage(yb, rb, c))
        if prob_correct_after is not None:
            out["ece_recalibrated"].append(
                ece_bins(yb, prob_correct_after[idx], n_bins=n_bins)["ece"]
            )
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def point_metric_block(
    y_true: np.ndarray,
    risk: np.ndarray,
    prob_correct: np.ndarray,
    coverages: list[float],
    n_bins: int,
) -> dict[str, float]:
    """The same metrics computed once on the full split."""
    out = {
        "auroc": score_auroc(y_true, risk),
        "ece": ece_bins(y_true, prob_correct, n_bins=n_bins)["ece"],
        "aurc": aurc_exact(y_true, risk),
    }
    for c in coverages:
        out[f"acc_at_{int(c * 100)}"] = accuracy_at_coverage(y_true, risk, c)
    return out


def ci_from_bootstrap(samples: np.ndarray, ci_level: float) -> list[float]:
    """Percentile CI for a bootstrap distribution."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size == 0:
        return [float("nan"), float("nan")]
    lo = float(np.percentile(samples, 100 * (1 - ci_level) / 2))
    hi = float(np.percentile(samples, 100 * (1 + ci_level) / 2))
    return [lo, hi]


def summarize_with_ci(
    point: dict[str, float],
    boot: dict[str, np.ndarray],
    ci_level: float,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Flatten a point block + bootstrap block into point/CI/boot-mean fields."""
    out: dict[str, Any] = {}
    for key, value in point.items():
        out[key] = float(value)
        if key in boot and boot[key].size:
            out[f"{key}_ci"] = ci_from_bootstrap(boot[key], ci_level)
            out[f"{key}_boot_mean"] = float(boot[key].mean())
    if extra:
        for key, value in extra.items():
            out[key] = int(value) if isinstance(value, int) else float(value)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Labeling rules
#
# The primary rule is UNCHANGED: common.is_match (imported, not reimplemented).
# The alternative rule below is only used for the label-noise sensitivity check.
# ─────────────────────────────────────────────────────────────────────────────
def is_match_exact_normalized(answer: str, gold_aliases: list[str]) -> bool:
    """Alternative rule: normalized exact match only.

    Same normalization as the primary rule (lowercase, articles stripped,
    punctuation removed, whitespace collapsed) and the same minimum alias length
    of 2, but WITHOUT the whole-word containment clauses (b) and (c) of
    common.is_match. Strictly stricter: every answer this accepts, the primary
    rule also accepts.
    """
    if not answer or not answer.strip():
        return False
    norm_answer = normalize_answer(answer)
    if not norm_answer:
        return False
    for alias in gold_aliases:
        norm_alias = normalize_answer(alias)
        if len(norm_alias) < 2:
            continue
        if norm_answer == norm_alias:
            return True
    return False


def relabel(rows: list[dict], rule) -> np.ndarray:
    """Apply a labeling rule to already-generated answers -> y (1 = wrong)."""
    return np.array(
        [label_from_match(rule(r["answer"], r["gold_answers"])) for r in rows],
        dtype=np.int32,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
class Split:
    """One dataset split: activations (optional), labeled rows and answer stats."""

    def __init__(self, name: str, rows: list[dict], acts: np.ndarray | None,
                 stats: dict[str, np.ndarray], n_layers: int, d_model: int):
        self.name = name
        self.rows = rows
        self.acts = acts
        self.stats = stats
        self.n_layers = n_layers
        self.d_model = d_model
        self.y = np.array([r["y"] for r in rows], dtype=np.int32)
        self.questions = [r["question"] for r in rows]
        self.answers = [r.get("answer", "") for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def wrong_rate(self) -> float:
        return float(self.y.mean()) if len(self.y) else float("nan")

    def hidden(self, layer: int) -> np.ndarray:
        if self.acts is None:
            raise RuntimeError(f"split {self.name!r} has no activations loaded")
        return self.acts[:, layer, :].astype(np.float32)

    def sub(self, idx: np.ndarray) -> "Split":
        """A row-subset view (used by the seed study / synthetic mode)."""
        acts = None if self.acts is None else self.acts[idx]
        stats = {k: v[idx] for k, v in self.stats.items()}
        return Split(self.name, [self.rows[i] for i in idx], acts,
                     stats, self.n_layers, self.d_model)


def load_split_from_disk(name: str, load_acts: bool = True) -> Split:
    """Load one split from data/ and acts/ (produced by 01-03)."""
    rows = load_jsonl(str(DATA_DIR / f"{name}_labeled.jsonl"))
    acts = None
    if load_acts:
        acts = np.load(str(ACTS_DIR / f"{name}.npy"))
    if "y" not in rows[0]:
        raise SystemExit(
            f"{name}_labeled.jsonl has no 'y' field. Run 01 and 02 first."
        )
    n_layers = int(acts.shape[1]) if acts is not None else -1
    d_model = int(acts.shape[2]) if acts is not None else -1
    stats = {
        "mean_logprob": np.array([r["mean_logprob"] for r in rows], dtype=np.float64),
        "first_token_maxprob": np.array(
            [r["first_token_maxprob"] for r in rows], dtype=np.float64
        ),
        "n_tokens": np.array([r.get("n_tokens", 0) for r in rows], dtype=np.int64),
    }
    return Split(name, rows, acts, stats, n_layers, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# Answer statistics: max token prob / mean token entropy of the greedy answer
#
# 02 stores mean_logprob and first_token_maxprob but not the full distribution,
# so the per-token entropy (and the max token probability over the whole answer)
# are recomputed here by teacher-forcing the greedy answer through the model:
# prompt + answer in one forward pass, reading the logits at the answer
# positions. That is one forward pass per example instead of a full generation,
# and it also reproduces mean_logprob, which is used as a self-check against the
# stored value.
# ─────────────────────────────────────────────────────────────────────────────
def _answer_stats_for_batch(model: Any, batch_seqs: list[tuple[list[int], list[int]]],
                            pad_id: int, device: Any) -> list[dict | None]:
    """Teacher-forced stats for one batch. Returns one dict per row (None = empty answer)."""
    import torch

    lengths = [len(p) + len(a) for p, a in batch_seqs]
    max_len = max(lengths)
    b = len(batch_seqs)

    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((b, max_len), dtype=torch.long, device=device)
    for r, (p, a) in enumerate(batch_seqs):
        seq = p + a
        start = max_len - len(seq)
        input_ids[r, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attn[r, start:] = 1

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attn).logits  # [b, L, V]

    # Gather only the predicted positions of the answer tokens, then softmax over
    # the vocabulary once for all of them (much cheaper than softmaxing [b, L, V]).
    pieces, chosen_ids, owners = [], [], []
    for r, (p, a) in enumerate(batch_seqs):
        if not a:
            owners.append((r, 0))
            continue
        a_start = max_len - len(a)
        pos = torch.arange(a_start - 1, max_len - 1, device=logits.device)
        pieces.append(logits[r].index_select(0, pos).float())
        chosen_ids.extend(a)
        owners.append((r, len(a)))

    results: list[dict | None] = [None] * b
    if pieces:
        big = torch.cat(pieces, dim=0)                      # [sum(n_a), V]
        logprobs = torch.log_softmax(big, dim=-1)
        probs = logprobs.exp()
        entropy = -(probs * logprobs).sum(dim=-1)
        idx = torch.arange(big.shape[0], device=big.device)
        ids_t = torch.tensor(chosen_ids, dtype=torch.long, device=big.device)
        chosen_lp = logprobs[idx, ids_t]
        chosen_p = probs[idx, ids_t]

        chosen_lp_np = chosen_lp.detach().cpu().numpy()
        chosen_p_np = chosen_p.detach().cpu().numpy()
        entropy_np = entropy.detach().cpu().numpy()

        offset = 0
        for r, n_a in owners:
            if n_a == 0:
                continue
            sl = slice(offset, offset + n_a)
            results[r] = {
                "mean_logprob_recomputed": float(chosen_lp_np[sl].mean()),
                "max_token_prob": float(chosen_p_np[sl].max()),
                "min_token_prob": float(chosen_p_np[sl].min()),
                "mean_entropy": float(entropy_np[sl].mean()),
                "n_tokens": int(n_a),
            }
            offset += n_a
    return results


def compute_answer_stats(
    model: Any,
    tokenizer: Any,
    rows: list[dict],
    split_name: str,
    batch_size: int = 8,
    max_length: int = 512,
    max_seq_len: int = 1024,
) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Compute per-answer-token statistics for every row of a split.

    Returns (stats, cache_meta, validation) where stats holds
    mean_logprob_recomputed / max_token_prob / min_token_prob / mean_entropy and
    validation compares the recomputed log-probability against the value 02 saved.
    """
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts = [build_prompt(tokenizer, r["question"], SYSTEM_PROMPT) for r in rows]
    answers = [r.get("answer", "") for r in rows]

    prompt_ids = tokenizer(
        prompts, padding=False, truncation=True, max_length=max_length
    )["input_ids"]
    answer_ids = tokenizer(
        answers, add_special_tokens=False, padding=False,
        truncation=True, max_length=max_seq_len,
    )["input_ids"]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise SystemExit("tokenizer has no pad token; run common.load_model_and_tokenizer")

    seqs: list[tuple[list[int], list[int]]] = []
    n_clipped = 0
    for p, a in zip(prompt_ids, answer_ids):
        p = list(p)[:max_length]
        a = list(a)
        if len(p) + len(a) > max_seq_len:
            a = a[: max(0, max_seq_len - len(p))]
            n_clipped += 1
        seqs.append((p, a))
    n_empty = sum(1 for _, a in seqs if len(a) == 0)

    n = len(rows)
    keys = [k for k in ANSWER_STATS_KEYS if k != "n_tokens"]
    stats = {k: np.full(n, np.nan, dtype=np.float64) for k in keys}
    stats["n_tokens"] = np.zeros(n, dtype=np.int64)

    order = sorted(range(n), key=lambda i: sum(len(x) for x in seqs[i]))
    n_batches = (n + batch_size - 1) // batch_size
    for start in tqdm(range(0, n, batch_size), desc=f"  answer stats {split_name}",
                      total=n_batches):
        batch = order[start:start + batch_size]
        batch_seqs = [seqs[i] for i in batch]
        try:
            batch_stats = _answer_stats_for_batch(model, batch_seqs, pad_id, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"\n  OOM on {split_name} batch {start}: retrying row by row")
            batch_stats = []
            for p_a in batch_seqs:
                batch_stats.extend(
                    _answer_stats_for_batch(model, [p_a], pad_id, device)
                )
        for row_i, st in zip(batch, batch_stats):
            if st is None:
                continue
            for k in keys:
                stats[k][row_i] = st[k]
            stats["n_tokens"][row_i] = st["n_tokens"]

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)

    # Validate against the stored generation statistics from 02.
    stored_lp = np.array([r["mean_logprob"] for r in rows], dtype=np.float64)
    stored_ntok = np.array([r.get("n_tokens", 0) for r in rows], dtype=np.int64)
    ok = (stats["n_tokens"] > 0) & (stored_ntok > 0)
    diff = np.abs(stats["mean_logprob_recomputed"][ok] - stored_lp[ok])
    token_agree = (stats["n_tokens"][ok] == stored_ntok[ok])
    validation = {
        "split": split_name,
        "n_rows": n,
        "n_compared": int(ok.sum()),
        "n_empty_answers": int(n_empty),
        "n_rows_clipped_to_max_seq_len": int(n_clipped),
        "abs_diff_vs_stored_mean_logprob": describe(diff),
        "frac_within_0.05_nats": float((diff <= 0.05).mean()) if diff.size else None,
        "frac_within_0.5_nats": float((diff <= 0.5).mean()) if diff.size else None,
        "frac_token_count_identical": float(token_agree.mean()) if token_agree.size else None,
        "pearson_r": None,
    }
    if diff.size > 2 and diff.std() > 0:
        validation["pearson_r"] = float(
            np.corrcoef(stats["mean_logprob_recomputed"][ok], stored_lp[ok])[0, 1]
        )

    cache_meta = {
        "cache_version": CACHE_VERSION,
        "split": split_name,
        "n_rows": n,
        "vocab_size": vocab_size,
        "batch_size": batch_size,
        "max_length": max_length,
        "max_seq_len": max_seq_len,
        "n_empty_answers": int(n_empty),
        "n_rows_clipped": int(n_clipped),
    }
    return stats, cache_meta, validation


def answer_stats_profile(stats: dict[str, np.ndarray],
                         vocab_size: int) -> dict[str, np.ndarray]:
    """Per-row risks/probabilities derived from the answer statistics."""
    n_tokens = stats.get("n_tokens", np.zeros(0, dtype=np.int64))
    has_answer = n_tokens > 0
    max_p = np.clip(stats["max_token_prob"], 0.0, 1.0)
    entropy = np.clip(stats["mean_entropy"], 0.0, None)
    ent_norm = np.clip(entropy / float(np.log(max(vocab_size, 2))), 0.0, 1.0)
    # An empty answer cannot be correct: force minimum confidence / maximum risk.
    max_p = np.where(has_answer, max_p, 0.0)
    ent_norm = np.where(has_answer, ent_norm, 1.0)
    return {"max_token_prob": max_p, "entropy_norm": ent_norm,
            "has_answer": has_answer}


def load_or_compute_answer_stats(split: Split, args: argparse.Namespace) -> tuple[dict, dict]:
    """Return (answer_stats_bundle, provenance) for a split, using a disk cache.

    The bundle is {"stats": {name: array}, "vocab_size": int}. The cache lives in
    acts/ (gitignored) and is keyed on the split name; pass
    --recompute_answer_stats to force the forward pass again.
    """
    cache_path = ACTS_DIR / f"answer_stats_{split.name}.json"
    if cache_path.exists() and not args.recompute_answer_stats:
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("cache_version") == CACHE_VERSION and \
                cached.get("n_rows") == len(split):
            stats = {
                k: np.array(v, dtype=np.float64)
                for k, v in cached["stats"].items() if k != "n_tokens"
            }
            stats["n_tokens"] = np.array(cached["stats"]["n_tokens"], dtype=np.int64)
            print(f"  {split.name}: answer stats from cache "
                  f"({cache_path.name}, vocab_size={cached['vocab_size']})")
            return (
                {"stats": stats, "vocab_size": int(cached["vocab_size"])},
                {"source": "cache", "path": str(cache_path),
                 "validation": cached.get("validation")},
            )
        print(f"  {split.name}: cache ignored (version/size mismatch) -> recomputing")

    from common import load_model_and_tokenizer

    model_id = SMOKE_MODEL_ID if args.smoke else MODEL_ID
    print(f"  {split.name}: computing answer stats with {model_id} "
          f"(one teacher-forced forward pass per example)")
    model, tokenizer = load_model_and_tokenizer(model_id)
    try:
        stats, cache_meta, validation = compute_answer_stats(
            model, tokenizer, split.rows, split.name,
            batch_size=args.answer_stats_batch_size,
        )
    finally:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    payload = {
        **cache_meta,
        "model_id": model_id,
        "stats": {k: v.tolist() for k, v in stats.items()},
        "validation": validation,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"  {split.name}: cached answer stats -> {cache_path}")
    return (
        {"stats": stats, "vocab_size": cache_meta["vocab_size"]},
        {"source": "computed", "path": str(cache_path), "validation": validation},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Scorers
# ─────────────────────────────────────────────────────────────────────────────
BASELINE_DEFINITIONS = {
    "probe": {
        "kind": "probe",
        "source": "models/probe.joblib (trained by 04), hidden state at the "
                  "last prompt token",
        "risk": "predict_proba(x)[1], i.e. P(answer is wrong)",
        "confidence": "1 - risk",
    },
    "max_token_prob": {
        "kind": "baseline",
        "source": "07 teacher-forced recomputation of the greedy answer",
        "risk": "1 - max_t P(greedy token t)",
        "confidence": "max_t P(greedy token t)",
    },
    "length_norm_logprob": {
        "kind": "baseline",
        "source": "02 stored mean_logprob (mean chosen-token log-probability = "
                  "length-normalized sequence log-probability)",
        "risk": "-mean_t log P(greedy token t)",
        "confidence": "exp(mean_t log P(greedy token t))",
    },
    "mean_entropy": {
        "kind": "baseline",
        "source": "07 teacher-forced recomputation of the greedy answer",
        "risk": "mean_t H(p_t) over the answer tokens",
        "confidence": "1 - mean_t H(p_t) / log V",
    },
}


def scorer_views(
    split: Split,
    answer_stats: dict,
    probe: Any,
    layer: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-scorer (risk, confidence-that-the-answer-is-correct) on one split.

    All scorers are evaluated on exactly the same rows, in the same order.
    """
    stats = answer_stats["stats"]
    profile = answer_stats_profile(stats, answer_stats["vocab_size"])
    has_answer = profile["has_answer"]

    probe_risk = probe.predict_proba(split.hidden(layer))[:, 1].astype(np.float64)
    # The length-normalized sequence log-probability is 02's stored value, which
    # lives on the Split (the answer-stats bundle only carries the teacher-forced
    # "mean_logprob_recomputed", kept for validation). The definition of the
    # baseline is unchanged — see BASELINE_DEFINITIONS["length_norm_logprob"].
    mean_logprob = split.stats["mean_logprob"]
    # exp(mean logprob) is the geometric-mean token probability. An empty answer
    # (n_tokens == 0, stored mean_logprob == 0.0) is treated as maximally risky.
    seq_logprob_conf = np.where(
        has_answer & (stats["n_tokens"] > 0), np.clip(np.exp(mean_logprob), 0.0, 1.0), 0.0
    )

    return {
        "probe": (probe_risk, 1.0 - probe_risk),
        "max_token_prob": (1.0 - profile["max_token_prob"], profile["max_token_prob"]),
        "length_norm_logprob": (1.0 - seq_logprob_conf, seq_logprob_conf),
        "mean_entropy": (profile["entropy_norm"], 1.0 - profile["entropy_norm"]),
    }


MANUAL_CHECK_COLUMNS = [
    "row_index", "question", "gold_answers", "model_answer",
    "y_primary_rule", "y_alt_rule", "probe_risk",
    "mean_logprob", "max_token_prob", "mean_token_entropy", "n_tokens",
    "human_correct_1_0",
]


def write_manual_check_csv(
    path: Path,
    test: Split,
    idx: np.ndarray,
    probe_risk: np.ndarray,
    y_alt: np.ndarray,
    answer_stats_bundle: dict,
) -> list[list]:
    """Write the hand-checking CSV for a sample of test rows.

    Column meanings are unchanged; the *sources* are the ones the real pipeline
    provides: mean_logprob comes from 02's stored value on the Split, while
    max_token_prob / mean_entropy / n_tokens come from the teacher-forced
    answer-stats bundle. Returns the rows written (header excluded).
    """
    stats = answer_stats_bundle["stats"]
    profile = answer_stats_profile(stats, answer_stats_bundle["vocab_size"])
    mean_logprob = test.stats["mean_logprob"]

    rows = []
    for i in idx:
        row = test.rows[i]
        rows.append([
            int(i),
            row["question"],
            " | ".join(row["gold_answers"]),
            row.get("answer", ""),
            int(test.y[i]),
            int(y_alt[i]),
            f"{probe_risk[i]:.6f}",
            f"{mean_logprob[i]:.6f}",
            f"{profile['max_token_prob'][i]:.6f}",
            f"{stats['mean_entropy'][i]:.6f}",
            int(stats["n_tokens"][i]),
            "",
        ])

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(MANUAL_CHECK_COLUMNS)
        writer.writerows(rows)
    return rows


def load_probe(probe_meta_path: Path, probe_path: Path) -> tuple[Any, dict]:
    """Load the probe trained by 04 (never retrained here)."""
    import joblib

    if not probe_path.exists() or not probe_meta_path.exists():
        raise SystemExit(
            f"Missing {probe_path.name} / {probe_meta_path.name}. Run 04_train_probe.py "
            f"(and 05_evaluate.py for the threshold) before 07_paper_experiments.py."
        )
    probe = joblib.load(str(probe_path))
    with open(probe_meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return probe, meta


# ─────────────────────────────────────────────────────────────────────────────
# Probe fitting (identical estimator to 04: StandardScaler + LogisticRegression)
# ─────────────────────────────────────────────────────────────────────────────
def fit_probe(X: np.ndarray, y: np.ndarray, C: float, seed: int) -> tuple[Any, int]:
    """Fit one probe; returns (fitted pipeline, number of convergence warnings)."""
    probe = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=C, max_iter=2000, random_state=seed)),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        probe.fit(X, y)
    return probe, sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))


def resolve_layer_c_map(layer_results_path: Path, probe_meta: dict,
                        layers: list[int]) -> tuple[dict[int, float], str]:
    """Per-layer C chosen on val by 04, or a documented fallback."""
    if layer_results_path.exists():
        with open(layer_results_path, encoding="utf-8") as f:
            layer_results = json.load(f)
        c_map = {int(r["layer"]): float(r["best_C"]) for r in layer_results}
        missing = [l for l in layers if l not in c_map]
        if not missing:
            return c_map, "results/layer_val_auroc.json (C selected on val by 04)"
    fallback_c = float(probe_meta.get("C", C_VALUES[1]))
    return (
        {l: fallback_c for l in layers},
        (f"probe_meta.json C={fallback_c} applied to every layer "
         f"(results/layer_val_auroc.json missing or incomplete)"),
    )


def run_seed_study(
    train: Split,
    val: Split,
    test: Split,
    ood: Split,
    seeds: list[int],
    layers: list[int],
    c_map: dict[int, float],
    c_map_source: str,
    seed_mode: str,
    grid_c_values: list[float] | None,
) -> dict:
    """Refit the probe per seed and record per-layer val/test/OOD AUROC.

    seed_mode="resample": each seed refits on a bootstrap resample of the TRAIN
    split (only train is resampled; val/test/OOD are never touched), which is what
    makes a std across seeds meaningful for a deterministic solver.

    seed_mode="refit": every seed sees the identical training data. The per-layer
    sweep then runs for the first seed only (the result cannot vary) and the
    determinism check below quantifies the (expected zero) spread.
    """
    sweep_seeds = seeds if seed_mode == "resample" else seeds[:1]
    print(f"\n## Seed study ({seed_mode} mode; per-layer sweep over {len(sweep_seeds)} "
          f"seed(s) x {len(layers)} layers; determinism check over {len(seeds)} seeds)")

    resample_idx = {}
    for seed in seeds:
        if seed_mode == "resample":
            r = np.random.default_rng(seed)
            resample_idx[seed] = r.integers(0, len(train), size=len(train))
        else:
            resample_idx[seed] = np.arange(len(train))

    per_layer: list[dict] = []
    n_warnings = 0
    t0 = time.time()
    total_fits = len(layers) * len(sweep_seeds)
    done = 0

    for layer in tqdm(layers, desc="  layers"):
        val_h = val.hidden(layer)
        test_h = test.hidden(layer)
        ood_h = ood.hidden(layer)

        entry = {
            "layer": int(layer),
            "C": float(c_map.get(layer, C_VALUES[1])),
            "val_auroc_per_seed": [],
            "test_auroc_per_seed": [],
            "ood_auroc_per_seed": [],
        }
        for seed in sweep_seeds:
            idx = resample_idx[seed]
            X = train.acts[idx, layer, :].astype(np.float32)
            y = train.y[idx]

            best = None
            for C in (grid_c_values if grid_c_values else [entry["C"]]):
                probe, n_warn = fit_probe(X, y, C, seed)
                n_warnings += n_warn
                done += 1
                v = score_auroc(val.y, probe.predict_proba(val_h)[:, 1])
                if best is None or v > best[0]:
                    best = (v, C, probe)
            val_auroc, chosen_c, probe = best
            entry["C"] = float(chosen_c)
            entry["val_auroc_per_seed"].append(float(val_auroc))
            entry["test_auroc_per_seed"].append(
                score_auroc(test.y, probe.predict_proba(test_h)[:, 1])
            )
            entry["ood_auroc_per_seed"].append(
                score_auroc(ood.y, probe.predict_proba(ood_h)[:, 1])
            )
            if done % 10 == 0:
                rate = (time.time() - t0) / done
                tqdm.write(f"    {done}/{total_fits} fits, {rate:.2f}s/fit, "
                           f"eta {(total_fits - done) * rate / 60:.1f} min")

        for key in ("val_auroc", "test_auroc", "ood_auroc"):
            vals = np.array(entry[f"{key}_per_seed"], dtype=np.float64)
            entry[f"{key}_mean"] = float(vals.mean())
            entry[f"{key}_std"] = (
                float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            )
        entry["n_seeds_swept"] = len(sweep_seeds)
        per_layer.append(entry)

    # Best layer per seed (by val AUROC), with its test/OOD AUROC.
    best_per_seed = []
    for si, seed in enumerate(sweep_seeds):
        vals = np.array([e["val_auroc_per_seed"][si] for e in per_layer])
        k = int(np.argmax(vals))
        best_per_seed.append({
            "seed": int(seed),
            "layer": int(per_layer[k]["layer"]),
            "val_auroc": float(vals[k]),
            "test_auroc": float(per_layer[k]["test_auroc_per_seed"][si]),
            "ood_auroc": float(per_layer[k]["ood_auroc_per_seed"][si]),
        })

    headline_test = np.array([b["test_auroc"] for b in best_per_seed], dtype=np.float64)
    headline_ood = np.array([b["ood_auroc"] for b in best_per_seed], dtype=np.float64)

    # Determinism check: same training data, different seed. lbfgs logistic
    # regression has no randomness, so this must be exactly 0 unless a stochastic
    # solver or thread nondeterminism is in play.
    det_layer = int(max(per_layer, key=lambda e: e["val_auroc_mean"])["layer"])
    det_C = float(c_map.get(det_layer, C_VALUES[1]))
    X_full = train.acts[:, det_layer, :].astype(np.float32)
    det = {"layer": det_layer, "C": det_C, "per_seed_test_auroc": []}
    for seed in seeds:
        probe, _ = fit_probe(X_full, train.y, det_C, seed)
        det["per_seed_test_auroc"].append(
            score_auroc(test.y, probe.predict_proba(test.hidden(det_layer))[:, 1])
        )
    det["max_abs_diff"] = float(
        np.ptp(np.array(det["per_seed_test_auroc"], dtype=np.float64))
    )
    det["interpretation"] = (
        "identical training data + different seed: lbfgs LogisticRegression is "
        "deterministic, so a spread of 0 is expected and means the seed alone "
        "cannot move the probe. Seed variance in this script therefore comes from "
        "the training sample (--probe_seed_mode resample)."
    )

    return {
        "seeds_swept_per_layer": [int(s) for s in sweep_seeds],
        "seed_mode": seed_mode,
        "seeds_in_determinism_check": [int(s) for s in seeds],
        "per_layer": per_layer,
        "best_layer_per_seed": best_per_seed,
        "C_source": c_map_source,
        "headline_best_layer_per_seed_all_seeds": {
            "test_auroc_mean": float(headline_test.mean()),
            "test_auroc_std": (
                float(headline_test.std(ddof=1)) if headline_test.size > 1 else 0.0
            ),
            "ood_auroc_mean": float(headline_ood.mean()),
            "ood_auroc_std": (
                float(headline_ood.std(ddof=1)) if headline_ood.size > 1 else 0.0
            ),
        },
        "determinism_check": det,
        "n_probe_fits": int(done),
        "n_convergence_warnings": int(n_warnings),
        "seconds": float(time.time() - t0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────
def calibration_block(
    y_eval: np.ndarray,
    risk_eval: np.ndarray,
    conf_before: np.ndarray,
    params: dict | None,
    n_bins: int,
) -> dict:
    """ECE + reliability tables before/after Platt scaling for one scorer/split."""
    before = ece_bins(y_eval, conf_before, n_bins=n_bins)
    out = {
        "ece_before": before["ece"],
        "bins_before": before["bins"],
        "platt_params": params,
        "ece_after": None,
        "bins_after": None,
        "conf_after": None,
    }
    if params is not None:
        conf_after = 1.0 - apply_platt_scaling(risk_eval, params)
        after = ece_bins(y_eval, conf_after, n_bins=n_bins)
        out["ece_after"] = after["ece"]
        out["bins_after"] = after["bins"]
        out["conf_after"] = conf_after
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Label-noise check
# ─────────────────────────────────────────────────────────────────────────────
def label_noise_block(
    rows: list[dict],
    y_primary: np.ndarray,
    risks: dict[str, np.ndarray],
    n_sample: int,
    seed: int,
) -> tuple[dict, np.ndarray]:
    """Re-label a random sample of test answers with the alternative rule."""
    n = len(rows)
    k = int(min(n_sample, n))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=k, replace=False))

    y_alt_full = relabel(rows, is_match_exact_normalized)
    y_primary_sample = y_primary[idx]
    y_alt_sample = y_alt_full[idx]

    flips = y_primary_sample != y_alt_sample
    flipped_to_wrong = int(((y_primary_sample == 0) & (y_alt_sample == 1)).sum())
    flipped_to_correct = int(((y_primary_sample == 1) & (y_alt_sample == 0)).sum())

    per_scorer = {}
    for scorer, risk in risks.items():
        r = risk[idx]
        per_scorer[scorer] = {
            "auroc_primary_rule": score_auroc(y_primary_sample, r),
            "auroc_alt_rule": score_auroc(y_alt_sample, r),
            "delta_auroc": score_auroc(y_alt_sample, r) - score_auroc(y_primary_sample, r),
            "aurc_primary_rule": aurc_exact(y_primary_sample, r),
            "aurc_alt_rule": aurc_exact(y_alt_sample, r),
            "acc_at_70_primary_rule": accuracy_at_coverage(y_primary_sample, r, 0.70),
            "acc_at_70_alt_rule": accuracy_at_coverage(y_alt_sample, r, 0.70),
        }

    block = {
        "n_sampled": int(k),
        "sample_seed": int(seed),
        "sample_indices": idx.tolist(),
        "alt_rule": "normalized exact match only (is_match_exact_normalized)",
        "wrong_rate_primary_rule_sample": float(y_primary_sample.mean()),
        "wrong_rate_alt_rule_sample": float(y_alt_sample.mean()),
        "correct_rate_primary_rule_sample": float(1.0 - y_primary_sample.mean()),
        "correct_rate_alt_rule_sample": float(1.0 - y_alt_sample.mean()),
        "n_labels_flipped": int(flips.sum()),
        "flip_rate": float(flips.mean()),
        "n_flipped_correct_to_wrong": flipped_to_wrong,
        "n_flipped_wrong_to_correct": flipped_to_correct,
        "wrong_rate_primary_rule_full_test": float(y_primary.mean()),
        "wrong_rate_alt_rule_full_test": float(y_alt_full.mean()),
        "n_labels_flipped_full_test": int((y_primary != y_alt_full).sum()),
        "per_scorer": per_scorer,
        "interpretation": (
            "The alternative rule drops the whole-word containment clauses, so it "
            "is strictly stricter: answers that only matched by containment become "
            "wrong. Every scorer is re-scored on the SAME sampled examples, so the "
            "change in AUROC isolates label noise from scoring changes."
        ),
    }
    return block, y_alt_full


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data (code-path testing only: no model, no data/ artifacts)
# ─────────────────────────────────────────────────────────────────────────────
SYNTHETIC_VOCAB_SIZE = 151936  # Qwen2.5-3B vocab size; only normalizes entropy
SYNTHETIC_SIGNAL_LAYER_OFFSET = 2  # signal layer = n_hidden - this


def make_synthetic_splits(
    seed: int = 42,
    n_hidden: int = 6,
    d_model: int = 48,
    sizes: dict[str, int] | None = None,
) -> tuple[dict[str, Split], dict[str, dict], int]:
    """Tiny in-memory stand-in for the real artifacts.

    Layer `n_hidden - 2` carries a linear signal for wrongness so the probe has
    something to learn; the answer statistics are generated the same way the real
    ones behave (a wrong answer tends to have a lower token probability and a
    higher entropy). Some correct answers match the gold alias only by
    containment, which makes the label-noise check non-degenerate.

    The returned answer-stats bundle mirrors the REAL schema exactly: it carries
    precisely ANSWER_STATS_KEYS and no "mean_logprob" — that key belongs to
    Split.stats and to the labeled rows only (see ANSWER_STATS_KEYS).
    """
    sizes = sizes or {"train": 400, "val": 200, "test": 250, "ood": 250}
    offsets = {"train": 0, "val": 101, "test": 202, "ood": 303}
    signal_layer = n_hidden - SYNTHETIC_SIGNAL_LAYER_OFFSET

    # One shared signal direction, otherwise each split would encode a different
    # "concept" and the probe could not transfer between splits.
    w = np.random.default_rng(seed).normal(size=d_model)
    w /= np.linalg.norm(w)

    splits: dict[str, Split] = {}
    bundles: dict[str, dict] = {}
    for name, n in sizes.items():
        rng = np.random.default_rng(seed + offsets.get(name, 7))
        y = (rng.random(n) < 0.30).astype(np.int32)
        sign = (y.astype(np.float64) * 2 - 1)[:, None]
        acts = rng.normal(scale=0.7, size=(n, n_hidden, d_model)).astype(np.float32)
        acts[:, signal_layer, :] += (1.15 * sign) * w[None, :]

        n_tok = rng.integers(1, 9, size=n).astype(np.int64)
        mean_lp = -(0.35 + 0.75 * y + rng.normal(scale=0.25, size=n))
        first_max = np.clip(0.93 - 0.45 * y + rng.normal(scale=0.06, size=n), 0.0, 1.0)
        max_p = np.clip(0.90 - 0.55 * y + rng.normal(scale=0.07, size=n), 0.0, 1.0)
        min_p = np.clip(0.55 - 0.35 * y + rng.normal(scale=0.10, size=n), 1e-6, 1.0)
        entropy = np.clip(0.45 + 1.10 * y + rng.normal(scale=0.25, size=n), 0.0, None)

        rows = []
        for i in range(n):
            gold = [f"answer{i}", f"alias{i}"]
            if y[i] == 1:
                answer = f"wrong{i}"
            elif i % 3 == 0:
                answer = f"answer{i} city"   # matches by containment only
            else:
                answer = f"answer{i}"
            rows.append({
                "question": f"Synthetic question {i} about topic {i % 7}?",
                "gold_answers": gold,
                "answer": answer,
                "mean_logprob": float(mean_lp[i]),
                "first_token_maxprob": float(first_max[i]),
                "n_tokens": int(n_tok[i]),
                "y": int(y[i]),
                "_synthetic": True,
            })

        # Split.stats: what 02 stores on disk and load_split_from_disk rebuilds.
        split_stats = {
            "mean_logprob": mean_lp,
            "first_token_maxprob": first_max,
            "n_tokens": n_tok,
        }
        # Answer-stats bundle: exactly what compute_answer_stats produces. The
        # recomputed log-probability is deliberately NOT identical to the stored
        # one — a real teacher-forced pass never reproduces 02's generation-time
        # value exactly, and keeping the two arrays distinct is what lets a test
        # tell which source the code actually read.
        recomputed_lp = mean_lp + rng.normal(scale=0.01, size=n)
        bundle_stats = {
            "mean_logprob_recomputed": recomputed_lp,
            "max_token_prob": max_p,
            "min_token_prob": min_p,
            "mean_entropy": entropy,
            "n_tokens": n_tok,
        }
        splits[name] = Split(name, rows, acts, split_stats, n_hidden, d_model)
        bundles[name] = {"stats": bundle_stats, "vocab_size": SYNTHETIC_VOCAB_SIZE,
                         "synthetic": True}
    return splits, bundles, signal_layer


# ─────────────────────────────────────────────────────────────────────────────
# Figures (PDF for the paper, PNG to eyeball)
# ─────────────────────────────────────────────────────────────────────────────
SHORT_LABELS = {
    "probe": "probe",
    "max_token_prob": "max tok prob",
    "length_norm_logprob": "len-norm logprob",
    "mean_entropy": "mean entropy",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "axes.edgecolor": "#d9d9d9",
        "axes.linewidth": 0.8,
        "axes.labelcolor": COLOR_TEXT,
        "axes.titlecolor": COLOR_TEXT,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COLOR_GRID,
        "grid.linewidth": 0.6,
        "xtick.color": COLOR_SECONDARY,
        "ytick.color": COLOR_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "font.size": 10,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
    })


def save_figure(fig: Any, name: str) -> list[str]:
    """Save one figure as PDF (paper) and PNG (quick look)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("pdf", "png"):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(str(path), dpi=200)
        written.append(str(path))
    plt.close(fig)
    print(f"  saved figures/{name}.pdf and .png")
    return written


def _scorer_handle(scorer: str, label: str | None = None) -> dict:
    return {
        "color": SCORER_COLORS[scorer],
        "linestyle": SCORER_LINESTYLES[scorer],
        "marker": SCORER_MARKERS[scorer],
        "label": label or SCORER_LABELS[scorer],
    }


def plot_layer_seed_auroc(seed_study: dict, selected_layer: int) -> list[str]:
    """Mean +/- std per-layer AUROC across seeds, test and OOD."""
    per_layer = seed_study["per_layer"]
    layers = [e["layer"] for e in per_layer]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    style = _scorer_handle("probe", "probe (mean $\\pm$ 1 sd across seeds)")
    n_seeds = len(seed_study["seeds_swept_per_layer"])

    for ax, split, title in zip(axes, SPLITS,
                                ["TriviaQA test", "NQ-Open (OOD)"]):
        mean = np.array([e[f"{split}_auroc_mean"] for e in per_layer])
        std = np.array([e[f"{split}_auroc_std"] for e in per_layer])
        ax.fill_between(layers, mean - std, mean + std, color=style["color"],
                        alpha=0.18, linewidth=0)
        ax.plot(layers, mean, color=style["color"], marker="o",
                markersize=3.5, label=style["label"])
        ax.axvline(selected_layer, color=COLOR_REF, linewidth=1.0,
                   label=f"layer {selected_layer} (used by 04/05)")
        ax.set_xlabel("hidden state index")
        ax.set_title(title)
        ax.legend(loc="best")
    axes[0].set_ylabel("AUROC (wrong vs correct)")
    if n_seeds == 1:
        fig.suptitle("single seed swept: the sd band is zero by construction",
                     fontsize=9, color=COLOR_SECONDARY)
    return save_figure(fig, "fig1_layer_seed_auroc")


def plot_scorer_auroc_ci(scorers_json: dict) -> list[str]:
    """AUROC with 95% bootstrap CIs: probe vs baselines, test and OOD."""
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ys = np.arange(len(SCORERS))[::-1]

    for split, marker, color, label in [
        ("test", "o", SCORER_COLORS["probe"], "TriviaQA test"),
        ("ood", "s", SCORER_COLORS["max_token_prob"], "NQ-Open (OOD)"),
    ]:
        pts = [scorers_json[split][s]["auroc"] for s in SCORERS]
        lo = [scorers_json[split][s]["auroc_ci"][0] for s in SCORERS]
        hi = [scorers_json[split][s]["auroc_ci"][1] for s in SCORERS]
        offset = 0.12 if split == "ood" else -0.12
        ax.errorbar(
            pts, ys + offset,
            xerr=[np.array(pts) - np.array(lo), np.array(hi) - np.array(pts)],
            fmt=marker, color=color, ecolor=color, elinewidth=1.4, capsize=3,
            markersize=6, label=f"{label} (95% CI)", linestyle="none",
        )

    ax.axvline(0.5, color=COLOR_REF, linewidth=1.0)
    ax.annotate("chance", xy=(0.5, -0.42), xytext=(0.5 + 0.008, -0.42),
                color=COLOR_SECONDARY, fontsize=8.5, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([SCORER_LABELS[s] for s in SCORERS])
    ax.set_xlabel("AUROC (higher is better)")
    ax.set_ylim(-0.6, len(SCORERS) - 0.4)
    ax.legend(loc="upper left")
    return save_figure(fig, "fig2_scorer_auroc_ci")


def plot_reliability(calibration: dict, split: str) -> list[str]:
    """Reliability diagrams before/after Platt scaling, one column per scorer."""
    fig, axes = plt.subplots(2, len(SCORERS), figsize=(13.2, 6.4),
                             sharex=True, sharey=True)
    for col, scorer in enumerate(SCORERS):
        block = calibration[split][scorer]
        for row, which in enumerate(["before", "after"]):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color=COLOR_GRID, linewidth=1.4,
                    linestyle="-", zorder=1)
            bins = block.get(f"bins_{which}")
            if bins is None:
                ax.text(0.5, 0.5, "not fitted", ha="center", va="center",
                        color=COLOR_SECONDARY, fontsize=9)
                continue
            pts = [(b["mean_confidence"], b["accuracy"]) for b in bins if b["count"]]
            if pts:
                xs, ys = zip(*pts)
                color = COLOR_BEFORE if which == "before" else COLOR_AFTER
                ls = "-" if which == "before" else "--"
                marker = "o" if which == "before" else "s"
                ax.plot(xs, ys, color=color, linestyle=ls, marker=marker,
                        markersize=5, zorder=3)
            ece = block[f"ece_{which}"]
            ax.annotate(f"ECE {ece:.3f}", xy=(0.04, 0.96), xycoords="axes fraction",
                        fontsize=9, color=COLOR_TEXT, va="top")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if row == 0:
                ax.set_title(SCORER_LABELS[scorer])
            if row == 1:
                ax.set_xlabel("mean predicted confidence")
    axes[0, 0].set_ylabel("accuracy (before)")
    axes[1, 0].set_ylabel("accuracy (after)")
    fig.suptitle(f"Reliability diagrams — {split} "
                 f"(confidence of a correct answer, 15 equal-width bins)",
                 fontsize=11, color=COLOR_TEXT)
    return save_figure(fig, f"fig3_reliability_{split}")


def plot_risk_coverage(risk_coverage: dict, base_accuracy: dict) -> list[str]:
    """Accuracy vs coverage for the probe and every baseline."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    for ax, split, title in zip(axes, SPLITS,
                                ["TriviaQA test", "NQ-Open (OOD)"]):
        for scorer in SCORERS:
            block = risk_coverage[split][scorer]
            curve = block["curve"]
            handle = _scorer_handle(
                scorer,
                f"{SCORER_LABELS[scorer]} (AURC {block['aurc_exact']:.3f})",
            )
            ax.plot(curve["coverage"], curve["accuracy"], markevery=8,
                    markersize=4, **handle)
        ax.axhline(base_accuracy[split], color=COLOR_REF, linewidth=1.0,
                   label=f"no abstention ({base_accuracy[split]:.3f})")
        ax.set_xlabel("coverage (fraction answered)")
        ax.set_ylabel("accuracy on answered")
        ax.set_title(title)
        ax.set_xlim(0.4, 1.005)
        ax.legend(loc="lower right", ncol=1)
    return save_figure(fig, "fig4_risk_coverage")


def plot_label_noise(label_noise: dict) -> list[str]:
    """AUROC and wrong rate under the primary vs the alternative rule."""
    per_scorer = label_noise["per_scorer"]
    x = np.arange(len(SCORERS))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    ax = axes[0]
    primary = np.array([per_scorer[s]["auroc_primary_rule"] for s in SCORERS])
    alt = np.array([per_scorer[s]["auroc_alt_rule"] for s in SCORERS])
    for xi, p, a in zip(x, primary, alt):
        ax.plot([xi, xi], [p, a], color=COLOR_REF, linewidth=1.0, zorder=1)
    ax.plot(x, primary, marker="o", color=SCORER_COLORS["probe"], linestyle="-",
            label="primary rule (is_match)", zorder=3)
    ax.plot(x, alt, marker="s", color=SCORER_COLORS["max_token_prob"],
            linestyle="--", label="alt rule (normalized exact match)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[s] for s in SCORERS], rotation=12, ha="right")
    ax.set_ylabel("AUROC")
    ax.set_xlabel("")
    ax.set_title(f"AUROC on the same {label_noise['n_sampled']} test answers")
    ax.legend(loc="best")

    ax = axes[1]
    rates = [label_noise["wrong_rate_primary_rule_sample"],
             label_noise["wrong_rate_alt_rule_sample"]]
    bars = ax.bar([0, 1], rates, color=SCORER_COLORS["probe"], width=0.5)
    for bar, rate in zip(bars, rates):
        ax.annotate(f"{rate:.3f}", xy=(bar.get_x() + bar.get_width() / 2, rate),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9.5, color=COLOR_TEXT)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["primary rule", "alt rule"])
    ax.set_ylabel("wrong rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Wrong rate under each rule")
    ax.annotate(
        f"{label_noise['n_labels_flipped']} of {label_noise['n_sampled']} labels flip "
        f"({label_noise['n_flipped_correct_to_wrong']} correct→wrong, "
        f"{label_noise['n_flipped_wrong_to_correct']} wrong→correct)",
        xy=(0.02, 0.94), xycoords="axes fraction", fontsize=8.5,
        color=COLOR_SECONDARY, va="top",
    )
    return save_figure(fig, "fig5_label_noise")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).parent), capture_output=True, text=True,
            timeout=10, check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    global FIG_DIR
    t_start = time.time()
    try:  # keep the console output identical on Windows (cp1252) and Colab (utf-8)
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except Exception:
        pass
    if args.quick:
        args.n_bootstrap = min(args.n_bootstrap, 200)

    out_dir = args.out_dir or (RESULTS_DIR / "_synthetic" if args.synthetic else RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG_DIR = out_dir / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    apply_style()

    print("=" * 72)
    print("P7: PAPER EXPERIMENTS")
    print("=" * 72)
    if args.synthetic:
        print("!! SYNTHETIC MODE: random in-memory data, NOT real results. !!")
        print("!! Only for testing this script's code path.               !!")
    if args.quick:
        print(f"!! QUICK MODE: {args.n_bootstrap} bootstrap resamples — do not use "
              f"for the paper. !!")
    print(f"Output: {out_dir}")

    # ── Probe + metadata ───────────────────────────────────────────────────
    print("\n## Loading probe and artifacts...")
    if args.synthetic:
        splits, bundles, signal_layer = make_synthetic_splits()
        train, val, test, ood = (splits[k] for k in ("train", "val", "test", "ood"))
        # The synthetic rows must be self-consistent with the *unchanged* primary rule.
        y_check = relabel(train.rows, is_match)
        if not np.array_equal(y_check, train.y):
            raise SystemExit("synthetic data is inconsistent with common.is_match")
        probe, _ = fit_probe(train.hidden(signal_layer), train.y, 1.0, SEED)
        probe_meta = {
            "model_id": f"synthetic (model_id would be {MODEL_ID})",
            "hidden_state_index": signal_layer,
            "C": 1.0,
            "n_layers": train.n_layers,
            "d_model": train.d_model,
            "system_prompt": SYSTEM_PROMPT,
            "synthetic": True,
        }
        answer_stats = bundles
        answer_stats_provenance = {k: {"source": "synthetic"} for k in splits}
        print(f"  synthetic probe on layer {signal_layer}, "
              f"{train.n_layers} hidden states, d_model={train.d_model}")
    else:
        probe, probe_meta = load_probe(
            MODELS_DIR / "probe_meta.json", MODELS_DIR / "probe.joblib"
        )
        names = ["train", "val", "test", "ood"]
        missing = [n for n in names if not (DATA_DIR / f"{n}_labeled.jsonl").exists()]
        if missing:
            raise SystemExit(
                f"Missing labeled splits {missing} in {DATA_DIR}. Run 01 and 02 first."
            )
        missing_acts = [n for n in names if not (ACTS_DIR / f"{n}.npy").exists()]
        if missing_acts:
            raise SystemExit(
                f"Missing activations {missing_acts} in {ACTS_DIR}. Run 03 first."
            )
        splits = {n: load_split_from_disk(n) for n in names}
        train, val, test, ood = (splits[n] for n in names)
        print(f"  probe: layer {probe_meta['hidden_state_index']}, C={probe_meta['C']}, "
              f"model {probe_meta['model_id']}")
        print("  splits: " + ", ".join(f"{n}={len(s)}" for n, s in splits.items()))

    layer = int(probe_meta["hidden_state_index"])
    d_model = int(probe_meta.get("d_model") or train.d_model)
    if not 0 <= layer < train.n_layers:
        raise SystemExit(
            f"probe_meta hidden_state_index={layer} is outside 0..{train.n_layers - 1}"
        )
    if probe_meta.get("n_layers") is not None and \
            int(probe_meta["n_layers"]) != train.n_layers:
        print(f"  WARNING: probe_meta n_layers={probe_meta['n_layers']} but the "
              f"activations carry {train.n_layers} hidden states — the probe and the "
              f"activations may come from different runs")

    # Probe sanity check: the loaded probe must reproduce the val AUROC 04 reported.
    val_h = val.hidden(layer)
    val_auroc_now = score_auroc(val.y, probe.predict_proba(val_h)[:, 1])
    probe_consistency = {
        "val_auroc_in_meta": probe_meta.get("val_auroc"),
        "val_auroc_recomputed_here": val_auroc_now,
        "abs_diff": (
            None if probe_meta.get("val_auroc") is None
            else abs(float(probe_meta["val_auroc"]) - val_auroc_now)
        ),
    }
    print(f"  probe val AUROC recomputed: {val_auroc_now:.4f} "
          f"(meta: {probe_meta.get('val_auroc')})")

    # ── Answer statistics (entropy + max token prob) ───────────────────────
    print("\n## Answer statistics (max token prob, mean token entropy)...")
    answer_stats_validation = {}
    if not args.synthetic:
        answer_stats = {}
        answer_stats_provenance = {}
        for name in ["val", "test", "ood"]:
            bundle, prov = load_or_compute_answer_stats(splits[name], args)
            answer_stats[name] = bundle
            answer_stats_provenance[name] = prov
            if prov.get("validation"):
                answer_stats_validation[name] = prov["validation"]
        for name, v in answer_stats_validation.items():
            print(f"  {name}: recomputed mean_logprob vs stored — "
                  f"mean|Δ|={v['abs_diff_vs_stored_mean_logprob']['mean']:.4f} nats, "
                  f"{v['frac_within_0.05_nats']:.1%} within 0.05, "
                  f"token counts identical for {v['frac_token_count_identical']:.1%}")
    vocab_size = int(answer_stats["test"]["vocab_size"])
    print(f"  vocab size used to normalize entropy: {vocab_size}")

    # ── Scorer views ───────────────────────────────────────────────────────
    views = {
        name: scorer_views(splits[name], answer_stats[name], probe, layer)
        for name in ["val", "test", "ood"]
    }

    # ── Seed study ─────────────────────────────────────────────────────────
    seed_study = None
    if args.skip_seed_study:
        print("\n## Seed study skipped (--skip_seed_study)")
    else:
        layers = sorted(args.layers) if args.layers else list(range(train.n_layers))
        layers = [l for l in layers if 0 <= l < train.n_layers]
        if args.synthetic:
            c_map = {l: 1.0 for l in layers}
            c_map_source = "synthetic fixed C=1.0"
        elif args.probe_c_mode == "per_layer_val":
            c_map, c_map_source = resolve_layer_c_map(
                RESULTS_DIR / "layer_val_auroc.json", probe_meta, layers
            )
        else:
            c_map, c_map_source = resolve_layer_c_map(
                RESULTS_DIR / "layer_val_auroc.json", probe_meta, layers
            )
        if args.probe_c_mode == "grid":
            print(f"  --probe_c_mode grid: {len(layers)} layers x {len(C_VALUES)} C x "
                  f"{len(args.seeds)} seeds — this is the slow path")
        seed_study = run_seed_study(
            train, val, test, ood, args.seeds, layers, c_map, c_map_source,
            seed_mode=args.probe_seed_mode,
            grid_c_values=C_VALUES if args.probe_c_mode == "grid" else None,
        )
        if args.probe_c_mode == "grid":
            seed_study["C_source"] = (
                f"re-searched over C_VALUES per layer per seed (initial: {c_map_source})"
            )
        head = seed_study["headline_best_layer_per_seed_all_seeds"]
        print(f"  headline (best layer per seed): test {head['test_auroc_mean']:.4f} "
              f"± {head['test_auroc_std']:.4f}, OOD {head['ood_auroc_mean']:.4f} "
              f"± {head['ood_auroc_std']:.4f}")
        print(f"  determinism check (same data, different seed): max |ΔAUROC| = "
              f"{seed_study['determinism_check']['max_abs_diff']:.2e}")

    # ── Metrics with bootstrap CIs, calibration, risk-coverage ─────────────
    print(f"\n## Bootstrap metrics ({args.n_bootstrap} paired resamples, "
          f"{int(args.ci_level * 100)}% CIs)...")
    scorers_json: dict[str, dict] = {}
    paired_json: dict[str, dict] = {}
    calibration: dict[str, dict] = {}
    risk_coverage: dict[str, dict] = {}
    base_accuracy: dict[str, float] = {}
    bootstrap_diagnostics: dict[str, dict] = {}

    for split in SPLITS:
        y = splits[split].y
        base_accuracy[split] = float(1.0 - y.mean())
        boot_idx = make_bootstrap_indices(y, args.n_bootstrap, SEED)
        bootstrap_diagnostics[split] = {
            "n_requested": int(args.n_bootstrap),
            "n_usable": len(boot_idx),
            "n": len(y),
            "n_wrong": int(y.sum()),
            "rng": "numpy.random.default_rng(SEED); identical resamples reused for "
                   "every scorer so probe-vs-baseline differences are paired",
        }
        if not boot_idx:
            print(f"  WARNING: {split} has a single class — no bootstrap possible")
        print(f"  {split}: n={len(y)}, wrong_rate={y.mean():.3f}, "
              f"{len(boot_idx)}/{args.n_bootstrap} usable resamples")

        scorers_json[split] = {}
        calibration[split] = {}
        risk_coverage[split] = {}
        boot_blocks: dict[str, dict[str, np.ndarray]] = {}

        for scorer in SCORERS:
            risk, conf_before = views[split][scorer]
            risk_val, _ = views[VAL_SPLIT][scorer]
            params = fit_platt_scaling(risk_val, val.y)
            block = calibration_block(y, risk, conf_before, params, args.ece_bins)
            conf_after = block.pop("conf_after")
            calibration[split][scorer] = block

            boot = bootstrap_metric_blocks(
                y, risk, conf_before, COVERAGES, boot_idx, args.ece_bins,
                prob_correct_after=conf_after,
            )
            point = point_metric_block(y, risk, conf_before, COVERAGES, args.ece_bins)
            if conf_after is not None:
                point["ece_recalibrated"] = ece_bins(y, conf_after,
                                                     n_bins=args.ece_bins)["ece"]
            summary = summarize_with_ci(
                point, boot, args.ci_level,
                extra={
                    "aurc_repo_style": aurc_trapezoid(y, risk),
                    "n": len(y),
                    "n_wrong": int(y.sum()),
                    "wrong_rate": float(y.mean()),
                    "base_accuracy": base_accuracy[split],
                    "risk_mean": float(np.mean(risk)),
                },
            )
            scorers_json[split][scorer] = summary
            boot_blocks[scorer] = boot

            rc = risk_coverage_curve(y, risk)
            risk_coverage[split][scorer] = {
                "curve": rc,
                "aurc_exact": aurc_exact(y, risk),
                "aurc_repo_style": aurc_trapezoid(y, risk),
            }

        # Paired probe-vs-baseline differences on the same resamples.
        paired_json[split] = {}
        for scorer in SCORERS:
            if scorer == "probe":
                continue
            diffs = {}
            for label in ["auroc", "ece_recalibrated", "acc_at_70", "aurc"]:
                a = boot_blocks["probe"].get(label)
                b = boot_blocks[scorer].get(label)
                if a is None or b is None or a.size == 0:
                    continue
                d = a - b
                lo, hi = ci_from_bootstrap(d, args.ci_level)
                diffs[f"{label}_diff_probe_minus_{scorer}"] = [
                    float(d.mean()), lo, hi
                ]
                # probe - baseline on every resample, so "excludes zero" is the
                # paired test the paper wants to quote.
                diffs[f"{label}_diff_ci_excludes_zero"] = bool(lo > 0 or hi < 0)
            paired_json[split][scorer] = diffs

    # ── Label-noise check ──────────────────────────────────────────────────
    print(f"\n## Label-noise check ({args.label_noise_n} random test answers)...")
    test_risks = {scorer: views["test"][scorer][0] for scorer in SCORERS}
    label_noise, y_alt_full = label_noise_block(
        test.rows, test.y, test_risks, args.label_noise_n, SEED
    )
    print(f"  wrong rate on the sample: primary {label_noise['wrong_rate_primary_rule_sample']:.3f} "
          f"-> alt {label_noise['wrong_rate_alt_rule_sample']:.3f}; "
          f"{label_noise['n_labels_flipped']}/{label_noise['n_sampled']} labels flip")
    for scorer in SCORERS:
        s = label_noise["per_scorer"][scorer]
        print(f"    {scorer:<22} AUROC {s['auroc_primary_rule']:.4f} -> "
              f"{s['auroc_alt_rule']:.4f} (Δ{s['delta_auroc']:+.4f})")

    # ── manual_check.csv ───────────────────────────────────────────────────
    manual_path = out_dir / "manual_check.csv"
    rng = np.random.default_rng(SEED + 1)
    k_manual = int(min(args.manual_check_n, len(test)))
    manual_idx = np.sort(rng.choice(len(test), size=k_manual, replace=False))
    write_manual_check_csv(
        manual_path, test, manual_idx, test_risks["probe"], y_alt_full,
        answer_stats["test"],
    )
    print(f"  wrote {manual_path} ({k_manual} rows, seed {SEED + 1})")

    # ── Assemble the JSON ──────────────────────────────────────────────────
    meta = {
        "script": "07_paper_experiments.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "synthetic": bool(args.synthetic),
        "quick_mode": bool(args.quick),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "model_id": probe_meta.get("model_id"),
        "probe_layer": layer,
        "probe_C": probe_meta.get("C"),
        "n_hidden_states": int(train.n_layers),
        "d_model": d_model,
        "vocab_size": vocab_size,
        "system_prompt": SYSTEM_PROMPT,
        "n_train": len(train), "n_val": len(val),
        "n_test": len(test), "n_ood": len(ood),
        "seeds": [int(s) for s in args.seeds],
        "base_seed": int(SEED),
        "n_bootstrap": int(args.n_bootstrap),
        "ci_level": float(args.ci_level),
        "ece_bins": int(args.ece_bins),
        "coverages": [float(c) for c in COVERAGES],
        "coverage_rounding": "n_keep = round(coverage * n), at least 1",
        "label_rule": "common.is_match (unchanged: normalized equality OR whole-word "
                      "containment, aliases shorter than 2 chars ignored)",
        "alt_label_rule": "normalized exact match only (07's is_match_exact_normalized)",
        "seed_protocol": (
            "probe_seed_mode=resample: each seed refits on a bootstrap resample of the "
            "TRAIN split (val/test/OOD are never resampled); C per layer reused from "
            "the val-only selection in results/layer_val_auroc.json. lbfgs logistic "
            "regression is deterministic, so a pure refit would give zero variance — "
            "see seed_study.determinism_check."
            if args.probe_seed_mode == "resample" else
            "probe_seed_mode=refit: identical training data for every seed (a "
            "determinism check); per-layer stats come from the first seed only."
        ),
        "calibration_protocol": (
            "Platt scaling p(wrong) = sigmoid(A*risk + B) fitted with smoothed targets "
            "on the VALIDATION split only, then applied unchanged to test and OOD."
        ),
        "confidence_convention": "confidence = P(answer is correct); ECE bins the "
                                 "confidence and compares it with observed accuracy",
        "baselines_definition": BASELINE_DEFINITIONS,
        "bootstrap_note": "percentile CIs from paired resamples; *_ci = 95% interval, "
                          "*_boot_mean = mean over resamples; point estimate is the "
                          "value on the full split",
        "paired_diff_note": "keys are '<metric>_diff_probe_minus_<baseline>' with "
                            "[mean, ci_low, ci_high] and "
                            "'<metric>_diff_ci_excludes_zero'; for AUROC and "
                            "acc_at_70 higher is better, for ECE and AURC lower is "
                            "better. ECE differences use the recalibrated "
                            "probabilities.",
        "probe_consistency": probe_consistency,
        "answer_stats_validation": answer_stats_validation,
        "answer_stats_provenance": answer_stats_provenance,
        "label_noise_sample_seed": int(SEED),
        "manual_check_sample_seed": int(SEED + 1),
        "out_dir": str(out_dir),
    }

    verdict = {}
    for split in SPLITS:
        for scorer in SCORERS:
            if scorer == "probe":
                continue
            key = f"auroc_diff_probe_minus_{scorer}"
            verdict[f"{split}_{key}"] = paired_json[split][scorer].get(key)
            verdict[f"{split}_{key}_ci_excludes_zero"] = paired_json[split][scorer].get(
                "auroc_diff_ci_excludes_zero"
            )
    for split in SPLITS:
        ece_before = calibration[split]["probe"]["ece_before"]
        ece_after = calibration[split]["probe"]["ece_after"]
        verdict[f"probe_ece_{split}_before"] = ece_before
        verdict[f"probe_ece_{split}_after"] = ece_after
        verdict[f"probe_ece_{split}_change"] = (
            None if ece_after is None else ece_after - ece_before
        )
    verdict["probe_ece_ood_effect_recalibration_gain_test_minus_ood"] = (
        None if calibration["test"]["probe"]["ece_after"] is None
        else (calibration["test"]["probe"]["ece_before"]
              - calibration["test"]["probe"]["ece_after"])
        - (calibration["ood"]["probe"]["ece_before"]
           - calibration["ood"]["probe"]["ece_after"])
    )
    if seed_study is not None:
        verdict["seed_headline"] = seed_study["headline_best_layer_per_seed_all_seeds"]
    verdict["probe_beats_baselines_auroc"] = {
        split: {
            scorer: bool(paired_json[split][scorer].get(
                "auroc_diff_ci_excludes_zero", False))
            and scorers_json[split]["probe"]["auroc"] > scorers_json[split][scorer]["auroc"]
            for scorer in SCORERS if scorer != "probe"
        }
        for split in SPLITS
    }

    paper_metrics = {
        "meta": meta,
        "seed_study": seed_study,
        "scorers": scorers_json,
        "paired_vs_probe": paired_json,
        "calibration": calibration,
        "risk_coverage": risk_coverage,
        "label_noise": label_noise,
        "verdict": verdict,
        "bootstrap_diagnostics": bootstrap_diagnostics,
    }

    metrics_path = out_dir / "paper_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(paper_metrics), f, indent=2)
    print(f"\nSaved {metrics_path}")

    # ── Figures ────────────────────────────────────────────────────────────
    print("\n## Figures...")
    figures = []
    if seed_study is not None:
        figures += plot_layer_seed_auroc(seed_study, layer)
    figures += plot_scorer_auroc_ci(scorers_json)
    for split in SPLITS:
        figures += plot_reliability(calibration, split)
    figures += plot_risk_coverage(risk_coverage, base_accuracy)
    figures += plot_label_noise(label_noise)
    print(f"  {len(figures)} files in {FIG_DIR}")

    # ── Console summary ────────────────────────────────────────────────────
    print(f"\n{'=' * 96}")
    print("SUMMARY — probe vs baselines (point estimate [95% bootstrap CI])")
    print(f"{'=' * 96}")
    header = (f"{'split':<6} {'scorer':<22} {'AUROC':>20} {'ECE raw':>9} "
              f"{'ECE recal':>10} {'acc@70':>18} {'AURC':>7}")
    print(header)
    print("-" * 96)
    for split in SPLITS:
        for scorer in SCORERS:
            m = scorers_json[split][scorer]
            auroc = f"{m['auroc']:.3f} [{m['auroc_ci'][0]:.3f},{m['auroc_ci'][1]:.3f}]"
            rec = m.get("ece_recalibrated")
            acc70 = (f"{m['acc_at_70']:.3f} "
                     f"[{m['acc_at_70_ci'][0]:.3f},{m['acc_at_70_ci'][1]:.3f}]")
            print(f"{split:<6} {scorer:<22} {auroc:>20} {m['ece']:>9.3f} "
                  f"{(f'{rec:.3f}' if rec is not None else 'n/a'):>10} "
                  f"{acc70:>18} {m['aurc']:>7.3f}")
        print("-" * 96)

    print("\nPaired AUROC differences (probe - baseline, 95% CI, same resamples):")
    for split in SPLITS:
        for scorer in SCORERS:
            if scorer == "probe":
                continue
            d = paired_json[split][scorer].get(f"auroc_diff_probe_minus_{scorer}")
            if d is None:
                continue
            flag = "CI excludes 0" if paired_json[split][scorer].get(
                "auroc_diff_ci_excludes_zero") else "CI includes 0"
            print(f"  {split:<5} vs {scorer:<22} {d[0]:+.4f} "
                  f"[{d[1]:+.4f},{d[2]:+.4f}]  ({flag})")

    print("\nCalibration (probe): ECE before -> after Platt scaling")
    for split in SPLITS:
        b = calibration[split]["probe"]["ece_before"]
        a = calibration[split]["probe"]["ece_after"]
        print(f"  {split:<5} {b:.4f} -> "
              f"{(f'{a:.4f}' if a is not None else 'n/a')}")

    print("\nLabel noise (200-test-answer re-label) — AUROC under each rule:")
    for scorer in SCORERS:
        s = label_noise["per_scorer"][scorer]
        print(f"  {scorer:<22} primary {s['auroc_primary_rule']:.4f}  "
              f"alt {s['auroc_alt_rule']:.4f}  Δ{s['delta_auroc']:+.4f}")

    if seed_study is not None:
        print("\nSeed study — per-layer test/OOD AUROC across seeds:")
        head = seed_study["headline_best_layer_per_seed_all_seeds"]
        print(f"  best layer per seed: test {head['test_auroc_mean']:.4f} "
              f"± {head['test_auroc_std']:.4f}, OOD {head['ood_auroc_mean']:.4f} "
              f"± {head['ood_auroc_std']:.4f}")
        worst_test = max(e["test_auroc_std"] for e in seed_study["per_layer"])
        worst_ood = max(e["ood_auroc_std"] for e in seed_study["per_layer"])
        print(f"  largest per-layer sd: test {worst_test:.4f}, OOD {worst_ood:.4f}")

    print(f"\nTotal runtime: {(time.time() - t_start) / 60:.1f} min")

    # ── The exact command ──────────────────────────────────────────────────
    flags = [
        "--seeds " + " ".join(str(s) for s in args.seeds),
        f"--n_bootstrap {args.n_bootstrap}",
        f"--ece_bins {args.ece_bins}",
        f"--label_noise_n {args.label_noise_n}",
        f"--manual_check_n {args.manual_check_n}",
        f"--probe_seed_mode {args.probe_seed_mode}",
        f"--probe_c_mode {args.probe_c_mode}",
    ]
    if args.layers:
        flags.append("--layers " + " ".join(str(x) for x in args.layers))
    if args.synthetic:
        flags.append("--synthetic")
    if args.out_dir:
        flags.append(f"--out_dir {args.out_dir}")
    if args.recompute_answer_stats:
        flags.append("--recompute_answer_stats")
    cmd = "python 07_paper_experiments.py " + " ".join(flags)
    print(f"\n{'=' * 96}")
    print("Exact command to run this:")
    print(f"\n    {cmd}\n")
    print("In a Colab cell (repo root as the working directory):")
    print(f"\n    !{cmd}\n")
    print(f"{'=' * 96}")
    print("P7 DONE")


if __name__ == "__main__":
    main()








