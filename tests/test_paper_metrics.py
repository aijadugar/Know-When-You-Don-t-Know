"""tests/test_paper_metrics.py — hand-computed checks for 07's metric functions.

Every expected value below is derived by hand in the docstring/comment of the
test, so a failure means the implementation (not the expectation) moved.

Run with:  python -m pytest tests/test_paper_metrics.py -v
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


SCRIPT = ROOT / "07_paper_experiments.py"


def _load_paper_module():
    """Import 07_paper_experiments.py (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("paper_experiments", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pe = _load_paper_module()


# ─────────────────────────────────────────────────────────────────────────────
# Real-format test fixtures
#
# The bug these fixtures exist for: the synthetic bundle used to carry a
# "mean_logprob" key that the real answer-stats cache never has, so the tests
# passed while the real path raised KeyError. Everything below therefore builds
# artifacts in the REAL on-disk schema (data/*_labeled.jsonl, acts/*.npy as
# float16 [N, n_layers, d_model], acts/answer_stats_<split>.json in the
# compute_answer_stats cache schema) and never adds a key the real pipeline
# does not produce.
# ─────────────────────────────────────────────────────────────────────────────

# Deliberately not a realistic architecture: 2 hidden states, tiny d_model.
n_layers = 2
d_model = 8
signal_layer = 1
SYNTHETIC_VOCAB = pe.SYNTHETIC_VOCAB_SIZE


def _make_split_arrays(name: str, n: int, seed: int) -> dict:
    """Rows + activations + the two answer-stat views for one split.

    Both classes are always present, which the bootstrap, AUROC and the
    label-noise check all need. Correct answers get a higher stored
    log-probability and a lower entropy, and the signal layer carries a linear
    wrongness direction, so the probe has something to learn.
    """
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], (n + 1) // 2)[:n].astype(np.int32)
    sign = y.astype(np.float64) * 2.0 - 1.0

    acts = rng.normal(scale=0.6, size=(n, n_layers, d_model)).astype(np.float32)
    acts[:, signal_layer, :] += (1.6 * sign)[:, None] * np.ones(d_model)

    n_tok = rng.integers(1, 7, size=n).astype(np.int64)
    mean_lp = -(0.30 + 0.80 * y + rng.normal(scale=0.20, size=n))
    entropy = np.clip(0.40 + 1.00 * y + rng.normal(scale=0.20, size=n), 0.0, None)
    max_p = np.clip(0.92 - 0.55 * y + rng.normal(scale=0.06, size=n), 1e-6, 1.0)
    min_p = np.clip(0.50 - 0.30 * y + rng.normal(scale=0.10, size=n), 1e-6, 1.0)
    first_max = np.clip(0.90 - 0.40 * y + rng.normal(scale=0.06, size=n), 0.0, 1.0)

    rows = []
    for i in range(n):
        gold = f"gold{i}"
        # The answer text must reproduce 02's label under the *unchanged* rule.
        answer = gold if y[i] == 0 else f"wrong{i}"
        rows.append({
            "question": f"Question {name} {i}?",
            "gold_answers": [gold],
            "answer": answer,
            "mean_logprob": float(mean_lp[i]),
            "first_token_maxprob": float(first_max[i]),
            "n_tokens": int(n_tok[i]),
            "y": int(y[i]),
        })

    return {
        "rows": rows,
        "acts": acts,
        # What 02 stores on the row and load_split_from_disk rebuilds.
        "split_stats": {
            "mean_logprob": mean_lp,
            "first_token_maxprob": first_max,
            "n_tokens": n_tok,
        },
        # Exactly what compute_answer_stats produces — no "mean_logprob". The
        # recomputation is a hair off the stored value on purpose: a real
        # teacher-forced pass never reproduces 02's generation-time number
        # exactly, and keeping the two arrays different is what lets a test tell
        # which of the two sources the code actually read.
        "bundle_stats": {
            "mean_logprob_recomputed": mean_lp + rng.normal(scale=0.01, size=n),
            "max_token_prob": max_p,
            "min_token_prob": min_p,
            "mean_entropy": entropy,
            "n_tokens": n_tok,
        },
    }


def _write_real_format_artifacts(
    tmp_path: Path,
    sizes: dict[str, int] | None = None,
    seed: int = 0,
) -> dict:
    """Write a complete, tiny, real-format artifact tree under tmp_path.

    Produces data/*_labeled.jsonl, acts/*.npy (float16, [N, n_layers, d_model]),
    acts/answer_stats_<split>.json (the cache schema), models/probe.joblib,
    models/probe_meta.json and results/layer_val_auroc.json — i.e. everything
    07 needs in NON-synthetic mode. No model is loaded and no GPU is touched.
    """
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from common import is_match, label_from_match

    sizes = sizes or {"train": 12, "val": 6, "test": 8, "ood": 8}
    dirs = {
        "data": tmp_path / "data",
        "acts": tmp_path / "acts",
        "models": tmp_path / "models",
        "results": tmp_path / "results",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    splits = {}
    for k, name in enumerate(["train", "val", "test", "ood"]):
        splits[name] = _make_split_arrays(name, sizes[name], seed + 17 * (k + 1))

    # The labels on disk must agree with the frozen primary rule.
    for name, s in splits.items():
        expected = [label_from_match(is_match(r["answer"], r["gold_answers"]))
                    for r in s["rows"]]
        assert [r["y"] for r in s["rows"]] == expected, (
            f"{name}: fixture rows are inconsistent with common.is_match"
        )

    for name, s in splits.items():
        # Same format as common.save_jsonl: one compact JSON object per line.
        lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in s["rows"]]
        with open(dirs["data"] / f"{name}_labeled.jsonl", "w", encoding="utf-8") as f:
            f.writelines(lines)
        np.save(str(dirs["acts"] / f"{name}.npy"), s["acts"].astype(np.float16))

    train = splits["train"]
    probe = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=1.0, max_iter=2000, random_state=pe.SEED)),
    ])
    probe.fit(train["acts"][:, signal_layer, :].astype(np.float32),
              np.array([r["y"] for r in train["rows"]], dtype=np.int32))
    joblib.dump(probe, str(dirs["models"] / "probe.joblib"))

    val = splits["val"]
    val_y = np.array([r["y"] for r in val["rows"]], dtype=np.int32)
    val_auroc = float(pe.score_auroc(
        val_y, probe.predict_proba(val["acts"][:, signal_layer, :].astype(np.float32))[:, 1]
    ))

    with open(dirs["models"] / "probe_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_id": "fixture/real-format (no model is ever loaded)",
            "hidden_state_index": signal_layer,
            "n_layers": n_layers,
            "d_model": d_model,
            "C": 1.0,
            "dtype_used": "float32",
            "system_prompt": pe.SYSTEM_PROMPT,
            "val_auroc": val_auroc,
            "seed": pe.SEED,
            "threshold": 0.5,
            "target_coverage": 0.7,
            "realised_val_coverage": 0.7,
            "val_risk_quantiles": [0.0, 1.0],
        }, f, indent=2)

    with open(dirs["results"] / "layer_val_auroc.json", "w", encoding="utf-8") as f:
        json.dump([{"layer": l, "best_C": 1.0, "val_auroc": val_auroc}
                   for l in range(n_layers)], f, indent=2)

    # acts/answer_stats_<split>.json, in the schema load_or_compute_answer_stats
    # reads: {"stats": {...}, "vocab_size": int} inside the versioned payload.
    for name in ["val", "test", "ood"]:
        s = splits[name]
        payload = {
            # cache_meta fields, exactly as compute_answer_stats returns them
            "cache_version": pe.CACHE_VERSION, "split": name,
            "n_rows": len(s["rows"]), "vocab_size": SYNTHETIC_VOCAB,
            "batch_size": 2, "max_length": 64, "max_seq_len": 128,
            "n_empty_answers": 0, "n_rows_clipped": 0,
            "model_id": "fixture/real-format",
            "stats": {k: np.asarray(v).tolist() for k, v in s["bundle_stats"].items()},
            "validation": None,
        }
        with open(dirs["acts"] / f"answer_stats_{name}.json", "w",
                  encoding="utf-8") as f:
            json.dump(payload, f)

    return {"dirs": dirs, "splits": splits, "val_auroc": val_auroc}


# ─────────────────────────────────────────────────────────────────────────────
# ECE — equal-width bins
# ─────────────────────────────────────────────────────────────────────────────
class TestECE:
    def test_perfect_calibration_is_zero(self):
        """4 examples, all predicting 0.5, half of them right -> ECE = 0.

        All four land in bin 7 of 15 ([0.4667, 0.5333)): mean confidence 0.5,
        accuracy 0.5, |0.5 - 0.5| = 0.
        """
        y = np.array([0, 0, 1, 1])            # 0 = correct, 1 = wrong
        conf = np.array([0.5, 0.5, 0.5, 0.5])  # P(correct)
        out = pe.ece_bins(y, conf, n_bins=15)
        assert out["ece"] == pytest.approx(0.0, abs=1e-12)
        assert out["n"] == 4

    def test_single_example_hand_computed(self):
        """One correct answer predicted with confidence 0.8 -> ECE = 1 - 0.8 = 0.2."""
        out = pe.ece_bins(np.array([0]), np.array([0.8]), n_bins=15)
        assert out["ece"] == pytest.approx(0.2, abs=1e-12)

    def test_two_examples_hand_computed(self):
        """A correct answer at confidence 0.1 and a wrong one at 0.9.

        Bin 1 ([0.0667, 0.1333)): conf 0.1, accuracy 1.0 -> gap 0.9, weight 0.5
        Bin 13 ([0.8667, 0.9333)): conf 0.9, accuracy 0.0 -> gap 0.9, weight 0.5
        ECE = 0.5 * 0.9 + 0.5 * 0.9 = 0.9
        """
        out = pe.ece_bins(np.array([0, 1]), np.array([0.1, 0.9]), n_bins=15)
        assert out["ece"] == pytest.approx(0.9, abs=1e-12)

    def test_confidence_of_one_lands_in_last_bin(self):
        out = pe.ece_bins(np.array([1]), np.array([1.0]), n_bins=15)
        occupied = [b for b in out["bins"] if b["count"]]
        assert len(occupied) == 1
        assert occupied[0]["bin"] == 14
        # wrong answer predicted with confidence 1.0 -> ECE = 1.0
        assert out["ece"] == pytest.approx(1.0, abs=1e-12)

    def test_confidence_of_zero_lands_in_first_bin(self):
        out = pe.ece_bins(np.array([0]), np.array([0.0]), n_bins=15)
        occupied = [b for b in out["bins"] if b["count"]]
        assert occupied[0]["bin"] == 0
        assert out["ece"] == pytest.approx(1.0, abs=1e-12)

    def test_bin_edges_are_half_open(self):
        """bin i owns [i/K, (i+1)/K): with K = 10, 0.5 belongs to bin 5.

        0.5 is used rather than 0.3 because np.linspace(0, 1, 11)[3] is a hair
        ABOVE the literal 0.3 (5.6e-17), so a confidence of exactly 0.3 lands in
        bin 2. That is float representation, not a binning bug.
        """
        out = pe.ece_bins(np.array([0]), np.array([0.5]), n_bins=10)
        occupied = [b for b in out["bins"] if b["count"]]
        assert occupied[0]["bin"] == 5
        assert occupied[0]["lo"] == pytest.approx(0.5)
        assert occupied[0]["hi"] == pytest.approx(0.6)

    def test_empty_bins_are_reported_with_zero_count(self):
        out = pe.ece_bins(np.array([0, 1]), np.array([0.05, 0.95]), n_bins=10)
        assert len(out["bins"]) == 10
        empty = [b for b in out["bins"] if b["count"] == 0]
        assert len(empty) == 8
        assert all(b["gap"] is None for b in empty)

    def test_ece_equals_weighted_sum_of_bins(self):
        """The scalar must equal the weighted mean of the reported per-bin gaps."""
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, size=200)
        conf = rng.random(200)
        out = pe.ece_bins(y, conf, n_bins=15)
        manual = sum(
            (b["count"] / out["n"]) * abs(b["gap"]) for b in out["bins"] if b["count"]
        )
        assert out["ece"] == pytest.approx(manual, abs=1e-12)

    def test_complementing_confidence_flips_labels_symmetrically(self):
        """ECE is invariant under conf -> 1 - conf and correct -> wrong."""
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, size=120)
        conf = rng.random(120)
        a = pe.ece_bins(y, conf, n_bins=15)["ece"]
        b = pe.ece_bins(1 - y, 1.0 - conf, n_bins=15)["ece"]
        assert a == pytest.approx(b, abs=1e-12)

    def test_ece_is_bounded(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, size=64)
        for conf in (rng.random(64), np.zeros(64), np.ones(64), y.astype(float)):
            ece = pe.ece_bins(y, conf, n_bins=15)["ece"]
            assert 0.0 <= ece <= 1.0

    def test_clips_out_of_range_confidence(self):
        """Confidences outside [0, 1] are clipped rather than silently dropped.

        -0.5 -> confidence 0.0 for a correct answer (bin 0, gap -1.0)
        +1.7 -> confidence 1.0 for a wrong answer  (bin 14, gap +1.0)
        Both are maximally miscalibrated, so ECE = 1.0.
        """
        out = pe.ece_bins(np.array([0, 1]), np.array([-0.5, 1.7]), n_bins=15)
        assert sum(b["count"] for b in out["bins"]) == 2
        assert out["ece"] == pytest.approx(1.0, abs=1e-12)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            pe.ece_bins(np.array([0, 1]), np.array([0.5]), n_bins=15)

    def test_empty_input_raises(self):
        with pytest.raises(ValueError):
            pe.ece_bins(np.array([]), np.array([]), n_bins=15)


# ─────────────────────────────────────────────────────────────────────────────
# Risk-coverage curves
# ─────────────────────────────────────────────────────────────────────────────
class TestRiskCoverage:
    # err = [0, 0, 1, 1] when sorted by ascending risk, i.e. the two correct
    # answers are kept first and the two wrong ones last.
    Y = np.array([1, 1, 0, 0])
    RISK = np.array([4.0, 3.0, 2.0, 1.0])

    def test_curve_hand_computed(self):
        """cov = [0.25, 0.5, 0.75, 1.0] -> accuracy [1, 1, 2/3, 0.5].

        cumulative errors after sorting: [0, 0, 1, 2]
          k=1: risk 0/1 = 0,     acc 1
          k=2: risk 0/2 = 0,     acc 1
          k=3: risk 1/3,         acc 2/3
          k=4: risk 2/4 = 0.5,   acc 0.5
        """
        curve = pe.risk_coverage_curve(self.Y, self.RISK)
        assert curve["coverage"] == pytest.approx([0.25, 0.5, 0.75, 1.0])
        assert curve["risk"] == pytest.approx([0.0, 0.0, 1 / 3, 0.5])
        assert curve["accuracy"] == pytest.approx([1.0, 1.0, 2 / 3, 0.5])

    def test_curve_ends_at_full_coverage_and_base_accuracy(self):
        curve = pe.risk_coverage_curve(self.Y, self.RISK)
        assert curve["coverage"][-1] == pytest.approx(1.0)
        assert curve["accuracy"][-1] == pytest.approx(1.0 - self.Y.mean())

    def test_accuracy_at_coverage_hand_computed(self):
        assert pe.accuracy_at_coverage(self.Y, self.RISK, 0.25) == pytest.approx(1.0)
        assert pe.accuracy_at_coverage(self.Y, self.RISK, 0.5) == pytest.approx(1.0)
        assert pe.accuracy_at_coverage(self.Y, self.RISK, 0.75) == pytest.approx(2 / 3)
        assert pe.accuracy_at_coverage(self.Y, self.RISK, 1.0) == pytest.approx(0.5)

    def test_n_keep_rounds_to_nearest(self):
        """0.7 * 1000 keeps 700 (not 699), and at least one example always stays."""
        assert pe.n_keep_for(0.7, 1000) == 700
        assert pe.n_keep_for(0.9, 1000) == 900
        assert pe.n_keep_for(0.6, 1000) == 600
        assert pe.n_keep_for(0.7, 4) == 3          # 2.8 -> 3
        assert pe.n_keep_for(0.0, 10) == 1
        assert pe.n_keep_for(1.0, 10) == 10

    def test_accuracy_at_coverage_uses_rounding(self):
        """With n=4 and coverage 0.7 -> 3 kept -> accuracy 1 - 1/3 = 2/3."""
        assert pe.accuracy_at_coverage(self.Y, self.RISK, 0.7) == pytest.approx(2 / 3)

    def test_informative_ranking_beats_base_accuracy(self):
        """Keeping the safest half of a separable problem is perfect."""
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        risk = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
        assert pe.accuracy_at_coverage(y, risk, 0.5) == pytest.approx(1.0)
        assert pe.accuracy_at_coverage(y, risk, 1.0) == pytest.approx(0.5)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            pe.risk_coverage_curve(np.array([0, 1]), np.array([0.5]))


# ─────────────────────────────────────────────────────────────────────────────
# AURC
# ─────────────────────────────────────────────────────────────────────────────
class TestAURC:
    def test_exact_hand_computed(self):
        """errors [1, 1, 1, 0] -> cumulative/k = [1, 1, 1, 0.75] -> AURC 0.9375."""
        y = np.array([1, 1, 1, 0])
        risk = np.array([1.0, 2.0, 3.0, 4.0])
        assert pe.aurc_exact(y, risk) == pytest.approx(0.9375, abs=1e-12)

    def test_perfect_ranking(self):
        """errors [1, 1, 0, 0] -> [1, 1, 2/3, 0.5] -> mean 0.791666..."""
        y = np.array([1, 1, 0, 0])
        risk = np.array([1.0, 2.0, 3.0, 4.0])
        assert pe.aurc_exact(y, risk) == pytest.approx(
            (1 + 1 + 2 / 3 + 0.5) / 4, abs=1e-12
        )

    def test_worst_ranking(self):
        """errors [0, 0, 1, 1] -> [0, 0, 1/3, 0.5] -> mean 0.208333..."""
        y = np.array([0, 0, 1, 1])
        risk = np.array([1.0, 2.0, 3.0, 4.0])
        assert pe.aurc_exact(y, risk) == pytest.approx(
            (0 + 0 + 1 / 3 + 0.5) / 4, abs=1e-12
        )

    def test_better_ranking_has_lower_aurc(self):
        """Risk is a WRONGNESS score: the wrong answers must carry the high risk.

        y = [1, 1, 0, 0] (first two wrong)
          risk = [4, 3, 2, 1] -> kept order y = [0, 0, 1, 1] -> AURC 0.2083 (good)
          risk = [1, 2, 3, 4] -> kept order y = [1, 1, 0, 0] -> AURC 0.7917 (bad)
        """
        y = np.array([1, 1, 0, 0])
        good = np.array([4.0, 3.0, 2.0, 1.0])
        bad = np.array([1.0, 2.0, 3.0, 4.0])
        assert pe.aurc_exact(y, good) == pytest.approx(0.20833333, abs=1e-6)
        assert pe.aurc_exact(y, bad) == pytest.approx(0.79166667, abs=1e-6)
        assert pe.aurc_exact(y, good) < pe.aurc_exact(y, bad)

    def test_constant_risk_follows_the_stable_tie_order(self):
        """With an uninformative constant score nothing is ranked, so the curve
        follows the input order: y = [1, 0, 1, 0] -> cumulative/k =
        [1, 0.5, 2/3, 0.5] -> AURC = 2/3.
        """
        assert pe.aurc_exact(np.array([1, 0, 1, 0]), np.zeros(4)) == pytest.approx(
            (1 + 0.5 + 2 / 3 + 0.5) / 4, abs=1e-12
        )

    def test_uninformative_scores_average_to_the_base_error_rate(self):
        """Averaged over random orderings, AURC converges to the base error rate.

        For every coverage k, E[cumulative error rate] = P(wrong) = 0.5, so the
        mean AURC over many random rankings must approach 0.5.
        """
        rng = np.random.default_rng(0)
        y = np.array([1, 0, 1, 0] * 25)          # 50% wrong
        vals = [pe.aurc_exact(y, rng.random(y.size)) for _ in range(300)]
        assert float(np.mean(vals)) == pytest.approx(0.5, abs=0.02)

    def test_bounds(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            y = rng.integers(0, 2, size=37)
            risk = rng.random(37)
            assert 0.0 <= pe.aurc_exact(y, risk) <= 1.0

    def test_exact_matches_fine_grid_trapezoid(self):
        """The exact AURC is the limit of the fine-grid trapezoid rule."""
        rng = np.random.default_rng(4)
        y = rng.integers(0, 2, size=500)
        risk = rng.random(500)
        curve = pe.risk_coverage_curve(y, risk, n_points=1001)
        cov = np.asarray(curve["coverage"])
        r = np.asarray(curve["risk"])
        # plain trapezoid (works on numpy 1.26 and 2.x alike)
        area = float(np.sum((r[1:] + r[:-1]) / 2 * (cov[1:] - cov[:-1])))
        area /= float(cov[-1] - cov[0])
        assert pe.aurc_exact(y, risk) == pytest.approx(area, abs=0.01)

    def test_repo_style_quadrature_hand_computed(self):
        """05-style AURC on errors [1,1,1,1,1,0,0,0,0,0], coverage points
        [1.0, 0.9, 0.8, 0.7, 0.6, 0.0]:

        retained error rates: 0.5, 5/9, 5/8, 5/7, 5/6, 1.0
        trapezoid = 0.1*(0.5+5/9)/2 + 0.1*(5/9+5/8)/2 + 0.1*(5/8+5/7)/2
                  + 0.1*(5/7+5/6)/2 + 0.6*(5/6+1.0)/2
                  = 0.80615079...
        """
        y = np.array([1] * 5 + [0] * 5)
        risk = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        assert pe.aurc_trapezoid(y, risk) == pytest.approx(0.80615079, abs=1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# Platt scaling (fitted on val only)
# ─────────────────────────────────────────────────────────────────────────────
class TestPlattScaling:
    @staticmethod
    def _overconfident_split(n=4000, seed=0):
        """True P(wrong) = risk, but the raw score is squashed toward 0.5."""
        rng = np.random.default_rng(seed)
        risk = rng.random(n)
        y = (rng.random(n) < risk).astype(int)          # y = 1 means wrong
        return y, risk

    def test_single_class_returns_none(self):
        assert pe.fit_platt_scaling(np.array([0.1, 0.9]), np.array([1, 1])) is None

    def test_recalibration_reduces_ece(self):
        y_val, risk_val = self._overconfident_split(seed=0)
        params = pe.fit_platt_scaling(risk_val, y_val)
        assert params is not None and params["A"] > 0

        y_test, risk_test = self._overconfident_split(seed=1)
        before = pe.ece_bins(y_test, pe.sigmoid(4.0 * (risk_test - 0.5)), n_bins=15)
        after = pe.ece_bins(
            y_test, 1.0 - pe.apply_platt_scaling(pe.sigmoid(4.0 * (risk_test - 0.5)),
                                                 params),
            n_bins=15,
        )
        assert after["ece"] < before["ece"]

    def test_is_monotone_in_risk(self):
        y_val, risk_val = self._overconfident_split(seed=2)
        params = pe.fit_platt_scaling(risk_val, y_val)
        scores = np.linspace(0, 1, 50)
        p = pe.apply_platt_scaling(scores, params)
        assert np.all(np.diff(p) > 0) if params["A"] > 0 else np.all(np.diff(p) < 0)

    def test_confidence_is_a_probability(self):
        y_val, risk_val = self._overconfident_split(seed=3)
        params = pe.fit_platt_scaling(risk_val, y_val)
        p = pe.apply_platt_scaling(np.array([-5.0, 0.5, 7.0]), params)
        assert np.all((p >= 0.0) & (p <= 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap plumbing
# ─────────────────────────────────────────────────────────────────────────────
class TestBootstrap:
    def test_resamples_are_reproducible_and_keep_both_classes(self):
        rng = np.random.default_rng(0)
        y = (rng.random(200) < 0.3).astype(int)
        a = pe.make_bootstrap_indices(y, n_boot=25, seed=7)
        b = pe.make_bootstrap_indices(y, n_boot=25, seed=7)
        assert len(a) == 25
        for idx_a, idx_b in zip(a, b):
            assert np.array_equal(idx_a, idx_b)
            assert idx_a.size == y.size
            assert np.unique(y[idx_a]).size == 2

    def test_single_class_returns_no_resamples(self):
        assert pe.make_bootstrap_indices(np.ones(50, dtype=int), 10, seed=0) == []

    def test_ci_brackets_the_point_estimate(self):
        rng = np.random.default_rng(5)
        samples = rng.normal(loc=0.7, scale=0.05, size=5000)
        lo, hi = pe.ci_from_bootstrap(samples, 0.95)
        assert lo < 0.7 < hi
        assert hi - lo == pytest.approx(4 * 0.05, abs=0.02)   # ~1.96 sd either side

    def test_metric_blocks_shapes(self):
        rng = np.random.default_rng(6)
        y = (rng.random(150) < 0.4).astype(int)
        risk = rng.random(150)
        conf = 1.0 - risk
        idx = pe.make_bootstrap_indices(y, n_boot=30, seed=1)
        block = pe.bootstrap_metric_blocks(y, risk, conf, [0.9, 0.8, 0.7, 0.6], idx, 15,
                                           prob_correct_after=conf)
        for key in ("auroc", "ece", "aurc", "acc_at_70", "ece_recalibrated"):
            assert block[key].shape == (30,)
        point = pe.point_metric_block(y, risk, conf, [0.9, 0.8, 0.7, 0.6], 15)
        summary = pe.summarize_with_ci(point, block, 0.95, extra={"n": float(len(y))})
        assert len(summary["auroc_ci"]) == 2
        assert summary["auroc_ci"][0] <= summary["auroc"] <= summary["auroc_ci"][1]


# ─────────────────────────────────────────────────────────────────────────────
# The alternative labeling rule used by the label-noise check
# ─────────────────────────────────────────────────────────────────────────────
class TestAlternativeLabelRule:
    def test_exact_normalized_match(self):
        assert pe.is_match_exact_normalized("  THE Paris ", ["Paris"])

    def test_rejects_containment_that_the_primary_rule_accepts(self):
        from common import is_match

        assert is_match("Paris, France", ["Paris"])                 # primary: match
        assert not pe.is_match_exact_normalized("Paris, France", ["Paris"])  # alt: no

    def test_alt_rule_is_never_more_permissive(self):
        answers = ["Paris", "paris", "the Paris!", "Paris, France", "",
                   "London", "city of Paris", "1"]
        aliases = [["Paris"], ["Paris, France"], ["The city of Paris"], ["1990"]]
        from common import is_match

        for answer in answers:
            for alias in aliases:
                if pe.is_match_exact_normalized(answer, alias):
                    assert is_match(answer, alias), (answer, alias)

    def test_relabel_matches_label_convention(self):
        rows = [
            {"answer": "Paris", "gold_answers": ["Paris"]},
            {"answer": "London", "gold_answers": ["Paris"]},
        ]
        assert pe.relabel(rows, pe.is_match_exact_normalized).tolist() == [0, 1]


# ─────────────────────────────────────────────────────────────────────────────
# Regression: the real (non-synthetic) answer-stats schema
#
# compute_answer_stats stores the teacher-forced value under
# "mean_logprob_recomputed" and the cache JSON has no "mean_logprob" key at all:
# the stored mean_logprob from 02 lives on Split.stats. The synthetic bundle used
# to smuggle "mean_logprob" into the bundle, which hid the mismatch and made the
# real run die with KeyError: 'mean_logprob'.
# ─────────────────────────────────────────────────────────────────────────────
class TestRealAnswerStatsSchema:
    def test_synthetic_bundle_mirrors_the_real_schema(self):
        """The bundle carries exactly ANSWER_STATS_KEYS — and no mean_logprob."""
        _, bundles, _ = pe.make_synthetic_splits(sizes={"train": 10, "val": 6})
        for name, bundle in bundles.items():
            assert set(bundle["stats"]) == set(pe.ANSWER_STATS_KEYS), name
            assert "mean_logprob" not in bundle["stats"], name

    def test_synthetic_split_stats_keep_mean_logprob(self):
        """mean_logprob belongs to Split.stats and to the labeled rows."""
        splits, _bundles, _ = pe.make_synthetic_splits(sizes={"train": 10, "val": 6})
        for name, split in splits.items():
            assert set(split.stats) == {"mean_logprob", "first_token_maxprob",
                                        "n_tokens"}, name
            assert all("mean_logprob" in r for r in split.rows), name
            assert len(split.stats["mean_logprob"]) == len(split.rows)

    def test_answer_stats_profile_accepts_a_real_bundle(self):
        """The profile only needs the real keys, so it must work on one."""
        _, bundles, _ = pe.make_synthetic_splits(sizes={"train": 10, "val": 6})
        real_shaped = {"stats": dict(bundles["val"]["stats"]),
                       "vocab_size": bundles["val"]["vocab_size"]}
        profile = pe.answer_stats_profile(real_shaped["stats"],
                                          real_shaped["vocab_size"])
        n = len(real_shaped["stats"]["n_tokens"])
        assert profile["max_token_prob"].shape == (n,)
        assert profile["entropy_norm"].shape == (n,)
        assert profile["has_answer"].all()

    def test_scorer_views_runs_on_a_real_schema_bundle(self):
        """scorer_views must read mean_logprob from the Split, not the bundle."""
        splits, bundles, signal_layer = pe.make_synthetic_splits(
            sizes={"train": 40, "val": 30}
        )
        split = splits["val"]
        bundle = {"stats": dict(bundles["val"]["stats"]),
                  "vocab_size": bundles["val"]["vocab_size"]}
        assert "mean_logprob" not in bundle["stats"]

        probe, _ = pe.fit_probe(splits["train"].hidden(signal_layer),
                                splits["train"].y, 1.0, pe.SEED)
        views = pe.scorer_views(split, bundle, probe, signal_layer)

        assert set(views) == set(pe.SCORERS)
        n = len(split)
        for scorer, (risk, conf) in views.items():
            assert risk.shape == (n,), scorer
            assert conf.shape == (n,), scorer
            assert np.all(np.isfinite(risk)), scorer
            assert np.all(np.isfinite(conf)), scorer

    def test_length_norm_logprob_confidence_is_exp_of_stored_mean_logprob(self):
        """The baseline definition is unchanged: conf = exp(split mean_logprob)."""
        splits, bundles, signal_layer = pe.make_synthetic_splits(
            sizes={"train": 40, "val": 30}
        )
        split = splits["val"]
        bundle = {"stats": dict(bundles["val"]["stats"]),
                  "vocab_size": bundles["val"]["vocab_size"]}
        probe, _ = pe.fit_probe(splits["train"].hidden(signal_layer),
                                splits["train"].y, 1.0, pe.SEED)
        views = pe.scorer_views(split, bundle, probe, signal_layer)

        expected = np.clip(np.exp(split.stats["mean_logprob"]), 0.0, 1.0)
        assert views["length_norm_logprob"][1] == pytest.approx(expected)
        # and it really is the stored value, not the teacher-forced recomputation
        assert not np.allclose(split.stats["mean_logprob"],
                               bundle["stats"]["mean_logprob_recomputed"])

    def test_manual_check_csv_reads_mean_logprob_from_the_split(self, tmp_path):
        """The CSV export must not look for mean_logprob in the bundle."""
        test = pe.Split(
            "test",
            rows=[
                {"question": "Q0?", "gold_answers": ["gold0"], "answer": "gold0",
                 "mean_logprob": -0.25, "first_token_maxprob": 0.8, "n_tokens": 2,
                 "y": 0},
                {"question": "Q1?", "gold_answers": ["gold1"], "answer": "wrong1",
                 "mean_logprob": -1.75, "first_token_maxprob": 0.3, "n_tokens": 4,
                 "y": 1},
            ],
            acts=None,
            stats={
                "mean_logprob": np.array([-0.25, -1.75], dtype=np.float64),
                "first_token_maxprob": np.array([0.8, 0.3], dtype=np.float64),
                "n_tokens": np.array([2, 4], dtype=np.int64),
            },
            n_layers=2,
            d_model=4,
        )
        bundle = {
            "stats": {
                "mean_logprob_recomputed": np.array([-0.30, -1.70]),
                "max_token_prob": np.array([0.80, 0.30]),
                "min_token_prob": np.array([0.40, 0.10]),
                "mean_entropy": np.array([0.50, 1.50]),
                "n_tokens": np.array([2, 4], dtype=np.int64),
            },
            "vocab_size": SYNTHETIC_VOCAB,
        }
        path = tmp_path / "manual_check.csv"
        rows = pe.write_manual_check_csv(
            path, test, np.array([0, 1]), np.array([0.2, 0.9]),
            np.array([0, 1]), bundle,
        )
        assert len(rows) == 2

        with open(path, encoding="utf-8", newline="") as f:
            written = list(csv.reader(f))
        assert written[0] == pe.MANUAL_CHECK_COLUMNS
        header = {name: i for i, name in enumerate(written[0])}
        # mean_logprob is 02's stored value from the Split ...
        assert float(written[1][header["mean_logprob"]]) == pytest.approx(-0.25)
        assert float(written[2][header["mean_logprob"]]) == pytest.approx(-1.75)
        # ... while max_token_prob / mean_token_entropy / n_tokens are recomputed.
        assert float(written[1][header["max_token_prob"]]) == pytest.approx(0.80)
        assert float(written[1][header["mean_token_entropy"]]) == pytest.approx(0.50)
        assert int(written[2][header["n_tokens"]]) == 4


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end: 07 in NON-synthetic mode on tiny real-format artifacts
# ─────────────────────────────────────────────────────────────────────────────
class TestEndToEndRealFormat:
    def test_synthetic_tree_helper_is_self_consistent(self, tmp_path):
        fixtures = _write_real_format_artifacts(tmp_path)
        for name, s in fixtures["splits"].items():
            assert set(np.unique([r["y"] for r in s["rows"]])) == {0, 1}, name
            acts = np.load(str(fixtures["dirs"]["acts"] / f"{name}.npy"))
            assert acts.shape == (len(s["rows"]), n_layers, d_model), name
            assert acts.dtype == np.float16, name
        assert fixtures["val_auroc"] > 0.5

    def test_07_real_mode_writes_paper_metrics_and_manual_check(self, tmp_path):
        """No GPU, no model: the answer-stats cache is present, so nothing loads.

        This is the regression test for the KeyError: 'mean_logprob' crash — the
        same code path that failed on the real run, on artifacts that carry the
        real schema.
        """
        fixtures = _write_real_format_artifacts(tmp_path)
        dirs = fixtures["dirs"]
        out_dir = tmp_path / "out"

        cmd = [
            sys.executable, str(SCRIPT),
            "--quick",                      # 200 bootstrap resamples
            "--seeds", "42",                # one seed: keep the CPU test short
            "--layers", str(signal_layer),  # the probe's layer only
            "--manual_check_n", "3",
            "--label_noise_n", "4",
            "--out_dir", str(out_dir),
        ]
        assert "--synthetic" not in cmd, "this test must exercise the real path"

        env = dict(os.environ)
        env.update({
            "KWDK_DATA_DIR": str(dirs["data"]),
            "KWDK_ACTS_DIR": str(dirs["acts"]),
            "KWDK_MODELS_DIR": str(dirs["models"]),
            "KWDK_RESULTS_DIR": str(dirs["results"]),
        })
        proc = subprocess.run(
            cmd, cwd=str(ROOT), env=env, capture_output=True, text=True,
            timeout=900, check=False,
        )
        tail = "\n".join((proc.stdout or "").splitlines()[-40:])
        assert proc.returncode == 0, (
            f"07 exited {proc.returncode}\n--- stdout ---\n{tail}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
        assert "KeyError" not in (proc.stderr or "")

        metrics_path = out_dir / "paper_metrics.json"
        manual_path = out_dir / "manual_check.csv"
        assert metrics_path.exists(), tail
        assert manual_path.exists(), tail

        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

        assert metrics["meta"]["synthetic"] is False
        assert metrics["meta"]["quick_mode"] is True
        # Every answer-stats bundle came from the on-disk cache, so no model was
        # loaded and no GPU was touched — this is the real path, not the model path.
        for split in ["val", "test", "ood"]:
            assert metrics["meta"]["answer_stats_provenance"][split]["source"] == "cache"
        assert "from cache" in proc.stdout
        assert metrics["meta"]["n_test"] == len(fixtures["splits"]["test"]["rows"])
        assert metrics["meta"]["n_ood"] == len(fixtures["splits"]["ood"]["rows"])
        assert metrics["meta"]["probe_layer"] == signal_layer

        for split in ["test", "ood"]:
            for scorer in pe.SCORERS:
                block = metrics["scorers"][split][scorer]
                assert 0.0 <= block["auroc"] <= 1.0, (split, scorer)
                assert len(block["auroc_ci"]) == 2, (split, scorer)
                assert 0.0 <= block["ece"] <= 1.0, (split, scorer)

        with open(manual_path, encoding="utf-8", newline="") as f:
            written = list(csv.reader(f))
        assert written[0] == pe.MANUAL_CHECK_COLUMNS
        assert len(written) == 1 + 3

        # The exported mean_logprob must be 02's stored value from the labeled
        # rows — not the teacher-forced recomputation in the cache, which the
        # fixture keeps deliberately different.
        test_rows = fixtures["splits"]["test"]["rows"]
        cache_rows = json.loads(
            (dirs["acts"] / "answer_stats_test.json").read_text(encoding="utf-8")
        )["stats"]
        header = {name: i for i, name in enumerate(written[0])}
        for line in written[1:]:
            i = int(line[header["row_index"]])
            assert float(line[header["mean_logprob"]]) == pytest.approx(
                test_rows[i]["mean_logprob"], abs=1e-6
            )
            assert abs(test_rows[i]["mean_logprob"]
                       - cache_rows["mean_logprob_recomputed"][i]) > 1e-9
