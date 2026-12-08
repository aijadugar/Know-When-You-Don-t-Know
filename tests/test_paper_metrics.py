"""tests/test_paper_metrics.py — hand-computed checks for 07's metric functions.

Every expected value below is derived by hand in the docstring/comment of the
test, so a failure means the implementation (not the expectation) moved.

Run with:  python -m pytest tests/test_paper_metrics.py -v
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_paper_module():
    """Import 07_paper_experiments.py (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location(
        "paper_experiments", ROOT / "07_paper_experiments.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pe = _load_paper_module()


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
