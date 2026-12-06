"""Common AICc fixture: 20 informative observations and two fitted growth parameters."""
import math

import numpy as np
import pytest
from spatialwavepredict.aicc import getAICc, criterion_labels
from spatialwavepredict.weight_rules import write_ensemble_weights
from spatialwavepredict.scores import spatialWaveEnsembleWeights


@pytest.mark.parametrize("method", [0, 1, 3, 4, 5, 6, 2])
def test_ranking_components(method, tmp_path):
    adjust = 3 if method in (1, 2, 3, 4, 5) else 0
    score, raw_first, raw_second, k, *_ = getAICc(method, method, 1, 3, 1, 40, 21, 0, adjust)
    expected_k = 2 + {0: 1, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 1}[method]
    penalty = 2 * expected_k + 2 * expected_k * (expected_k + 1) / (20 - expected_k - 1)
    fit = {0: 20 * (math.log(2) + math.log(2 * math.pi) + 1),
           6: 40 * (math.log(4) + 1)}.get(method, 86)
    assert k == expected_k
    assert score == pytest.approx(fit + penalty)
    np.testing.assert_allclose([raw_first, raw_second], [fit, penalty])
    labels = criterion_labels(method)
    assert labels.fit_term == ("twice_adjusted_pearson_chi2" if method == 2 else "neg2_log_likelihood")


@pytest.mark.parametrize("code, rule", [(0, "exponential_pearson_score"), (1, "exponential_pearson_score"),
                                         (-1, "equal"), (2, "inverse_calibration_wis"), (3, "softmax_calibration_wis")])
def test_pearson_weight_audit(tmp_path, code, rule):
    import csv

    scores = np.array([10.0, 12.0])
    ranks = np.column_stack((np.ones((2, 3)), scores))
    weights = spatialWaveEnsembleWeights(code, ranks, [1, 2], [2, 3])
    if code in (0, 1):
        np.testing.assert_allclose(weights, np.array([1, math.exp(-1)]) / (1 + math.exp(-1)))
    path = tmp_path / "weights.csv"
    write_ensemble_weights(path, [1, 2], code, weights, scores, [2, 3], 2)
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["weight_rule"] == rule and "aicc" not in row for row in rows)
    np.testing.assert_allclose([float(row["penalized_pearson_chi2"]) for row in rows], scores)
