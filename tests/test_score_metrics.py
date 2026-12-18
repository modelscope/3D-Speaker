import numpy as np
import pytest

from speakerlab.utils.score_metrics import compute_eer, compute_pmiss_pfa_rbst


@pytest.mark.parametrize('labels, expected', [([0, 1], 0.), ([1, 0], 1.)])
def test_eer_at_first_threshold(labels, expected):
    scores = np.array([0.1, 0.9])
    fnr, fpr = compute_pmiss_pfa_rbst(scores, np.array(labels))
    assert compute_eer(fnr, fpr) == expected
    assert compute_eer(fnr, fpr, scores) == (expected, 0.1)


def test_eer_between_thresholds():
    fnr = np.array([0., 0.5, 1.])
    fpr = np.array([0.5, 0., 0.])
    assert compute_eer(fnr, fpr) == pytest.approx(0.25)
