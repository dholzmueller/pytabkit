import math

import numpy as np
import pytest
import sklearn
import torch

from pytabkit.models.training.metrics import Metrics


def test_pinball():
    torch.manual_seed(0)
    y_pred = torch.randn(100)[:, None]
    y = torch.randn(100)[:, None]
    loss = Metrics.apply(y_pred, y, 'pinball(0.95)').item()
    sklearn_loss = sklearn.metrics.mean_pinball_loss(y.numpy(), y_pred.numpy(), alpha=0.95)
    assert np.isclose(loss, sklearn_loss)


@pytest.mark.parametrize(
    ('metric_name', 'imbalanced_score'),
    [
        ('n_cross_entropy', math.log(2) / (-0.75 * math.log(0.75) - 0.25 * math.log(0.25))),
        ('n_brier', 4 / 3),
    ],
)
def test_normalized_classification_metrics_with_batched_labels(metric_name, imbalanced_score):
    y_pred = torch.zeros((2, 4, 2), device='cpu')
    y = torch.tensor([[[0], [0], [0], [1]], [[0], [0], [1], [1]]], device='cpu')

    scores = Metrics.apply(y_pred, y, metric_name)

    # Uniform predictions match the empirical baseline only for the balanced labels.
    torch.testing.assert_close(scores, torch.tensor([imbalanced_score, 1.0], device='cpu'))
