
import torch

from src.polyp.metrics import calculate_metrics


def test_perfect_prediction():
    targets = torch.zeros(2, 1, 16, 16)
    targets[:, :, 4:12, 4:12] = 1.0

    # Logits of +10 predict foreground; -10 predict background.
    logits = torch.where(
        targets == 1,
        torch.tensor(10.0),
        torch.tensor(-10.0),
    )

    metrics = calculate_metrics(logits, targets)

    assert metrics["dice"] > 0.999
    assert metrics["iou"] > 0.999


def test_completely_wrong_prediction():
    targets = torch.zeros(1, 1, 16, 16)
    targets[:, :, 4:12, 4:12] = 1.0

    logits = torch.where(
        targets == 1,
        torch.tensor(-10.0),
        torch.tensor(10.0),
    )

    metrics = calculate_metrics(logits, targets)

    assert metrics["dice"] < 0.001
    assert metrics["iou"] < 0.001


def test_metrics_are_between_zero_and_one():
    logits = torch.randn(2, 1, 16, 16)
    targets = torch.randint(0, 2, (2, 1, 16, 16)).float()

    metrics = calculate_metrics(logits, targets)

    assert 0.0 <= metrics["dice"] <= 1.0
    assert 0.0 <= metrics["iou"] <= 1.0
