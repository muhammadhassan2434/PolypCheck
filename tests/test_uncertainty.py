
import torch
import torch.nn as nn

from src.polyp.evaluate_uncertainty import (
    calculate_image_metrics,
    calculate_uncertainty,
    enable_dropout_only,
    safe_correlation,
)


def test_uncertainty_output_shapes():
    logits_samples = torch.randn(5, 2, 1, 16, 16)

    results = calculate_uncertainty(logits_samples)

    for value in results.values():
        assert value.shape == (2, 1, 16, 16)


def test_predictive_variance_is_nonnegative():
    logits_samples = torch.randn(5, 1, 1, 8, 8)

    results = calculate_uncertainty(logits_samples)

    assert torch.all(results["predictive_variance"] >= 0)


def test_mutual_information_is_nonnegative():
    logits_samples = torch.randn(10, 1, 1, 8, 8)

    results = calculate_uncertainty(logits_samples)

    assert torch.all(results["mutual_information"] >= 0)


def test_uncertainty_is_zero_for_identical_predictions():
    logits = torch.randn(1, 1, 1, 8, 8)
    logits_samples = logits.repeat(5, 1, 1, 1, 1)

    results = calculate_uncertainty(logits_samples)

    assert torch.allclose(
        results["predictive_variance"],
        torch.zeros_like(results["predictive_variance"]),
    )

    assert torch.allclose(
        results["mutual_information"],
        torch.zeros_like(results["mutual_information"]),
        atol=1e-6,
    )


def test_dropout_enabled_without_changing_batchnorm():
    model = nn.Sequential(
        nn.BatchNorm2d(3),
        nn.Dropout2d(p=0.2),
    )

    enable_dropout_only(model)

    assert model[0].training is False
    assert model[1].training is True


def test_perfect_segmentation_metrics():
    target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    prediction = target.clone()

    metrics = calculate_image_metrics(prediction, target)

    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_spearman_correlation():
    uncertainty = [0.1, 0.2, 0.3, 0.4, 0.5]
    error_rates = [0.05, 0.1, 0.2, 0.3, 0.4]

    result = safe_correlation(
        uncertainty,
        error_rates,
        method="spearman",
    )

    assert abs(result["coefficient"] - 1.0) < 1e-9
    assert result["p_value"] is not None
