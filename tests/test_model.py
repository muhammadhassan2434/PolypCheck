
import torch
import torch.nn as nn

from src.polyp.model import build_model


def test_unet_output_shape():
    model = build_model(pretrained=False)
    model.eval()

    images = torch.randn(1, 3, 256, 256)

    with torch.inference_mode():
        output = model(images)

    assert output.shape == (1, 1, 256, 256)
    assert torch.isfinite(output).all()


def test_dropout_is_added_when_configured():
    model = build_model(
        pretrained=False,
        dropout_probability=0.2,
    )

    dropout_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.Dropout2d)
    ]

    assert len(dropout_layers) == 1
    assert dropout_layers[0].p == 0.2


def test_dropout_is_disabled_without_configuration():
    model = build_model(pretrained=False)

    dropout_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.Dropout2d)
    ]

    assert len(dropout_layers) == 0


def test_mc_dropout_produces_stochastic_predictions():
    model = build_model(
        pretrained=False,
        dropout_probability=0.2,
    )

    model.eval()

    # Enable only Dropout2d, keeping BatchNorm in evaluation mode.
    for module in model.modules():
        if isinstance(module, nn.Dropout2d):
            module.train()

    batch_norm_layers = [
        module
        for module in model.modules()
        if isinstance(module, nn.BatchNorm2d)
    ]

    assert batch_norm_layers
    assert all(not module.training for module in batch_norm_layers)

    images = torch.randn(1, 3, 256, 256)

    with torch.inference_mode():
        prediction_1 = model(images)
        prediction_2 = model(images)

    assert not torch.allclose(prediction_1, prediction_2)
