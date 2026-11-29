
import torch

from src.polyp.model import build_model


def test_unet_output_shape():
    model = build_model(pretrained=False)
    model.eval()

    # Simulate one RGB image.
    images = torch.randn(1, 3, 256, 256)

    with torch.inference_mode():
        output = model(images)

    assert output.shape == (1, 1, 256, 256)
    assert torch.isfinite(output).all()
