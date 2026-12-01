
import torch.nn as nn
import segmentation_models_pytorch as smp


def build_model(pretrained=True, dropout_probability=0.0):
    """
    Build a U-Net with a ResNet34 encoder.

    Args:
        pretrained: If True, load ImageNet-pretrained encoder weights.
        dropout_probability: Spatial dropout probability before the
            segmentation head. Zero disables dropout.

    Returns:
        U-Net segmentation model.
    """

    if not 0.0 <= dropout_probability < 1.0:
        raise ValueError("dropout_probability must be in [0.0, 1.0).")

    encoder_weights = "imagenet" if pretrained else None

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )

    if dropout_probability > 0.0:
        original_segmentation_head = model.segmentation_head

        model.segmentation_head = nn.Sequential(
            nn.Dropout2d(p=dropout_probability),
            original_segmentation_head,
        )

    return model
