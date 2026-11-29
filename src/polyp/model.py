
import segmentation_models_pytorch as smp


def build_model(pretrained=True):
    """
    Build a U-Net with a ResNet34 encoder.

    Args:
        pretrained: If True, load ImageNet-pretrained encoder weights.

    Returns:
        U-Net segmentation model.
    """

    encoder_weights = "imagenet" if pretrained else None

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )

    return model
