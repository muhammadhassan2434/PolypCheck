
import torch


def calculate_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    """
    Calculate mean per-image Dice and IoU scores.

    Args:
        logits: Raw model predictions, shape (B, 1, H, W).
        targets: Binary ground-truth masks, shape (B, 1, H, W).
        threshold: Probability threshold for binary predictions.
        smooth: Small value to avoid division by zero.

    Returns:
        Dictionary containing mean Dice and IoU.
    """

    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= threshold).float()

    predictions = predictions.flatten(start_dim=1)
    targets = targets.float().flatten(start_dim=1)

    intersection = (predictions * targets).sum(dim=1)

    prediction_sum = predictions.sum(dim=1)
    target_sum = targets.sum(dim=1)

    union = prediction_sum + target_sum - intersection

    dice = (
        (2.0 * intersection + smooth)
        / (prediction_sum + target_sum + smooth)
    )

    iou = (
        (intersection + smooth)
        / (union + smooth)
    )

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
    }
