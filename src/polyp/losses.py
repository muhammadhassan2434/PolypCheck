
import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1e-6):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        # BCE expects raw logits, not sigmoid probabilities.
        bce_loss = self.bce(logits, targets)

        # Convert logits into probabilities for Dice calculation.
        probabilities = torch.sigmoid(logits)

        # Calculate Dice separately for each image in the batch.
        probabilities = probabilities.flatten(start_dim=1)
        targets = targets.flatten(start_dim=1)

        intersection = (probabilities * targets).sum(dim=1)

        denominator = (
            probabilities.sum(dim=1) + targets.sum(dim=1)
        )

        dice_score = (
            (2.0 * intersection + self.smooth)
            / (denominator + self.smooth)
        )

        dice_loss = 1.0 - dice_score.mean()

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )
