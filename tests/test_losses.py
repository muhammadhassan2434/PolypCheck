
import torch

from src.polyp.losses import DiceBCELoss


def test_dice_bce_loss():
    loss_function = DiceBCELoss()

    logits = torch.randn(2, 1, 256, 256, requires_grad=True)

    targets = torch.randint(
        0, 2, (2, 1, 256, 256)
    ).float()

    loss = loss_function(logits, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0

    # Verify that gradients can flow back through the loss.
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
