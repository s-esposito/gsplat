"""The usual 3DGS loss, L1 + SSIM, with its gradient computed in one pass."""

import torch
from torch import Tensor

from . import _instantgs


def l1_ssim_loss(image: Tensor, target: Tensor, ssim_weight: float = 0.2) -> tuple[Tensor, Tensor, Tensor]:
    """(1 - ssim_weight) * L1 + ssim_weight * (1 - SSIM), with SSIM's 11x11 window kept inside the image.

    Args:
        image, target: [V, C, H, W] on the GPU, at least 11 pixels wide and high.

    Returns:
        [V] the loss of each view, differentiable with respect to the image, and its two terms, L1 and 1 - SSIM, which
        carry no gradient.
    """
    return _L1SSIM.apply(image, target, ssim_weight)


class _L1SSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, target, ssim_weight):
        _, C, H, W = image.shape
        if min(H, W) < 11:
            raise ValueError(f"SSIM's window is 11 pixels wide, the images are {W}x{H}")
        pixels, windows = C * H * W, C * (H - 10) * (W - 10)
        grad, sums = _instantgs.l1_ssim(image.float(), target.float(), (1 - ssim_weight) / pixels, -ssim_weight / windows)
        ctx.save_for_backward(grad)
        l1, dssim = sums[:, 0] / pixels, 1 - sums[:, 1] / windows
        ctx.mark_non_differentiable(l1, dssim)
        return (1 - ssim_weight) * l1 + ssim_weight * dssim, l1, dssim

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, *_):
        grad, = ctx.saved_tensors
        return grad * grad_loss[:, None, None, None], None, None
