"""InstantGS's renderer with gradients, without its training loop."""

import torch
from torch import Tensor

from . import _instantgs


class Renderer:
    """Renders batches of up to 8 views of raw Gaussians, differentiable with respect to the Gaussians.

    It keeps the state of its last draw only: the backward of an earlier one draws it again first. That needs the
    Gaussians as they were, so don't change them in place before the backward. As in InstantGS's training, SH bands 1 to
    3 are rounded to 8 bits, and the near plane (0.2) and pixel filter (a variance of 0.1) are fixed. Unlike there, the
    gradients include the opacity's compensation for that filter.

    Args:
        background: [3]. compact_box_mult: how far a Gaussian's box reaches, 0.25 in InstantGS's Mip-NeRF 360 settings.
        depth_scale: the scene's extent. It sets the precision of the depth sorting.
    """

    def __init__(self, background=(0.0, 0.0, 0.0), compact_box_mult: float = 0.25, depth_scale: float = 1.0):
        self._engine = _instantgs.Renderer(torch.tensor(background, dtype=torch.float32), compact_box_mult, depth_scale)
        self._draws = 0

    def __call__(self, means: Tensor, quats: Tensor, scales: Tensor, opacities: Tensor, sh: Tensor, viewmats: Tensor,
                 Ks: Tensor, width: int, height: int, sh_degree: int = 3, means2d: Tensor | None = None) -> Tensor:
        """Images [V, 3, H, W] on the GPU.

        Args:
            means: [N, 3]. quats: [N, 4] wxyz. scales: [N, 3] log. opacities: [N] logit. sh: [N, 16, 3].
            viewmats: [V, 4, 4] world to camera. Ks: [V, 3, 3] in pixels.
            means2d: [V, N, 2] or [1, V, N, 2], values unused. Its gradient is that of the projected means, and backward
                also puts the sum over the pixels of that gradient's absolute value in means2d.absgrad. As gsplat's, but
                for positions in [-1, 1] across the image instead of pixels: W / 2 and H / 2 times larger.
        """
        viewmats, Ks = viewmats.detach().float(), Ks.detach().float()
        focal_and_centre = torch.stack([Ks[:, 0, 0], Ks[:, 1, 1], Ks[:, 0, 2], Ks[:, 1, 2]]).cpu()
        focal, off_centre = focal_and_centre[:2], focal_and_centre[2:] - torch.tensor([[width / 2], [height / 2]])
        tan_x, tan_y = (width / (2 * focal[0])).tolist(), (height / (2 * focal[1])).tolist()
        centres = -(viewmats[:, :3, :3].transpose(1, 2) @ viewmats[:, :3, 3:])[..., 0]
        if off_centre.abs().max() > 0.01:
            # The engine puts the principal point at the image's centre. Shearing the view moves it, exactly
            shear = (off_centre / focal).T[..., None].to(viewmats)
            viewmats = torch.cat([viewmats[:, :2] + shear * viewmats[:, 2:3], viewmats[:, 2:]], 1)
        cameras = (viewmats.transpose(1, 2).contiguous(), centres.contiguous(), tan_x, tan_y, width, height, sh_degree)
        return _Render.apply(self, cameras, means, quats, scales, opacities, sh, means2d)

    def _draw(self, cameras, gaussians) -> Tensor:
        """[V, 3, ceil(H / 2), W, 2]: the last axis holds two rows of pixels."""
        self._draws += 1
        self._points = len(gaussians[0])
        return self._engine.forward(*gaussians, *cameras)

    def visibility(self) -> Tensor:
        """[V, N] bool: the Gaussians each view of the last draw kept, neither culled nor off the image."""
        words = self._engine.visibility()
        bits = (words[..., None] >> torch.arange(32, dtype=torch.int32, device=words.device)) & 1
        return bits.bool().flatten(1)[:, :self._points]


class _Render(torch.autograd.Function):
    @staticmethod
    def forward(ctx, renderer, cameras, means, quats, scales, opacities, sh, means2d):
        gaussians = means, quats, scales, opacities, sh
        pixels = renderer._draw(cameras, gaussians)
        ctx.save_for_backward(*gaussians)
        ctx.renderer, ctx.draw, ctx.cameras, ctx.means2d = renderer, renderer._draws, cameras, means2d
        return pixels.transpose(3, 4).flatten(2, 3)[:, :, :cameras[5]].float()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        if ctx.draw != ctx.renderer._draws:
            ctx.renderer._draw(ctx.cameras, ctx.saved_tensors)
            ctx.draw = ctx.renderer._draws
        views, channels, height, width = grad.shape
        # Half precision needs the scale: a mean's gradient is around one over the number of pixels
        grad = grad * _instantgs.pixel_gradient_scale(height * width)
        if height % 2:
            grad = torch.cat([grad, torch.zeros_like(grad[:, :, :1])], 2)
        grad = grad.unflatten(2, (-1, 2)).transpose(3, 4).half().contiguous()
        if ctx.means2d is None:
            return None, None, *ctx.renderer._engine.backward(grad, False), None
        *grads, grad2d, absgrad = ctx.renderer._engine.backward(grad, True)
        visible = ctx.renderer.visibility()[..., None]
        ctx.means2d.absgrad = (absgrad * visible).view(ctx.means2d.shape)
        return None, None, *grads, (grad2d * visible).view(ctx.means2d.shape)
