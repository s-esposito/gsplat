"""gsplat.instantgs.loss against a plain PyTorch L1 + SSIM. Needs BUILD_INSTANTGS=1."""

import pytest
import torch
import torch.nn.functional as F

try:
    from gsplat.instantgs.loss import l1_ssim_loss
except ImportError:
    pytest.skip("gsplat.instantgs is not built", allow_module_level=True)

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)


def reference(x, y, ssim_weight):
    offsets = torch.arange(11, device="cuda", dtype=x.dtype) - 5
    w = (-offsets.square() / (2 * 1.5**2)).exp()
    w = w / w.sum()
    blur = lambda t: F.conv2d(t.flatten(0, 1)[:, None], (w[:, None] * w)[None, None])[:, 0].unflatten(0, t.shape[:2])
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    ssim = (2 * mx * my + 1e-4) * (2 * sxy + 9e-4) / ((mx * mx + my * my + 1e-4) * (sxx + syy + 9e-4))
    l1, dssim = (x - y).abs().mean((1, 2, 3)), 1 - ssim.mean((1, 2, 3))
    return (1 - ssim_weight) * l1 + ssim_weight * dssim, l1, dssim


# Below, at and above the kernel's strips of 108 x 192 pixels
@pytest.mark.parametrize("views, height, width", [(1, 11, 11), (2, 192, 108), (3, 193, 109), (8, 411, 618)])
@pytest.mark.parametrize("ssim_weight", [0.2, 1.0])
def test_matches_pytorch(views, height, width, ssim_weight):
    g = torch.Generator("cuda").manual_seed(0)
    rand = lambda *s: torch.rand(*s, generator=g, device="cuda")
    y = F.interpolate(rand(views, 3, 8, 8), (height, width), mode="bicubic").clamp(0, 1)
    x = (y + 0.1 * rand(views, 3, height, width) - 0.03).requires_grad_()
    per_view = torch.arange(1.0, views + 1, device="cuda")
    ours = l1_ssim_loss(x, y, ssim_weight)
    grad, = torch.autograd.grad((ours[0] * per_view).sum(), x)
    x64 = x.detach().double().requires_grad_()
    theirs = reference(x64, y.double(), ssim_weight)
    grad64, = torch.autograd.grad((theirs[0] * per_view).sum(), x64)
    for a, b in zip(ours, theirs):
        assert torch.allclose(a.double(), b, rtol=1e-4)
    assert (grad - grad64).norm() / grad64.norm() < 1e-3
