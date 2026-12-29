"""InstantGS's training loop (gsplat/instantgs). Needs a build with BUILD_INSTANTGS=1."""

import pytest
import torch

from gsplat import rasterization

try:
    from gsplat import instantgs
except ImportError:
    pytest.skip("gsplat.instantgs is not built", allow_module_level=True)

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

W, H = 768, 512  # InstantGS refuses images whose quarter-size version is around 48x32


def render(means, quats, scales, opacities, sh, viewmats, Ks, sh_degree=None):
    out = rasterization(means, quats, scales, opacities, sh, viewmats, Ks, W, H, sh_degree=sh_degree, packed=False)[0]
    return out.permute(0, 3, 1, 2).clamp(0, 1)


def scene(views=10, n=3000):
    """Cameras side by side in front of a slab of coloured Gaussians, and their images."""
    g = torch.Generator("cuda").manual_seed(0)
    rand = lambda *s: torch.rand(*s, generator=g, device="cuda")
    means = (rand(n, 3) - 0.5) * torch.tensor([6.0, 4.0, 1.0], device="cuda") + torch.tensor([0, 0, 4.0], device="cuda")
    quats = torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(n, 1)
    colors = rand(n, 3)
    viewmats = torch.eye(4, device="cuda").repeat(views, 1, 1)
    viewmats[:, 0, 3] = torch.linspace(-0.5, 0.5, views)
    Ks = torch.tensor([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]], device="cuda").repeat(views, 1, 1)
    images = render(means, quats, torch.full((n, 3), 0.05, device="cuda"), torch.full((n,), 0.9, device="cuda"), colors,
                    viewmats, Ks)
    init = (means + 0.02 * torch.randn(n, 3, generator=g, device="cuda"), quats, torch.full((n, 3), 0.03, device="cuda").log(),
            torch.full((n,), 0.1, device="cuda").logit(), torch.full_like(colors, 0.5))
    return init, viewmats, Ks, (images * 255 + 0.5).byte()


def test_trains_and_leaves_the_input_alone():
    init, viewmats, Ks, images = scene()
    before = [x.clone() for x in init]
    held_out = torch.arange(len(images)) % 5 == 2
    for _ in range(2):  # a second scene in the same process
        out = instantgs.train(*init, viewmats[~held_out], Ks[~held_out], images[~held_out])
        n = len(out.means)
        assert [list(x.shape) for x in out[:5]] == [[n, 3], [n, 4], [n, 3], [n], [n, 16, 3]]
        assert all(torch.isfinite(x).all() for x in out[:5])
        pred = render(out.means, out.quats, out.scales.exp(), out.opacities.sigmoid(), out.sh, viewmats[held_out],
                      Ks[held_out], sh_degree=3)
        psnr = -10 * (pred - images[held_out] / 255).square().mean().log10()
        assert psnr > 25
    for x, y in zip(init, before):
        assert torch.equal(x, y)


def test_reading_the_gaussians_between_steps():
    init, viewmats, Ks, images = scene()
    trainer = instantgs.Trainer(*init, viewmats, Ks, images)
    errors = []
    for step in range(1, trainer.steps + 1):
        trainer.step()
        if step in (1, 200, 700, 760, trainer.steps):  # in the first steps, after a density step and in the average
            if step == trainer.steps:
                trainer.finish()
            out = trainer.gaussians()
            assert len(out.means) == len(trainer)
            pred = render(out.means, out.quats, out.scales.exp(), out.opacities.sigmoid(), out.sh, viewmats, Ks, sh_degree=3)
            errors.append((pred - images / 255).square().mean().item())
    assert errors[0] > errors[1] > errors[-1] and errors[-1] < 10 ** -2.5
    with pytest.raises(RuntimeError, match="999 steps"):
        trainer.step()


def test_refuses_what_it_would_get_wrong():
    init, viewmats, Ks, images = scene(views=3)
    with pytest.raises(ValueError, match="uint8"):
        instantgs.train(*init, viewmats, Ks, images / 255)
    shifted = Ks.clone()
    shifted[:, 0, 2] += 10
    with pytest.raises(ValueError, match="principal point"):
        instantgs.train(*init, viewmats, shifted, images)
    with pytest.raises(ValueError, match="spread"):
        instantgs.train(*init, viewmats[:1].repeat(3, 1, 1), Ks, images)


def test_draws_every_view_once_per_pass():
    import random

    plan = [(4, 0)] * 12
    batches = instantgs._draw_batches(plan, 10, random.Random(0))
    assert [step for step, _ in batches] == list(range(1, 11))
    drawn = [row for _, batch in batches for row in batch]
    assert all(len(set(batch)) == 4 for _, batch in batches)
    assert all(drawn.count(row) == 4 for row in range(10))
    assert all(len(b) == 3 for _, b in instantgs._draw_batches(plan, 3, random.Random(0)))
