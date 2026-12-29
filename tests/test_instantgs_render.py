"""InstantGS's renderer with gradients (gsplat/instantgs/render.py) against gsplat's. Needs BUILD_INSTANTGS=1."""

import pytest
import torch
import torch.nn.functional as F

from gsplat import rasterization

try:
    from gsplat.instantgs.render import Renderer
except ImportError:
    pytest.skip("gsplat.instantgs is not built", allow_module_level=True)

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

W, H = 321, 213  # odd, and not whole tiles


def scene(views, n=5000, size=0.06):
    g = torch.Generator("cuda").manual_seed(0)
    rand = lambda *s: torch.rand(*s, generator=g, device="cuda")
    means = (rand(n, 3) - 0.5) * torch.tensor([6.0, 4.0, 2.0], device="cuda") + torch.tensor([0, 0, 5.0], device="cuda")
    sh = torch.cat([rand(n, 1, 3) * 2 - 1, (rand(n, 15, 3) - 0.5) * 0.3], 1)
    gaussians = [means, rand(n, 4) - 0.5, ((rand(n, 3) * 1.3 + 1) * size).log(), rand(n) * 3 - 1, sh]
    viewmats = torch.eye(4, device="cuda").repeat(views, 1, 1)
    angle = torch.linspace(-0.2, 0.2, views)
    viewmats[:, 0, 0], viewmats[:, 0, 2] = angle.cos(), angle.sin()
    viewmats[:, 2, 0], viewmats[:, 2, 2] = -angle.sin(), angle.cos()
    viewmats[:, 0, 3] = torch.linspace(-0.5, 0.5, views)
    Ks = torch.tensor([[250.0, 0, W / 2], [0, 240.0, H / 2], [0, 0, 1]], device="cuda").repeat(views, 1, 1)
    return gaussians, viewmats, Ks, rand(views, 3, H, W)


def image_and_grads(render, gaussians, weight):
    leaves = [x.clone().requires_grad_() for x in gaussians]
    image = render(*leaves)
    return image.detach(), torch.autograd.grad((image * weight).mean(), leaves)


@pytest.mark.parametrize("views", [1, 3, 8])
@pytest.mark.parametrize("sh_degree", [0, 3])
@pytest.mark.parametrize("background", [(0.0, 0.0, 0.0), (1.0, 0.5, 0.2)])
@pytest.mark.parametrize("size", [0.06, 0.005])  # several pixels wide, and less than the pixel filter
def test_matches_gsplat(views, sh_degree, background, size):
    gaussians, viewmats, Ks, weight = scene(views, size=size)
    colour = torch.tensor(background, device="cuda")

    def gsplat_render(means, quats, scales, opacities, sh):
        return rasterization(means, quats, scales.exp(), opacities.sigmoid(), sh, viewmats, Ks, W, H, sh_degree=sh_degree,
                             near_plane=0.2, eps2d=0.1, rasterize_mode="antialiased", packed=False,
                             backgrounds=colour.repeat(views, 1))[0].permute(0, 3, 1, 2)

    renderer = Renderer(background, compact_box_mult=1.0, depth_scale=5.0)  # the box as wide as gsplat's
    ours, our_grads = image_and_grads(lambda *g: renderer(*g, viewmats, Ks, W, H, sh_degree), gaussians, weight)
    theirs, their_grads = image_and_grads(gsplat_render, gaussians, weight)
    assert ours.shape == (views, 3, H, W)
    assert (ours - theirs).abs().mean() < 2e-3
    assert renderer.visibility().shape == (views, len(gaussians[0]))
    for name, x, y in zip(("means", "quats", "scales", "opacities", "sh"), our_grads, their_grads):
        assert F.cosine_similarity(x.flatten(), y.flatten(), 0) > 0.999, name
        assert abs(x.norm() / y.norm() - 1) < 0.02, name


@pytest.mark.parametrize("views", [1, 3])
def test_screen_space_gradients_match_gsplat(views):
    gaussians, viewmats, Ks, weight = scene(views)
    leaves = [x.clone().requires_grad_() for x in gaussians]
    means, quats, scales, opacities, sh = leaves
    image, _, info = rasterization(means, quats, scales.exp(), opacities.sigmoid(), sh, viewmats, Ks, W, H, sh_degree=3,
                                   near_plane=0.2, eps2d=0.1, rasterize_mode="antialiased", packed=False, absgrad=True)
    theirs, = torch.autograd.grad((image.permute(0, 3, 1, 2) * weight).mean(), info["means2d"])

    renderer = Renderer(compact_box_mult=1.0, depth_scale=5.0)
    means2d = torch.zeros(views, len(means), 2, device="cuda", requires_grad=True)
    plain = image_and_grads(lambda *g: renderer(*g, viewmats, Ks, W, H), gaussians, weight)[1]
    loss = (renderer(*leaves, viewmats, Ks, W, H, means2d=means2d) * weight).mean()
    ours, *grads = torch.autograd.grad(loss, [means2d, *leaves])
    to_unit = torch.tensor([W / 2, H / 2], device="cuda")  # gsplat's are per pixel
    for x, y in ((ours, theirs), (means2d.absgrad, info["means2d"].absgrad)):
        y = y.reshape(x.shape) * to_unit
        assert F.cosine_similarity(x.flatten(), y.flatten(), 0) > 0.999
        assert abs(x.norm() / y.norm() - 1) < 0.02
    for x, y in zip(grads, plain):  # asking for them doesn't change the others
        assert torch.allclose(x, y, rtol=1e-3, atol=1e-7 + 1e-3 * y.abs().max().item())


def test_draws_again_when_the_scene_outgrows_its_buffers():
    """The renderer sizes its buffers by the draws before: much larger Gaussians need a second attempt."""
    gaussians, viewmats, Ks, weight = scene(2)
    renderer = Renderer(depth_scale=5.0)
    for _ in range(5):
        renderer(*gaussians, viewmats, Ks, W, H)
    large = [*gaussians[:2], gaussians[2] + 1.5, *gaussians[3:]]
    draw = lambda r: image_and_grads(lambda *g: r(*g, viewmats, Ks, W, H), large, weight)
    (image, grads), (fresh_image, fresh_grads) = draw(renderer), draw(Renderer(depth_scale=5.0))
    assert torch.allclose(image, fresh_image, atol=1e-3)
    for x, y in zip(grads, fresh_grads):
        assert F.cosine_similarity(x.flatten(), y.flatten(), 0) > 0.999


def test_backward_of_earlier_renders():
    """As in meta-training: several renders open, of different views and numbers of Gaussians, then one backward."""
    gaussians, viewmats, Ks, weight = scene(3)
    shared = Renderer(depth_scale=5.0)

    def grads(renderers):
        leaves = [x.clone().requires_grad_() for x in gaussians]
        loss, points2d = 0, []
        for k, renderer in enumerate(renderers):
            n, views = 5000 - 1000 * k, slice(0, 3 - k)
            points2d.append(torch.zeros(3 - k, n, 2, device="cuda", requires_grad=True))
            image = renderer(*(x[:n] * (1 + 0.01 * k) for x in leaves), viewmats[views], Ks[views], W, H,
                             means2d=points2d[-1])
            loss = loss + (image * weight[views]).mean()
        found = torch.autograd.grad(loss, [*leaves, *points2d])
        return [*found, *(x.absgrad for x in points2d)]

    for x, y in zip(grads([shared] * 3), grads([Renderer(depth_scale=5.0) for _ in range(3)])):
        assert torch.allclose(x, y, rtol=1e-3, atol=1e-7 + 1e-3 * y.abs().max().item())


def test_refuses_gaussians_changed_before_a_second_draw():
    gaussians, viewmats, Ks, _ = scene(1)
    renderer = Renderer(depth_scale=5.0)
    leaves = [x.clone().requires_grad_() for x in gaussians]
    first = renderer(*leaves, viewmats, Ks, W, H)
    renderer(*leaves, viewmats, Ks, W, H)
    with torch.no_grad():
        leaves[0] += 0.1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        first.sum().backward()


def test_refuses_a_shifted_centre():
    gaussians, viewmats, Ks, _ = scene(1)
    Ks[:, 0, 2] += 5
    with pytest.raises(ValueError, match="principal point"):
        Renderer(depth_scale=5.0)(*gaussians, viewmats, Ks, W, H)


@pytest.mark.parametrize("views", [1, 2])
def test_works_before_and_after_a_training_run(views):
    from test_instantgs import scene as training_scene
    from gsplat import instantgs

    gaussians, viewmats, Ks, _ = scene(views)
    renderer = Renderer(depth_scale=5.0)
    before = renderer(*gaussians, viewmats, Ks, W, H)
    init, train_views, train_Ks, images = training_scene()
    instantgs.train(*init, train_views, train_Ks, images)
    assert torch.allclose(renderer(*gaussians, viewmats, Ks, W, H), before, atol=1e-3)
