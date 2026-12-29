"""InstantGS's training loop on given Gaussians, cameras and images. See README.md for its origin and how to build it."""

import math
import random
from dataclasses import dataclass, field
from typing import List, NamedTuple

import torch
from torch import Tensor

from .schedule import training_schedule

try:
    from . import _instantgs
except ImportError as e:
    raise ImportError("gsplat.instantgs is not built: install gsplat with BUILD_INSTANTGS=1") from e


@dataclass
class InstantGSConfig:
    """InstantGS's options and defaults, with the loss and box of its Mip-NeRF 360 settings. It runs iterations - 1 steps."""

    iterations: int = 1000
    sh_degree_iterations: List[int] = field(default_factory=lambda: [150, 350, 550])
    res_downscales: List[float] = field(default_factory=lambda: [4.0, 2.0])
    res_downscale_until_iter: List[int] = field(default_factory=lambda: [400, 600])
    batch_sizes: List[int] = field(default_factory=lambda: [4, 2])
    batch_size_until_iter: List[int] = field(default_factory=lambda: [800])
    # Learning rates
    position_lr_init: float = 0.00016
    position_lr_final: float = 5e-06
    feature_lr: float = 0.0025
    feature_rest_lr: float = 0.00065
    opacity_lr: float = 0.05
    scaling_lr_init: float = 0.04
    scaling_lr_final: float = 0.01
    rotation_lr_init: float = 0.004
    rotation_lr_final: float = 0.002
    # Adam
    adam_beta1: float = 0.6
    adam_beta2: float = 0.9985
    adam_eps: float = 1e-8
    sparse_adam_from_iter: int = 0
    ema_decay: float = 0.98
    # Loss
    lambda_dssim: float = 0.65
    lambda_l2: float = 6.0
    lambda_opacity_entropy: float = 0.03
    opacity_entropy_window: int = 100
    opacity_entropy_stride: int = 2
    lambda_scale_reg: float = 1e-07
    # Long-axis splits
    densification_interval: int = 40
    densify_from_iter: int = 60
    densify_until_iter: int = 700
    densify_grad_abs_threshold: float = 0.0005
    densify_grad_consistency_threshold_mult: float = 1.5
    densify_prune_min_opacity: float = 0.005
    densify_child_shrink: float = 0.45
    densify_child_offset: float = 1.0
    densify_child_opacity_scale: float = 0.8
    # Structure steps
    structure_densification_interval: int = 200
    opacity_reset_after_structure_densify: int = 50
    opacity_reset_decay: float = 0.9
    structure_grad_threshold: float = 0.0002
    structure_grad_abs_threshold: float = 0.0002
    percent_dense: float = 0.001
    importance_score_threshold: float = 0.5
    split_ratio_threshold: float = 0.8
    split_ratio_grad_threshold: float = 1e-05
    structure_child_scale_power: float = 1.0
    structure_child_opacity_scale: float = 1.0
    prune_ratio_threshold: float = 0.8
    prune_min_opacity: float = 0.05
    prune_max_scale: float = 0.0
    prune_iterations: List[int] = field(default_factory=lambda: [500, 750])
    optimizer_prune_fraction: float = 0.25
    # Evidence of the image's detail
    probe_radius: float = 1.0
    probe_split_ratio_threshold: float = 0.6
    probe_loss_ratio_threshold: float = 0.7
    freq_stats_interval: int = 20
    freq_opacity_threshold: float = 0.4
    freq_transmittance_threshold: float = 0.9
    eta_high_threshold: float = 0.75
    eta_low_threshold: float = 0.1
    # Scene
    compact_box_mult: float = 0.25
    sample_bbox_faces: bool = True  # add 6x256 faint Gaussians on the faces of the points' bounding box
    initial_capacity: int = 2_000_000


class InstantGSResult(NamedTuple):
    means: Tensor  # [N, 3]
    quats: Tensor  # [N, 4] wxyz, not normalized
    scales: Tensor  # [N, 3] log
    opacities: Tensor  # [N] logit
    sh: Tensor  # [N, 16, 3]


def _draw_batches(plan, views: int, rng: random.Random):
    """The views of every step: passes over all of them in random order, no view twice in a step."""
    shuffled = lambda: rng.sample(range(views), views)
    left = shuffled()
    batches = []
    for step in range(1, len(plan) - 1):
        batch = []
        while len(batch) < min(plan[step][0], views):
            row = next((r for r in reversed(left) if r not in batch), None)
            if row is None:
                left = shuffled() + left
                continue
            left.remove(row)
            batch.append(row)
        batches.append((step, batch))
    return batches


def _cameras(cfg, schedule, viewmats: Tensor, Ks: Tensor, images: Tensor, rng: random.Random):
    """The arguments of TrainingState.prepare: the cameras of every step, the cameras in use and all their transforms."""
    upload = _instantgs.camera_upload
    views, _, height, width = images.shape
    viewmats = viewmats.double().cpu()
    stacked, poses = upload.upload_camera_transforms(
        viewmats[:, :3, :3].transpose(1, 2).contiguous().numpy(), viewmats[:, :3, 3].contiguous().numpy())
    levels = [upload.upload_camera_images(list(images))]
    levels += upload.downscale_camera_images(
        [(stack, index) for stack, _, index in levels[0]], [scale for scale, _ in schedule.resolution_schedule])
    tan = torch.stack([width / (2 * Ks[:, 0, 0]), height / (2 * Ks[:, 1, 1])], 1).tolist()

    batches, used = [], {}
    for step, batch in _draw_batches(schedule.iteration_plan, views, rng):
        level = schedule.iteration_plan[step][1]
        batches.append((step, [used.setdefault((level, row), len(used)) for row in batch]))
    cameras = []
    for level, row in used:
        stack, image, index = levels[level][row]
        cameras.append(_instantgs.Camera(row, *image.shape[-2:], *poses[row], *tan[row], stack, index, image))
    return batches, cameras, stacked


class Trainer:
    """InstantGS's training of one scene, step by step: call step() `steps` times, then finish() and release().

    One trainer at a time: the engine keeps state per process.

    Args:
        means: [N, 3]. quats: [N, 4] wxyz. scales: [N, 3] log. opacities: [N] logit. colors: [N, 3] in [0, 1].
        viewmats: [V, 4, 4] world to camera, OpenCV. Ks: [V, 3, 3] in pixels, the principal point at the centre.
        images: [V, 3, H, W] uint8.
        seed: of the views' order and the engine's sampling.
    """

    @torch.no_grad()
    def __init__(self, means: Tensor, quats: Tensor, scales: Tensor, opacities: Tensor, colors: Tensor,
                 viewmats: Tensor, Ks: Tensor, images: Tensor, cfg: InstantGSConfig = None, seed: int = 0):
        cfg = cfg or InstantGSConfig()
        views, channels, height, width = images.shape
        if images.dtype != torch.uint8 or channels != 3:
            raise ValueError(f"images must be uint8 [V, 3, H, W], got {images.dtype} {list(images.shape)}")
        if not torch.allclose(Ks[:, :2, 2].cpu().double(), torch.tensor([width / 2, height / 2]).double(), atol=0.5):
            raise ValueError("InstantGS needs the principal point at the image's centre")
        centers = torch.linalg.inv(viewmats.double())[:, :3, 3]
        extent = 1.1 * (centers - centers.mean(0)).norm(dim=-1).max().item()
        if extent == 0:
            raise ValueError("InstantGS scales its steps by the cameras' spread, which is 0 here")

        torch.cuda.synchronize()
        _instantgs.device.reset_rasterizer_state()
        model = _instantgs.gaussian_model
        points = means.detach().float().cpu().contiguous()
        self._params = model.point_cloud_parameters(points, colors.detach().float().cpu().contiguous(), opacity=0.1,
                                                    sh_c0=0.5 / math.sqrt(math.pi))
        params = self._params
        for own, given in ((params.rotation, quats), (params.scaling, scales), (params.opacity, opacities)):
            own.copy_(given.reshape(own.shape))

        schedule = training_schedule(cfg)
        lrs = lambda a, b: [a ** (1 - t / cfg.iterations) * b ** (t / cfg.iterations) for t in range(cfg.iterations + 1)]
        self._density_steps = schedule.density_iterations
        events = self._density_steps.values()
        structure = any(e.structure_densify for e in events)
        storage = model.create_training_storage(
            params, cfg, structure=structure, densification=structure or any(e.long_axis_split for e in events),
            initial_capacity=cfg.initial_capacity,
            xyz_lr=lrs(cfg.position_lr_init * extent, cfg.position_lr_final * extent),
            scaling_lr=lrs(cfg.scaling_lr_init, cfg.scaling_lr_final),
            rotation_lr=lrs(cfg.rotation_lr_init, cfg.rotation_lr_final))
        storage.add_initial_gaussians(0, sample_bbox_faces=cfg.sample_bbox_faces, points=points.T.contiguous())
        batches, cameras, stacked = _cameras(cfg, schedule, viewmats, Ks, images, random.Random(seed))
        self._state = _instantgs.TrainingState.prepare(
            storage, _instantgs.ActiveShDegree(0), torch.zeros(3, device="cuda"), (0.0, 0.0, 0.0), extent, cfg,
            schedule.compile(cfg, extent), seed, 0.01 ** 2, 0.03 ** 2, batches, cameras, stacked)
        self.steps = cfg.iterations - 1
        self.steps_done = 0

    def __len__(self) -> int:
        """The current number of Gaussians."""
        return len(self._params.xyz)

    def step(self) -> None:
        """One Adam step, and the density control due after it. It doesn't wait for the GPU."""
        if self.steps_done == self.steps:
            raise RuntimeError(f"the schedule ends after {self.steps} steps")
        self.steps_done += 1
        self._state.train_step(self.steps_done)
        if self.steps_done in self._density_steps:
            self._state.densify_and_prune(self.steps_done)

    @torch.no_grad()
    def gaussians(self) -> InstantGSResult:
        """A copy of the current Gaussians."""
        if self._state is not None:
            _instantgs.settle(self._state)
        params = self._params
        return InstantGSResult(params.xyz.clone(), params.rotation.clone(), params.scaling.clone(),
                               params.opacity.flatten().clone(),
                               _instantgs.gaussian_model.features(params, include_dc=True))

    def finish(self) -> None:
        """After the last step: put the averages of opacity and scale in place and wait for the GPU. InstantGS's own
        training time ends here."""
        self._state.finalize_training()

    def release(self) -> None:
        """After finish(): free the training buffers. The Gaussians stay."""
        self._state.release_buffers()
        self._state = None


def train(*args, **kwargs) -> InstantGSResult:
    """Train a scene with InstantGS. Takes the Trainer's arguments."""
    trainer = Trainer(*args, **kwargs)
    for _ in range(trainer.steps):
        trainer.step()
    trainer.finish()
    trainer.release()
    return trainer.gaussians()
