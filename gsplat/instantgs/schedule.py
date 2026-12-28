import bisect
from enum import IntEnum
from typing import NamedTuple


class DensityEvent(NamedTuple):
    structure_densify: bool
    long_axis_split: bool
    reset: bool
    prune: bool


class TrainingSchedule(NamedTuple):
    resolution_schedule: tuple[tuple[float, int], ...]
    sh_degrees: dict[int, int]
    density_iterations: dict[int, DensityEvent]
    iteration_plan: list[tuple[int, int]]

    def compile(self, opt, extent):
        events = self.density_iterations
        structure_until = max((i for i, event in events.items() if event.structure_densify), default=-1)
        densification_until = max(
            (i for i, event in events.items() if event.structure_densify or event.long_axis_split), default=-1)
        selection = StructureSelection(
            opt.split_ratio_grad_threshold, opt.split_ratio_threshold, opt.prune_ratio_threshold,
            opt.structure_grad_threshold, opt.structure_grad_abs_threshold, opt.percent_dense * extent,
            opt.importance_score_threshold)
        density = DensitySettings(
            StructureDensity(selection, opt.probe_split_ratio_threshold, opt.probe_loss_ratio_threshold,
                             opt.structure_child_opacity_scale, opt.structure_child_scale_power),
            LongAxisDensity(opt.densify_grad_abs_threshold * opt.densify_grad_consistency_threshold_mult,
                            opt.densify_child_shrink, opt.densify_child_opacity_scale, opt.densify_child_offset,
                            opt.densify_prune_min_opacity),
            opt.opacity_reset_decay, structure_until, densification_until,
            opt.prune_min_opacity, opt.prune_max_scale * extent)

        last_iteration = len(self.iteration_plan) - 1
        tail = max(1, opt.densify_until_iter, max((i for i, event in events.items() if event.prune), default=-1))
        tail_start = tail if opt.ema_decay > 0 and tail < last_iteration else -1
        window_steps = last_iteration - 1 - tail_start if tail_start >= 0 else 0
        optimizer_prune = opt.optimizer_prune_fraction
        last_optimizer_prune = structure_until if optimizer_prune else -1
        entropy_weight = [0.0] * len(self.iteration_plan)
        if opt.lambda_opacity_entropy > 0:
            for i, event in events.items():
                if event.structure_densify:
                    for j in range(i + 1, min(last_iteration, i + opt.opacity_entropy_window + 1),
                                   opt.opacity_entropy_stride):
                        entropy_weight[j] = opt.lambda_opacity_entropy

        no_event = DensityEvent(False, False, False, False)
        steps = []
        settings = []
        downscaled_release_iteration = 0
        saw_downscaled = False
        degree = 0
        for i, (batch, resolution_index) in enumerate(self.iteration_plan):
            scheduled = i in events
            structure, axis, reset, prune = events.get(i, no_event)
            kind = DensityKind.NONE
            if structure:
                kind = DensityKind.STRUCTURE_WITH_OPTIMIZER_PRUNE if optimizer_prune else DensityKind.STRUCTURE
            elif axis:
                kind = DensityKind.LONG_AXIS_WITH_OPACITY_GATE if prune else DensityKind.LONG_AXIS
            decay = OpacityDecayPlacement.NONE
            if reset:
                if structure:
                    decay = OpacityDecayPlacement.AFTER_STRUCTURE_CAP
                elif axis:
                    decay = OpacityDecayPlacement.DURING_LONG_AXIS_REBIND
                else:
                    decay = OpacityDecayPlacement.STANDALONE
            ema_order = EmaOrder.NONE
            if i == tail_start:
                ema_order = EmaOrder.AFTER_DENSITY if scheduled else EmaOrder.AFTER_ADAM_WITHOUT_DENSITY
            downscaled_target = resolution_index != 0
            if scheduled and not downscaled_target and saw_downscaled and not downscaled_release_iteration:
                downscaled_release_iteration = i
            saw_downscaled |= downscaled_target
            steps.append(DensityStep(
                kind, decay, prune, scheduled, structure or axis or prune, structure or prune,
                downscaled_target, structure or axis, ema_order, optimizer_prune if structure else 0.0))
            degree = self.sh_degrees.get(i, degree)
            settings.append(IterationSettings(
                batch, i <= structure_until and i % opt.freq_stats_interval == 0, i <= densification_until,
                entropy_weight[i], i >= opt.sparse_adam_from_iter, degree,
                opt.lambda_scale_reg if i <= opt.densify_until_iter else 0.0))
        plan = DensityPlan(steps, last_optimizer_prune, downscaled_release_iteration, window_steps)
        return CompiledSchedule(plan, settings, density, opt.ema_decay)


def densification_range(opt, interval):
    first = max(1, opt.densify_from_iter // interval + 1) * interval
    return range(first, min(opt.densify_until_iter, opt.iterations), interval)


def training_schedule(opt):
    resolution_schedule = tuple((scale, end) for scale, end in zip(opt.res_downscales, opt.res_downscale_until_iter)
                                if scale > 1 and end > 1 and opt.iterations > 1)
    cutoffs = [end for _, end in resolution_schedule]
    batches = list(zip([0] + opt.batch_size_until_iter, opt.batch_sizes))
    degrees = {step: degree for degree, step in enumerate(opt.sh_degree_iterations, 1)}
    structure = densification_range(opt, opt.structure_densification_interval)
    structure_densify = set(structure)
    long_axis_split = set(densification_range(opt, opt.densification_interval)) - structure_densify
    delay = opt.opacity_reset_after_structure_densify
    resets = {i + delay for i in structure_densify if delay and i + delay < structure.stop}
    prune = set(opt.prune_iterations)
    density = {i: DensityEvent(i in structure_densify, i in long_axis_split, i in resets, i in prune)
               for i in structure_densify | long_axis_split | resets | prune}

    iteration_plan = []
    for (start, size), end in zip(batches, opt.batch_size_until_iter + [opt.iterations + 1]):
        for i in range(start, min(end, opt.iterations + 1)):
            index = bisect.bisect_right(cutoffs, i)
            resolution_index = index + 1 if 0 < i < opt.iterations and index < len(cutoffs) else 0
            iteration_plan.append((size, resolution_index))
    return TrainingSchedule(resolution_schedule, degrees, density, iteration_plan)


class DensityKind(IntEnum):
    NONE = 0
    STRUCTURE = 1
    STRUCTURE_WITH_OPTIMIZER_PRUNE = 2
    LONG_AXIS = 3
    LONG_AXIS_WITH_OPACITY_GATE = 4


class OpacityDecayPlacement(IntEnum):
    NONE = 0
    DURING_LONG_AXIS_REBIND = 1
    AFTER_STRUCTURE_CAP = 2
    STANDALONE = 3


class EmaOrder(IntEnum):
    NONE = 0
    AFTER_ADAM_WITHOUT_DENSITY = 1
    AFTER_DENSITY = 2


class DensityStep(NamedTuple):
    kind: DensityKind
    opacity_decay_placement: OpacityDecayPlacement
    opacity_prune: bool
    scheduled: bool
    moves_gaussians: bool
    invalidates_tile_order: bool
    downscaled_target: bool
    reuse_morton_order_if_unchanged: bool
    ema_order: EmaOrder
    optimizer_prune_fraction: float


class DensityPlan(NamedTuple):
    steps: list[DensityStep]
    last_optimizer_prune: int
    downscaled_release_iteration: int
    window_steps: int


class IterationSettings(NamedTuple):
    batch_size: int
    collect_frequency_stats: bool
    collect_densification_stats: bool
    entropy_weight: float
    use_sparse_adam: bool
    sh_degree: int
    scale_reg: float


class StructureSelection(NamedTuple):
    split_ratio_grad_threshold: float
    split_ratio_threshold: float
    prune_ratio_threshold: float
    structure_grad_threshold: float
    structure_grad_abs_threshold: float
    dense_extent_threshold: float
    importance_score_threshold: float


class StructureDensity(NamedTuple):
    selection: StructureSelection
    probe_split_ratio_threshold: float
    probe_loss_ratio_threshold: float
    structure_child_opacity_scale: float
    structure_child_scale_power: float


class LongAxisDensity(NamedTuple):
    densify_split_threshold: float
    densify_child_shrink: float
    densify_child_opacity_scale: float
    densify_child_offset: float
    densify_prune_min_opacity: float


class DensitySettings(NamedTuple):
    structure: StructureDensity
    long_axis: LongAxisDensity
    opacity_reset_decay: float
    structure_stats_until_iter: int
    densification_stats_until_iter: int
    prune_min_opacity: float
    prune_max_scale: float


class CompiledSchedule(NamedTuple):
    density_plan: DensityPlan
    settings: list[IterationSettings]
    density: DensitySettings
    ema_decay: float
