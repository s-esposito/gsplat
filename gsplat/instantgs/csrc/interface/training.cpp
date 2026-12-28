#include "training/training.h"
#include "tensors.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

namespace instantgs {

CompiledSchedule readSchedule(const py::object& schedule)
{
  const auto plan = schedule.attr("density_plan");
  const auto density = schedule.attr("density");
  const auto structure = density.attr("structure");
  const auto selection = structure.attr("selection").cast<std::array<double, 7>>();
  const auto axis = density.attr("long_axis").cast<std::array<double, 5>>();
  CompiledSchedule result{};
  result.ema_decay = schedule.attr("ema_decay").cast<double>();
  result.density = {
      {{selection[0], selection[1], selection[2], selection[3], selection[4], selection[5], selection[6]},
       structure.attr("probe_split_ratio_threshold").cast<double>(),
       structure.attr("probe_loss_ratio_threshold").cast<double>(),
       structure.attr("structure_child_opacity_scale").cast<double>(),
       structure.attr("structure_child_scale_power").cast<double>()},
      {axis[0], axis[1], axis[2], axis[3], axis[4]}, density.attr("opacity_reset_decay").cast<double>(),
      density.attr("structure_stats_until_iter").cast<int64_t>(),
      density.attr("densification_stats_until_iter").cast<int64_t>(),
      density.attr("prune_min_opacity").cast<double>(), density.attr("prune_max_scale").cast<double>()};
  auto& events = result.density_plan;
  events.last_optimizer_prune = plan.attr("last_optimizer_prune").cast<int64_t>();
  events.downscaled_release_iteration = plan.attr("downscaled_release_iteration").cast<int64_t>();
  events.window_steps = plan.attr("window_steps").cast<int64_t>();
  const auto steps = plan.attr("steps").cast<py::list>();
  const auto settings = schedule.attr("settings").cast<py::list>();
  TORCH_CHECK(steps.size() == settings.size() && steps.size() > 0, "density steps must be ", settings.size(),
              " and at least 1, got ", steps.size());
  events.steps.reserve(steps.size());
  result.settings.steps.reserve(settings.size());
  for (auto item : steps) {
    auto [kind, decay, prune, scheduled, moves, invalidate, downscaled, reuse, ema, fraction] =
        item.cast<std::tuple<int, int, bool, bool, bool, bool, bool, bool, int, double>>();
    events.steps.push_back({.kind = static_cast<DensityKind>(kind),
        .opacity_decay_placement = static_cast<OpacityDecayPlacement>(decay), .opacity_prune = prune,
        .scheduled = scheduled, .moves_gaussians = moves, .invalidates_tile_order = invalidate,
        .downscaled_target = downscaled, .reuse_morton_order_if_unchanged = reuse,
        .ema_order = static_cast<EmaOrder>(ema), .optimizer_prune_fraction = fraction});
  }
  for (auto item : settings) {
    auto [batch, freq, stats, entropy, sparse, degree, reg] =
        item.cast<std::tuple<int, bool, bool, double, bool, int, float>>();
    result.settings.steps.push_back({batch, freq, stats, entropy, sparse, degree, reg});
  }
  return result;
}

std::shared_ptr<TrainingState> prepare(std::shared_ptr<TrainingStorage> storage,
    std::shared_ptr<ActiveShDegree> degree, at::Tensor background, std::array<float, 3> color,
    double extent, const py::object& opt, const py::object& schedule, uint64_t seed, float c1, float c2,
    std::vector<std::pair<int64_t, std::vector<size_t>>> batches, std::vector<Camera> cameras,
    StackedCameraTransforms stacked)
{
  auto plan = readSchedule(schedule);
  const float dssim = opt.attr("lambda_dssim").cast<float>();
  const TrainingLossSettings weights{c1, c2, 1.0f - dssim, dssim, opt.attr("lambda_l2").cast<float>()};
  const FreqSettings thresholds{opt.attr("freq_opacity_threshold").cast<double>(),
      0.1 * plan.density.structure.selection.structure_grad_threshold,
      opt.attr("eta_high_threshold").cast<double>(), opt.attr("eta_low_threshold").cast<double>(),
      opt.attr("probe_radius").cast<double>()};
  return prepareTrainingState({std::move(storage), std::move(degree), std::move(background), color, extent,
      opt.attr("compact_box_mult").cast<float>(), opt.attr("freq_transmittance_threshold").cast<double>(),
      weights, thresholds, std::move(plan), seed, std::move(batches), std::move(cameras), std::move(stacked)});
}

void bindTrainingStorage(py::module_& gaussian_model)
{
  py::class_<TrainingStorage, std::shared_ptr<TrainingStorage>>(gaussian_model, "TrainingStorage")
    .def("add_initial_gaussians", &addInitialGaussians, py::arg("degree"), py::kw_only(),
         py::arg("sample_bbox_faces"), py::arg("points"));
  gaussian_model.def("create_training_storage", [](const GaussianParameters& model, const py::object& opt,
      bool structure, bool densification, int64_t capacity, const std::vector<double>& xyz_lr,
      const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr) {
    const StorageSettings settings{opt.attr("probe_split_ratio_threshold").cast<double>(),
        opt.attr("adam_beta1").cast<double>(), opt.attr("adam_beta2").cast<double>(), opt.attr("adam_eps").cast<double>(),
        opt.attr("feature_lr").cast<double>(), opt.attr("feature_rest_lr").cast<double>(), opt.attr("opacity_lr").cast<double>()};
    return createTrainingStorage(model, settings, {.structure = structure, .densification = densification},
                                 capacity, xyz_lr, scaling_lr, rotation_lr);
  }, py::arg("model"), py::arg("opt"), py::kw_only(), py::arg("structure"), py::arg("densification"),
     py::arg("initial_capacity"), py::arg("xyz_lr"), py::arg("scaling_lr"), py::arg("rotation_lr"));
}

void bindTrainingState(py::module_& raster)
{
  py::class_<ActiveShDegree, std::shared_ptr<ActiveShDegree>>(raster, "ActiveShDegree")
    .def(py::init<int>())
    .def_readonly("value", &ActiveShDegree::value);
  py::class_<TrainingState, std::shared_ptr<TrainingState>>(raster, "TrainingState")
    .def_static("prepare", &prepare)
    .def_property_readonly("state_buffer_bytes", [](const TrainingState&) { return StateBufferBytesCUDA(); })
    .def_readonly("structure_tensor_time_sec", &TrainingState::structure_tensor_time_sec)
    .def("train_step", &TrainingState::train_step, py::arg("iteration"))
    .def("densify_and_prune", &TrainingState::densify_and_prune, py::arg("iteration"))
    .def("finalize_training", &TrainingState::finalize_training)
    .def("release_buffers", &TrainingState::release_buffers);
}

}
