#include "training/training.h"
#include <ATen/ops/empty.h>
#include <algorithm>
#include <chrono>
#include <limits>
#include <set>
#include <utility>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "common/cuda.h"
#include "tensors.h"
#include "rasterizer/rasterizer.h"
#include "training/densification/statistics_kernels.h"
#include "training/loss.h"

namespace instantgs {

struct TrainingPixelLayout {
  // The last axis holds two vertically adjacent pixels, with padding for an odd height.
  TrainingPixelLayout(int64_t batch, int64_t height, int64_t width)
      : shape{batch, NUM_CHANNELS, pixel2Rows(height), width, 2}, size(batch * NUM_CHANNELS * shape[2] * width * 2) {}

  std::array<int64_t, 5> shape;
  int64_t size;
};

TrainingPixels makeTrainingPixelViews(
    const at::Tensor& color, const at::Tensor& gradient, const TrainingPixelLayout& layout)
{
  const auto& [shape, size] = layout;
  const auto batch = shape[0];
  const auto packed_view = [&](const at::Tensor& pixels) { return pixels.slice(0, 0, size).view(shape); };
  const auto raster_view = [batch](const at::Tensor& packed) { return batch == 1 ? packed.select(0, 0) : packed; };
  auto color_px2 = packed_view(color);
  auto derivative = packed_view(gradient);
  return {raster_view(color_px2), color_px2, raster_view(derivative), derivative};
}

RasterBuffers::RasterBuffers(const at::TensorOptions& options)
    : ForwardScratch(options),
      projected_grads(at::empty({0}, options.dtype(at::kFloat))),
      cov_buffer(at::empty({0}, options.dtype(at::kFloat))),
      color(at::empty({0}, options.dtype(at::kHalf))),
      gradient(at::empty({0}, options.dtype(at::kHalf))) {}

void RasterBuffers::reserve(const std::vector<CameraDraw>& draws, int64_t gaussian_count, bool freq_statistics)
{
  std::set<DrawShape> shapes;
  for (const auto& draw : draws) {
    const auto& [batch, height, width] = draw.shape;
    shapes.insert(draw.shape);
    shapes.insert({1, height, width});
  }
  int max_batch = 1;
  int64_t image_state_bytes = 0, pixel_elements = 0;
  for (const auto& [batch, height, width] : shapes) {
    max_batch = std::max(max_batch, batch);
    image_state_bytes = std::max(image_state_bytes,
        static_cast<int64_t>(CudaRasterizer::requiredImageStateBytes(batch, height, width)));
    pixel_elements = std::max(pixel_elements, TrainingPixelLayout(batch, height, width).size);
  }
  const auto max_splats = max_batch * gaussian_count;
  const auto geometry_bytes = CudaRasterizer::requiredGeometryStateBytes(static_cast<size_t>(max_splats));
  const auto projected_grads_size = projected_grads::atomicFloats(max_batch, static_cast<int>(gaussian_count));
  ReserveStateBufferCUDA(geom, static_cast<int64_t>(geometry_bytes), "geometry");
  ReserveStateBufferCUDA(projected_grads, static_cast<int64_t>(projected_grads_size), "projected gradients");
  ReserveStateBufferCUDA(img, image_state_bytes, "image");
  if (freq_statistics)
    ReserveStateBufferCUDA(cov_buffer, kCov2DDepthFloats * max_splats, "covariance and depth");
  for (auto* pixels : {&color, &gradient})
    if (pixels->numel() < pixel_elements)
      *pixels = pixels->new_empty({pixel_elements});
}

const TrainingPixels& RasterBuffers::pixels(const DrawShape& shape)
{
  auto found = views.find(shape);
  if (found == views.end()) {
    const auto& [batch, height, width] = shape;
    found = views.emplace(shape, makeTrainingPixelViews(color, gradient, {batch, height, width})).first;
  }
  return found->second;
}

struct CameraTiles {
  std::vector<size_t> camera_indices;
  std::vector<at::Tensor> tiles;
};

CameraTiles cameraTileLayout(const std::vector<Camera>& selected_cameras)
{
  CameraTiles layout;
  std::map<std::tuple<int64_t, int, int>, size_t> indices;
  std::vector<int64_t> lengths;
  int64_t tile_count = 0;
  for (const auto& camera : selected_cameras) {
    const auto [index, added] =
        indices.try_emplace({camera.uid, camera.image_height, camera.image_width}, lengths.size());
    layout.camera_indices.push_back(index->second);
    if (added) {
      lengths.push_back(2 * horizontalTiles(int64_t{camera.image_width}) * verticalTiles(int64_t{camera.image_height}));
      tile_count += lengths.back();
    }
  }
  if (!lengths.empty())
    layout.tiles = at::empty({tile_count}, at::TensorOptions().dtype(at::kInt).device(at::kCUDA))
                       .split_with_sizes(lengths);
  return layout;
}

uint32_t freqTransmittanceGate(double threshold)
{
  const float scaled = static_cast<float>(threshold) * kHalfColorScale;
  const __half rounded = __float2half(scaled);
  uint16_t bits = __half_as_ushort(rounded);
  if (__half2float(rounded) > scaled)
    bits -= 1u;
  return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}

struct TrainingDrawPlan {
  std::vector<CameraDraw> camera_draws;
  std::vector<Camera> selected_cameras;
  StackedCameraTransforms stacked_transforms;
  const IterationSettingsTable& requested_settings;
  size_t freq_draw_count;
  std::vector<CudaRasterizer::BackwardVariant> variants;
};

TrainingDrawPlan trainingDrawPlan(
    std::vector<std::pair<int64_t, std::vector<size_t>>> camera_batches,
    std::vector<Camera> selected_cameras, StackedCameraTransforms stacked_transforms,
    const IterationSettingsTable& requested_settings)
{
  std::vector<CudaRasterizer::BackwardVariant> variants;
  std::vector<CameraDraw> draws;
  draws.reserve(camera_batches.size());
  size_t freq_draw_count = 0;
  for (auto& [step, cameras] : camera_batches) {
    const auto& settings = requested_settings.steps.at(step);
    const auto view_count = static_cast<int>(cameras.size());
    for (int size : {settings.batch_size, view_count})
      variants.push_back({size, settings.collect_densification_stats, settings.collect_frequency_stats});
    freq_draw_count += settings.collect_frequency_stats;
    const auto& camera = selected_cameras.at(cameras.at(0));
    const DrawShape shape{view_count, camera.image_height, camera.image_width};
    draws.push_back({step, shape, std::move(cameras)});
  }
  return {std::move(draws), std::move(selected_cameras), std::move(stacked_transforms),
          requested_settings, freq_draw_count, std::move(variants)};
}

bool statisticsWindowsFit(const TrainingDrawPlan& draws, const DensityPlan& density)
{
  constexpr auto kFreqViewLimit = std::numeric_limits<decltype(FreqStats::accum_view_count)>::max();
  static_assert(kFreqViewLimit == std::numeric_limits<decltype(ProbeCount::seen)>::max());
  size_t gradient_views = 0, freq_views = 0;
  for (const auto& draw : draws.camera_draws) {
    const auto& settings = draws.requested_settings.steps[draw.iteration];
    if (settings.collect_densification_stats)
      gradient_views += draw.cameras.size();
    if (settings.collect_frequency_stats)
      freq_views += draw.cameras.size();
    if (gradient_views > kDensificationViewLimit || freq_views > kFreqViewLimit)
      return false;

    const auto kind = density.steps.at(draw.iteration).kind;
    if (kind != DensityKind::None)
      gradient_views = 0;
    if (isStructure(kind))
      freq_views = 0;
  }
  return true;
}

TrainingState::TrainingState(const TrainingInputs& inputs, const TrainingGaussians& gaussians,
    std::shared_ptr<const EmaSchedule> tail)
    : buffers(inputs.background.options()), storage_owner(inputs.storage), storage(*storage_owner),
      parameters(gaussians.model.parameters), statistics(gaussians.model.statistics),
      freq_settings(inputs.freq), probes(gaussians.probes), density_settings(inputs.schedule.density),
      sh_adam(gaussians.model.sh), adam_tensors(gaussians.model.adam), adam(gaussians.adam),
      scene_args{parameters.xyz, parameters.opacity, parameters.scaling, parameters.rotation, parameters.dc,
                 parameters.sh_rest, inputs.background, inputs.compact_box_mult, buffers.geom,
                 buffers.binning, buffers.img, buffers.sample, buffers.projected_grads, buffers.cov_buffer},
      loss(inputs.loss), downscaled_release_iteration(inputs.schedule.density_plan.downscaled_release_iteration),
      tail(std::move(tail)), sh_degree(inputs.sh_degree), final_sh_degree(inputs.schedule.settings.steps.back().sh_degree),
      execution(static_cast<float>(inputs.extent), freqTransmittanceGate(inputs.freq_transmittance_threshold))
{
  TORCH_CHECK(inputs.background.is_contiguous(), "background must be contiguous, got strides ",
              inputs.background.strides());
  SetPairOverflowReplayEnabledCUDA(execution, true);
}

void TrainingState::prepareCameraBatches(const CameraTiles& layout, const TrainingDrawPlan& draws,
    const StructureTensorCache& cache, const DensityPlan& density_plan, uint64_t seed)
{
  camera_batches.resize(density_plan.steps.size());
  freq_draws.reserve(draws.freq_draw_count);
  for (const auto& draw : draws.camera_draws) {
    auto batch = makeCameraBatch(draw, layout, draws, cache, density_plan, seed);
    if (batch.freq_cameras)
      freq_draws.push_back(draw.iteration);
    camera_batches[draw.iteration] = std::move(batch);
  }
}

inline TrainingCameraBatch TrainingState::makeCameraBatch(const CameraDraw& draw,
    const CameraTiles& layout, const TrainingDrawPlan& draws, const StructureTensorCache& cache,
    const DensityPlan& density_plan, uint64_t seed)
{
  const auto& [camera_indices, tiles] = layout;
  const auto& [view_count, height, width] = draw.shape;
  const auto step = draw.iteration;
  const auto& settings = draws.requested_settings.steps.at(step);
  const auto& plan = density_plan.steps.at(step);
  TrainingDrawArgs arguments;
  arguments.image_height = height;
  arguments.image_width = width;
  arguments.degree = settings.sh_degree;
  arguments.freq_statistics = settings.collect_frequency_stats;
  arguments.abs_grad = settings.collect_densification_stats;
  if (view_count > 1)
    std::tie(arguments.viewmatrix, arguments.campos) = draws.stacked_transforms;
  std::vector<at::Tensor> targets;
  std::vector<size_t> indices;
  auto freq_cameras = settings.collect_frequency_stats ? std::make_unique<FreqCameras>() : nullptr;
  for (auto camera : draw.cameras) {
    const auto index = camera_indices.at(camera);
    indices.push_back(index);
    arguments.tile_caches.push_back(tiles[index]);
    const auto& viewpoint_cam = draws.selected_cameras.at(camera);
    if (view_count == 1) {
      arguments.viewmatrix = viewpoint_cam.world_view_transform;
      arguments.campos = viewpoint_cam.camera_center;
    } else {
      arguments.image_indices.push_back(viewpoint_cam.uid);
    }
    arguments.tan_fovx.push_back(viewpoint_cam.tanfovx);
    arguments.tan_fovy.push_back(viewpoint_cam.tanfovy);
    targets.push_back(viewpoint_cam.target);
    if (freq_cameras) {
      const uint64_t draw_index = static_cast<uint64_t>(step) * kMaxBatchViews + freq_cameras->seed_hashes.size();
      freq_cameras->seed_hashes.push_back(freqSeedHash(seed ^ draw_index));
      freq_cameras->maps.push_back(cache.at(camera));
      freq_cameras->view_rotations.push_back(viewpoint_cam.view_rotation);
    }
  }
  auto pixels = buffers.pixels(draw.shape);
  arguments.color_buffer = pixels.color;
  return TrainingCameraBatch{
      std::move(arguments), std::move(indices), std::move(targets),
      std::move(pixels), settings, std::move(freq_cameras), plan.downscaled_target,
      density_plan.event(step, settings.sh_degree, density_settings), plan.ema_order};
}

StructureTensorCache timedStructureTensors(const StructureCameraGroups& groups, double& elapsed_seconds)
{
  using Clock = std::chrono::steady_clock;
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  const auto start = Clock::now();
  auto cache = computeStructureTensors(groups);
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  const std::chrono::duration<double> elapsed = Clock::now() - start;
  elapsed_seconds = elapsed.count();
  return cache;
}

DensityEventKinds scheduledEventKinds(const TrainingDrawPlan& draws, const DensityPlan& density, bool probes)
{
  DensityEventKinds events{.probes = probes};
  for (const auto& draw : draws.camera_draws) {
    const auto& step = density.steps[draw.iteration];
    const bool long_axis = step.kind == DensityKind::LongAxis || step.kind == DensityKind::LongAxisWithOpacityGate;
    events.structure |= step.kind == DensityKind::Structure;
    events.structure_with_optimizer_prune |= step.kind == DensityKind::StructureWithOptimizerPrune;
    events.long_axis |= step.kind == DensityKind::LongAxis;
    events.long_axis_with_opacity_gate |= step.kind == DensityKind::LongAxisWithOpacityGate;
    events.opacity_prune |= step.opacity_prune;
    events.opacity_decay |= step.opacity_decay_placement != OpacityDecayPlacement::None;
    events.gathers_adam_states |= step.opacity_prune
        || (long_axis && step.opacity_decay_placement == OpacityDecayPlacement::None);
  }
  return events;
}

void prewarmTrainingKernels(const TrainingDrawPlan& draws, const DensityPlan& density, bool probes)
{
  constexpr int64_t kLoadScratchBytes = 1 << 16;
  const auto device = c10::cuda::current_device();
  const auto scratch_bytes = at::empty({kLoadScratchBytes}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA));
  const LoadScratch scratch{static_cast<char*>(scratch_bytes.data_ptr()), static_cast<size_t>(kLoadScratchBytes),
                            c10::cuda::getCurrentCUDAStream()};
  std::set<std::tuple<int, bool, bool>> draw_kinds;
  bool entropy = false, ema = false;
  for (const auto& draw : draws.camera_draws) {
    const auto& settings = draws.requested_settings.steps[draw.iteration];
    draw_kinds.insert({draw.shape.batch, settings.collect_densification_stats, settings.collect_frequency_stats});
    entropy |= settings.entropy_weight != 0.0;
    ema |= density.steps[draw.iteration].ema_order != EmaOrder::None;
  }
  for (const auto& [views, densification_stats, frequency_stats] : draw_kinds) {
    CudaRasterizer::prewarmForward(views, scratch);
    requireCuda(loadLossKernel(views), "loss kernel load");
    CudaRasterizer::prewarmBackward(device, views, densification_stats, frequency_stats);
    STATISTICS::loadFreqStatsKernels(frequency_stats ? views : 0, probes);
  }
  if (entropy)
    CudaRasterizer::prewarmEntropy();
  if (ema)
    ADAM::loadEmaKernels();
  loadDensityEventKernels(scheduledEventKinds(draws, density, probes), scratch);
}

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs)
{
  const auto gaussians = trainingGaussians(*inputs.storage);
  const c10::cuda::CUDAGuard guard(inputs.background.device());
  const auto [r, g, b] = inputs.bg_color;
  const auto& [density_plan, settings, density, ema_decay] = inputs.schedule;
  const auto draws = trainingDrawPlan(
      std::move(inputs.batches), std::move(inputs.cameras), std::move(inputs.stacked), settings);
  const auto device = c10::cuda::current_device();
  CudaRasterizer::setRenderBackground(device, r, g, b);
  CudaRasterizer::prepareTrainingRoutes(device, draws.variants);
  TORCH_CHECK(statisticsWindowsFit(draws, density_plan), "statistics window must be below 65536 views, got more");
  constexpr double kEmaResidualBudget = 256.0;
  auto tail = std::make_shared<EmaSchedule>(ema_decay, density_plan.window_steps, kEmaResidualBudget);
  gaussians.adam.invalidateGaussians();
  auto training_state = std::make_shared<TrainingState>(inputs, gaussians, std::move(tail));
  const auto structure_camera_groups = groupStructureCameras(draws.camera_draws, draws.selected_cameras, settings);
  auto layout = cameraTileLayout(draws.selected_cameras);
  training_state->tile_orders.assign(layout.tiles.size(), TileOrderState{});
  training_state->optimizer.registerSh(training_state->sh_adam, gaussians.live, training_state->adam);
  releaseParameterScratch(gaussians.storage);
  training_state->buffers.reserve(draws.camera_draws, gaussians.live, draws.freq_draw_count != 0);
  prewarmTrainingKernels(draws, density_plan, gaussians.probes);
  const auto cache = timedStructureTensors(structure_camera_groups, training_state->structure_tensor_time_sec);
  training_state->prepareCameraBatches(layout, draws, cache, density_plan, inputs.seed);
  return training_state;
}

std::optional<CompiledDensityEvent> DensityPlan::event(int64_t iteration, int sh_degree, const DensitySettings& settings) const
{
  const auto& plan = steps[iteration];
  if (!plan.scheduled)
    return {};
  return CompiledDensityEvent{
      .iteration = iteration, .plan = plan, .retained_statistics = {
          .structure = iteration < settings.structure_stats_until_iter,
          .densification = iteration < settings.densification_stats_until_iter,},
      .sh_rest_coefficients = shRestCoefficients(sh_degree),
      .release_optimizer_prune_workspace = iteration == last_optimizer_prune};
}

}
