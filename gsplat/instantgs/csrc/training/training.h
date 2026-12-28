#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include "scene.h"
#include "training/densification/densification.h"
#include "training/densification/statistics.h"
#include "training/densification/structure_tensor.h"
#include "training/execution.h"

namespace instantgs {

struct CompiledSchedule {
  DensityPlan density_plan;
  IterationSettingsTable settings;
  DensitySettings density;
  double ema_decay;
};

struct TrainingPixels {
  // Raster views of color and gradient omit the batch axis for one camera.
  // Their packed aliases retain it for the loss.
  at::Tensor color, color_px2, gradient, gradient_px2;
};

struct TileOrderState {
  int64_t slot = 0;
  bool assigned = false, ready = false;

  int64_t encodedOrder() const
  {
    return assigned ? encodeTileOrder(ready ? kTileOrderReady : kTileOrderStale, slot) : kTileOrderNone;
  }
};

struct TrainingCameraBatch {
  TrainingDrawArgs draw;
  std::vector<size_t> tile_indices;
  std::vector<at::Tensor> targets;
  TrainingPixels pixels;
  IterationSettings settings;
  std::unique_ptr<const FreqCameras> freq_cameras;
  bool downscaled_target;
  std::optional<CompiledDensityEvent> density_event;
  EmaOrder ema_order;
};

struct TrainingLossSettings {
  float c1, c2, lambda_l1, lambda_dssim, lambda_l2;
};

struct TrainingInputs {
  std::shared_ptr<TrainingStorage> storage;
  std::shared_ptr<ActiveShDegree> sh_degree;
  at::Tensor background;
  std::array<float, 3> bg_color;
  double extent;
  float compact_box_mult;
  double freq_transmittance_threshold;
  TrainingLossSettings loss;
  FreqSettings freq;
  CompiledSchedule schedule;
  uint64_t seed;
  std::vector<std::pair<int64_t, std::vector<size_t>>> batches;
  std::vector<Camera> cameras;
  StackedCameraTransforms stacked;
};

struct RasterBuffers : ForwardScratch {
  explicit RasterBuffers(const at::TensorOptions& options);
  void reserve(const std::vector<CameraDraw>& draws, int64_t gaussian_count, bool freq_statistics);
  const TrainingPixels& pixels(const DrawShape& shape);

  at::Tensor projected_grads, cov_buffer, color, gradient;
  std::map<DrawShape, TrainingPixels> views;
};

struct CameraTiles;
struct TrainingDrawPlan;

struct TrainingState {
  TrainingState(const TrainingInputs& inputs, const TrainingGaussians& gaussians,
      std::shared_ptr<const EmaSchedule> tail);
  TrainingState(const TrainingState&) = delete;
  TrainingState& operator=(const TrainingState&) = delete;

  void train_step(size_t iteration);
  void densify_and_prune(size_t iteration);
  void finalize_training();
  void release_buffers();

  RasterBuffers buffers;
  std::shared_ptr<TrainingStorage> storage_owner;
  TrainingStorage& storage;
  GaussianParameters parameters;
  TrainingStatistics statistics;
  FreqSettings freq_settings;
  const bool probes;
  DensitySettings density_settings;
  ShAdamTensors sh_adam;
  const MainAdamTensors& adam_tensors;
  MainAdamSteps& adam;
  TrainingSceneArgs scene_args;
  const TrainingLossSettings loss;
  int64_t downscaled_release_iteration;
  std::shared_ptr<const EmaSchedule> tail;
  std::vector<TileOrderState> tile_orders;
  std::vector<size_t> freq_draws;
  std::shared_ptr<ActiveShDegree> sh_degree;
  int final_sh_degree;
  double structure_tensor_time_sec;
  std::vector<std::optional<TrainingCameraBatch>> camera_batches;
  Optimizer optimizer;
  Execution execution;

  void prepareCameraBatches(const CameraTiles& layout, const TrainingDrawPlan& draws,
      const StructureTensorCache& cache, const DensityPlan& density_plan, uint64_t seed);
  TrainingCameraBatch makeCameraBatch(const CameraDraw& draw, const CameraTiles& layout,
      const TrainingDrawPlan& draws, const StructureTensorCache& cache, const DensityPlan& density_plan, uint64_t seed);
  TrainingForwardResult render(TrainingCall& call, const TrainingCameraBatch& camera_batch);
};

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs);

}
