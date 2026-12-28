#include "training/training.h"
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include "rasterizer/rasterizer.h"
#include "training/loss.h"

namespace instantgs {

void TrainingState::train_step(size_t iteration)
{
  const auto& camera_batch = camera_batches.at(iteration).value();
  const auto& settings = camera_batch.settings;
  const auto& pixels = camera_batch.pixels;
  const MainAdamBindArgs bind{
      settings.use_sparse_adam, static_cast<int64_t>(iteration), settings.entropy_weight,
      settings.collect_densification_stats ? statistics.densification_statistics : at::Tensor{},
      settings.scale_reg, adam.schedule[iteration]};
  const auto gaussian_count = parameters.xyz.size(0);
  TrainingCall& call = [&]() -> TrainingCall& {
    if (adam.registered_model == &adam_tensors && adam.registered_gaussians == gaussian_count)
      return bindTrainingStep(execution, optimizer, bind);
    at::NoGradGuard no_grad;
    optimizer.registerGaussians(adam_tensors, gaussian_count, adam);
    return bindTrainingStep(execution, optimizer, bind);
  }();
  auto render_pkg = render(call, camera_batch);
  sh_degree->value = settings.sh_degree;

  const auto& targets = camera_batch.targets;
  const int views = targets.size(), channels = targets[0].size(0);
  const int height = targets[0].size(1), width = targets[0].size(2);
  const uint8_t* target_data[kMaxBatchViews];
  for (int view = 0; view < views; ++view)
    target_data[view] = targets[view].data_ptr<uint8_t>();
  const int loss_record = execution.list.count;
  recordLoss(execution.list.recs[loss_record], reinterpret_cast<const __half2*>(pixels.color_px2.data_ptr()),
      target_data, reinterpret_cast<__half2*>(pixels.gradient_px2.data_ptr()), views, channels, height, width,
      loss.c1, loss.c2, loss.lambda_l1, loss.lambda_dssim, loss.lambda_l2);
  ++execution.list.count;
  logTrainingLoss(execution, call, loss_record, targets, pixels.gradient_px2, pixels.gradient);

  backwardAndApplyAdam(execution, render_pkg.context, render_pkg.projected_grads, pixels.gradient, optimizer);
  if (camera_batch.freq_cameras) {
    const auto& context = render_pkg.context;
    const int B = static_cast<int>(context.draw.tan_fovx.size());
    const int P = context.scene.means3D.size(0);
    const auto forward_statistics = geometryStatistics(context.scene.geomBuffer, context.cov2D_depth, B, P);
    const auto projected_grads = projectedGradTensor(render_pkg.projected_grads, B, P);
    UpdateFreqStatsCUDA(call, *camera_batch.freq_cameras, camera_batch.draw.tan_fovx, camera_batch.draw.tan_fovy,
        freq_settings, forward_statistics, parameters,
        projected_grads, pixels.gradient_px2, statistics, probes);
  }
  completeTrainingStep(execution, optimizer);
  if (camera_batch.ema_order == EmaOrder::AfterAdamWithoutDensity) {
    CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
    optimizer.startEma(parameters.opacity, parameters.scaling, tail);
  }
}

inline TrainingForwardResult TrainingState::render(TrainingCall& call, const TrainingCameraBatch& camera_batch)
{
  TileCacheStates states;
  size_t cache_index = 0;
  for (auto index : camera_batch.tile_indices)
    states.entries[cache_index++] = tile_orders[index].encodedOrder();

  call.scene = &scene_args;
  call.draw = &camera_batch.draw;
  call.tile_cache_states = states;

  for (;;) {
    try {
      auto render_pkg = trainingForward(execution, call, false);
      for (size_t i = 0; i < camera_batch.tile_indices.size(); ++i) {
        auto& tile = tile_orders[camera_batch.tile_indices[i]];
        if (tile.ready)
          continue;
        tile.ready = true;
        tile.assigned = true;
        tile.slot = tileOrderTargetSlot(states.entries[i]);
      }
      return render_pkg;
    } catch (const CudaRasterizer::PairOverflow& overflow) {
      replayTrainingCalls(execution, optimizer, overflow.call);
    }
  }
}

void TrainingState::densify_and_prune(size_t iteration)
{
  const auto& event = camera_batches.at(iteration).value().density_event.value();
  at::NoGradGuard no_grad;
  const auto& plan = event.plan;
  const bool starts_ema = plan.ema_order == EmaOrder::AfterDensity;
  CheckPairOverflowCUDA(execution, optimizer,
    plan.moves_gaussians || starts_ema ? PairCountMode::Consume : PairCountMode::CheckOnly);
  if (event.iteration == downscaled_release_iteration)
    for (auto& draw : camera_batches)
      if (draw && draw->downscaled_target)
        draw->targets.clear();
  densifyAndPruneGaussians(storage, probes, density_settings, event);
  if (plan.invalidates_tile_order)
    for (auto& tile : tile_orders)
      tile.ready = false;
  if (plan.moves_gaussians)
    optimizer.registerSh(sh_adam, parameters.xyz.size(0), adam);
  if (event.iteration == density_settings.structure_stats_until_iter) {
    for (size_t index : freq_draws)
      camera_batches[index]->freq_cameras.reset();
    freq_draws.clear();
  }
  if (starts_ema)
    optimizer.startEma(parameters.opacity, parameters.scaling, tail);
}

void TrainingState::finalize_training()
{
  const c10::cuda::CUDAGuard guard(scene_args.background.device());
  sh_degree->value = final_sh_degree;
  CheckPairOverflowCUDA(execution, optimizer, PairCountMode::Consume);
  DrainPairCountsCUDA(execution);
  SetPairOverflowReplayEnabledCUDA(execution, false);
  optimizer.finishEma();
  launchPendingIteration(execution);
  optimizer.unbindStep();
  optimizer.registration = {};
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  execution.graph.clear();
  optimizer.clearSh();
  adam.invalidateGaussians();
}

void TrainingState::release_buffers()
{
  const c10::cuda::CUDAGuard guard(scene_args.background.device());
  freq_draws.clear();
  camera_batches.clear();
  buffers.views.clear();
  for (auto* buffer : {&buffers.geom, &buffers.binning, &buffers.img, &buffers.sample,
                       &buffers.projected_grads, &buffers.cov_buffer, &buffers.color, &buffers.gradient})
    buffer->set_(buffer->new_empty({0}));
}

}
