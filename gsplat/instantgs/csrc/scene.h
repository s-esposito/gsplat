#pragma once
#include <ATen/ops/empty.h>
#include <ATen/core/Tensor.h>
#include <tuple>
#include <utility>
#include <vector>

namespace instantgs {

using ImageStackIndex = std::pair<at::Tensor, int64_t>;

struct Camera {
  int64_t uid;
  int image_height, image_width;
  at::Tensor world_view_transform, camera_center, view_rotation;
  float tanfovx, tanfovy;
  ImageStackIndex image_stack_index;
  at::Tensor target;
};

struct ForwardSettings {
  at::Tensor background;
  float compact_box_mult;
};

struct ForwardScratch {
  at::Tensor geom, binning, img, sample;

  explicit ForwardScratch(const at::TensorOptions& options)
      : geom(at::empty({0}, options.dtype(at::kByte))),
        binning(at::empty({0}, options.dtype(at::kByte))),
        img(at::empty({0}, options.dtype(at::kByte))),
        sample(at::empty({0}, options.dtype(at::kByte))) {}
};

struct ActiveShDegree {
  int value = 0;
};

struct GaussianParameters {
  at::Tensor xyz, opacity, scaling, rotation, dc, sh_rest;
};

struct IterationSettings {
  int batch_size;
  bool collect_frequency_stats, collect_densification_stats;
  double entropy_weight;
  bool use_sparse_adam;
  int sh_degree;
  float scale_reg;
};

struct IterationSettingsTable {
  std::vector<IterationSettings> steps;
};

using StackedCameraTransforms = std::pair<at::Tensor, at::Tensor>;

struct DrawShape {
  int batch, height, width;
  bool operator<(const DrawShape& other) const
  {
    return std::tie(batch, height, width) < std::tie(other.batch, other.height, other.width);
  }
};

struct CameraDraw {
  int64_t iteration;
  DrawShape shape;
  std::vector<size_t> cameras;
};

}
