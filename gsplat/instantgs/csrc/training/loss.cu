#include "loss.h"
#include "common/batch.h"
#include "common/launch_graph.h"
#include "common/formats.h"
#include "common/cuda.cuh"
#include "common/math.cuh"
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace {

constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kWarpSize = 32;
constexpr int kWindowRadius = 1;
constexpr int kWindowTaps = 2 * kWindowRadius + 1;
static_assert(kWindowTaps == 3);
constexpr int kStripHalo = 2 * kWindowRadius;

__device__ __forceinline__ float weight(int k) {
  static constexpr float weights[kWindowRadius + 1] = {0.384397341753f, 0.307801329123f};
  return weights[abs(k - kWindowRadius)];
}

template <int TARGETS>
struct Targets {
  const uint8_t* per_view[TARGETS];
};

struct View {
  int batch;
  unsigned views;
  const uint8_t* img2;
};

template <int TARGETS>
__device__ __forceinline__ View viewOf(const Targets<TARGETS>& img2, unsigned z, unsigned grid_z, int channel_groups) {
  const unsigned views = TARGETS == 2 ? 1u + unsigned(grid_z > unsigned(channel_groups)) : unsigned(TARGETS);
  View view{0, views, img2.per_view[0]};
#pragma unroll
  for (int i = 1; i < TARGETS; ++i) {
    const bool past = z >= unsigned(i * channel_groups);
    view.batch += past;
    view.img2 = past ? img2.per_view[i] : view.img2;
  }
  return view;
}

__device__ __forceinline__ int pixel2Index(int batch, int CH, int c, int H, int W, int px2_row, int x) {
  return (batch * CH + c) * (pixel2Rows(H) * W) + px2_row * W + x;
}

struct LossWeights {
  float ssim, l1, l2;
};

__device__ __forceinline__ LossWeights lossWeights(unsigned views, int CH, int H, int W, float dL_dloss,
                                                    float lambda_l1, float lambda_dssim, float lambda_l2) {
  const float inv_count = rcpApprox(float(views * CH * H * W));
  return {-2.0f * lambda_dssim * inv_count * dL_dloss, lambda_l1 * inv_count * dL_dloss,
          2.0f * lambda_l2 * inv_count * dL_dloss};
}

__device__ __forceinline__ float3 ssimDerivatives(float mu1, float sum_x, float mu2, float sum_y,
    float sum_xx, float sum_yy, float sum_xy, float C1, float scaled_C2, float edge_sq) {
  const float sigma1_sq = sum_xx - mu1 * sum_x;
  const float sigma2_sq = sum_yy - mu2 * sum_y;
  const float sigma12 = sum_xy - mu1 * sum_y;
  const float C = 2.0f * mu1 * mu2 + C1;
  const float D = 2.0f * sigma12 + scaled_C2;
  const float A = mu1 * mu1 + mu2 * mu2 + C1;
  const float B = sigma1_sq + sigma2_sq + scaled_C2;
  const float inv_ab = rcpApprox(A * B);
  const float cd_inv_ab2 = C * D * inv_ab * inv_ab;
  const float dm_dmu1 = mu2 * fmaf(edge_sq, D, -C) * inv_ab - mu1 * cd_inv_ab2 * fmaf(edge_sq, B, -A);
  const float dm_dsigma1_sq = -cd_inv_ab2 * A;
  const float dm_dsigma12 = C * inv_ab;
  return make_float3(dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
}

__device__ __forceinline__ float pixelGradient(const LossWeights& weights, float dmu1, float dsigma1_sq,
                                                float dsigma12, float pix1, float pix2) {
  const float diff = pix1 - pix2;
  const float moments = dmu1 + pix1 * dsigma1_sq + pix2 * dsigma12;

  const float dL_dssim = __fmul_rn(weights.ssim, moments);
  const float dL_dssim_l1 = __fmaf_rn(weights.l1, float(diff > 0.0f) - float(diff < 0.0f), dL_dssim);
  return __fmaf_rn(weights.l2, diff, weights.l1 == 0.0f ? dL_dssim : dL_dssim_l1);
}

__device__ __forceinline__ void prefetchL1(const void* address) {
  asm volatile("prefetch.global.L1 [%0];" ::"l"(address));
}
__device__ __forceinline__ void prefetchL2(const void* address) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
}

constexpr int kStripColumns = kWarpSize - 2 * kStripHalo;
constexpr int kStripWarps = 2;
constexpr int kLossThreads = kStripWarps * kWarpSize;

__device__ __forceinline__ float roll(float partial[2], float value, float middle) {
  const float sum = partial[1] + value;
  partial[1] = partial[0] + middle * value;
  partial[0] = value;
  return sum;
}

template <int TARGETS>
__global__ void __launch_bounds__(kLossThreads) fusedssimCUDA(int H, int W, int CH, int strip_rows, float C1, float C2,
    const __half2* __restrict__ img1, const Targets<TARGETS> img2, __half2* __restrict__ dL_dpx2,
    float lambda_l1, float lambda_dssim, float lambda_l2, float gradient_scale, int channel_groups,
    const Divisor strips_x) {
  static_assert(TARGETS >= 2 && TARGETS <= kMaxBatchViews, "two to kMaxBatchViews targets");
  auto block = cg::this_thread_block();
  const unsigned tid = block.thread_rank();

  // A warp shares one strip and takes the same entry and row-loop branches.
  const unsigned strip = block.group_index().x * kStripWarps + tid / kWarpSize;
  unsigned strip_x;
  const int y0 = divide(strip, strips_x, strip_x) * strip_rows;
  if (y0 >= H) return;
  const int x = strip_x * kStripColumns + tid % kWarpSize - kStripHalo;
  const bool reads = unsigned(x) < unsigned(W);
  const bool writes = tid % kWarpSize < kStripColumns && x + kStripHalo < W;
  const int rows = min(strip_rows, (H - y0 + 1) & ~1);


  const float edge = weight(0), ratio = weight(1) / edge;
  const float edge_sq = edge * edge, scaled_C2 = C2 * (1.0f / edge_sq);
  const View view = viewOf(img2, block.group_index().z, gridDim.z, channel_groups);
  const int batch = view.batch;
  const int first_channel = block.group_index().z - batch * channel_groups;
  const LossWeights weights = lossWeights(view.views, CH, H, W, gradient_scale, lambda_l1, lambda_dssim, lambda_l2);

  const int y_begin = y0 - kStripHalo, y_end = y0 + rows + kStripHalo;
  for (int c = first_channel; c < CH; c += channel_groups) {
    const uint8_t* target = view.img2 + c * H * W + y_begin * W + x;
    constexpr int MEAN1 = 0, SQUARES1 = 1, MEAN2 = 2, SQUARES2 = 3, CROSS = 4;
    constexpr int kMoments = CROSS + 1, kDerivatives = 3;
    float moment_sums[kMoments][2] = {}, filtered_sums[kDerivatives][2] = {};
    float2 center[2] = {};
    int px2 = pixel2Index(batch, CH, c, H, W, y_begin >> 1, x);
    for (int y = y_begin; y < y_end; y += 2, px2 += W, target += 2 * W) {
      if (reads && unsigned(y + 2) < unsigned(H) && y + 2 < y_end) {
        prefetchL1(img1 + px2 + W);
        prefetchL2(target + 2 * W);
        if (y + 3 < H)
          prefetchL2(target + 3 * W);
      }
      float image_rows[2] = {};
      unsigned target_rows[2] = {};
      if (reads && unsigned(y) < unsigned(H)) {
        const __half2 image_px2 = img1[px2];
        image_rows[0] = __low2float(image_px2);
        target_rows[0] = target[0];
        if (y + 1 < H) {
          image_rows[1] = __high2float(image_px2);
          target_rows[1] = target[W];
        }
      }
      float grad[2];
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        float2 tap[kWindowTaps];
        tap[0] = make_float2(image_rows[o], byteToNormalized(target_rows[o]));
#pragma unroll
        for (int k = 1; k < kWindowTaps; ++k)
          tap[k] = make_float2(__shfl_down_sync(kFullWarp, tap[0].x, k), __shfl_down_sync(kFullWarp, tap[0].y, k));
        const float ratio1 = ratio * tap[1].x, ratio2 = ratio * tap[1].y;
        const float sum_x = roll(moment_sums[MEAN1], tap[0].x + tap[2].x + ratio1, ratio);
        const float sum_xx = roll(moment_sums[SQUARES1],
            tap[0].x * tap[0].x + tap[2].x * tap[2].x + ratio1 * tap[1].x, ratio);
        const float sum_y = roll(moment_sums[MEAN2], tap[0].y + tap[2].y + ratio2, ratio);
        const float sum_yy = roll(moment_sums[SQUARES2],
            tap[0].y * tap[0].y + tap[2].y * tap[2].y + ratio2 * tap[1].y, ratio);
        const float sum_xy = roll(moment_sums[CROSS],
            tap[0].x * tap[0].y + tap[2].x * tap[2].y + ratio1 * tap[1].y, ratio);

        const bool inside = unsigned(x + 1) < unsigned(W) && unsigned(y + o - 1) < unsigned(H);
        const float3 d = ssimDerivatives(edge_sq * sum_x, sum_x, edge_sq * sum_y, sum_y, sum_xx, sum_yy,
            sum_xy, C1, scaled_C2, edge_sq);
        const float derivative[kDerivatives] = {inside ? d.x : 0.0f, inside ? d.y : 0.0f, inside ? d.z : 0.0f};
        float filtered[kDerivatives];
#pragma unroll
        for (int i = 0; i < kDerivatives; ++i) {
          const float sum = derivative[i] + __shfl_down_sync(kFullWarp, derivative[i], 2)
              + ratio * __shfl_down_sync(kFullWarp, derivative[i], 1);
          filtered[i] = roll(filtered_sums[i], sum, ratio);
        }
        grad[o] = pixelGradient(weights, filtered[0], filtered[1], filtered[2], center[o].x, center[o].y);
        center[o] = tap[2];
      }

      const int py = y - kStripHalo;
      if (writes && py >= y0)
        dL_dpx2[px2 - W + kStripHalo] = __floats2half2_rn(grad[0], py + 1 < H ? grad[1] : 0.0f);
    }
  }
}

constexpr int kStripHeights[] = {64, 32, 16};
constexpr long long kStripFillPercent[] = {70, 40};

constexpr dim3 lossBlock() { return dim3(kLossThreads, 1, 1); }

int residentBlocks() {
  static const int count = [] {
    int per_sm = 0;
    requireCuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, &fusedssimCUDA<2>, lossBlock().x, 0),
                "loss kernel occupancy");
    return multiprocessorCount() * requireResidentBlocks(per_sm, "loss kernel occupancy");
  }();
  return count;
}

struct LaunchConfig {
  dim3 grid;
  int channel_groups;
  int strip_rows;
  Divisor strips_x;
};

inline int stripBlocks(int rows, int H, int strips_x) {
  const int strips = strips_x * ((H + rows - 1) / rows);
  return (strips + kStripWarps - 1) / kStripWarps;
}

LaunchConfig launchConfig(int views, int CH, int H, int W) {
  const int resident = residentBlocks();
  const int strips_x = (W + kStripColumns - 1) / kStripColumns;
  constexpr int adaptive_heights = sizeof(kStripFillPercent) / sizeof(kStripFillPercent[0]);
  static_assert(sizeof(kStripHeights) / sizeof(kStripHeights[0]) == adaptive_heights + 1);
  int strip_rows = kStripHeights[adaptive_heights];
  for (int i = 0; i < adaptive_heights; ++i)
    if (100LL * stripBlocks(kStripHeights[i], H, strips_x) * views * CH >= kStripFillPercent[i] * resident) {
      strip_rows = kStripHeights[i];
      break;
    }
  const int blocks = stripBlocks(strip_rows, H, strips_x);
  const int channel_groups = blocks * views < resident ? CH : 1;
  return {dim3(blocks, 1, views * channel_groups), channel_groups, strip_rows, divisor(strips_x)};
}

struct LossArgs {
  int H, W, CH;
  float C1, C2;
  const __half2* img1;
  __half2* dL_dpx2;
  float lambda_l1, lambda_dssim, lambda_l2, gradient_scale;
};

template <int TARGETS>
Targets<TARGETS> img2Of(const uint8_t* const* img2, int views) {
  Targets<TARGETS> result{};
  for (int i = 0; i < TARGETS; ++i)
    result.per_view[i] = i < views ? img2[i] : result.per_view[0];
  return result;
}

template <int TARGETS>
void recordImageLossGradient(launch_graph::Record& record, const LaunchConfig& launch, const LossArgs& a,
                 const uint8_t* const* img2, int views) {
  launch_graph::describe(record, &fusedssimCUDA<TARGETS>, launch.grid, lossBlock(), 0u,
            a.H, a.W, a.CH, launch.strip_rows, a.C1, a.C2, a.img1, img2Of<TARGETS>(img2, views), a.dL_dpx2,
            a.lambda_l1, a.lambda_dssim, a.lambda_l2, a.gradient_scale, launch.channel_groups, launch.strips_x);
}

int targetSlots(int views) {
  return views < 2 ? 2 : views;
}



}

void recordLoss(launch_graph::Record& record, const __half2* pixels, const uint8_t* const* targets,
                __half2* gradient, int views, int channels, int height, int width,
                float C1, float C2, float lambda_l1, float lambda_dssim, float lambda_l2) {
  const float gradient_scale = static_cast<float>(views) * pixelGradientScale(height * width);
  const LossArgs args{height, width, channels, C1, C2, pixels, gradient, lambda_l1, lambda_dssim, lambda_l2,
    gradient_scale};
  const auto launch = launchConfig(views, channels, height, width);
  dispatchBatch<2>(targetSlots(views), [&](auto count) {
    recordImageLossGradient<count.value>(record, launch, args, targets, views);
  });
}

cudaError_t loadLossKernel(int views) {
  cudaError_t status = cudaErrorInvalidValue;
  dispatchBatch<2>(targetSlots(views), [&](auto count) {
    cudaFuncAttributes attributes;
    status = cudaFuncGetAttributes(&attributes, &fusedssimCUDA<count.value>);
  });
  return status;
}
