#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include "common/formats.h"

constexpr int kAdamStreamShRoot = 0;
constexpr unsigned int kAdamRgbStreamStride = 3;
constexpr int kAdamStreamShRest = 128;
constexpr int kAdamStreamXyz = 64;
constexpr int kAdamStreamDc = 72;
constexpr int kAdamStreamOpacity = 80;
constexpr int kAdamStreamScale = 88;
constexpr int kAdamStreamRotation = 96;
constexpr int kGatherStreamShRoot = 256;
constexpr int kGatherStreamShRest = 288;
constexpr int kGatherStreamMainRoot = 336;

namespace ADAM
{
enum Group : int { kXyz, kDc, kOpacity, kScale, kRotation, kGroups };
}

struct ShAdamState
{
	STORAGE::ShRestValue* param;
	STORAGE::AdamRgbBits* state;
	STORAGE::AdamExponent* exponents;
	int gaussian_count;
	float beta1;
	float beta2;
	float eps;
};

struct ScaleRegConfig { float raw_lr, coefficient; };

using DensificationViewCount = unsigned short;
constexpr int kDensificationCountBits = 16;
constexpr int kMomentStartStepBits = 15;
constexpr int kMomentStartStepShift = kDensificationCountBits + 1;
constexpr uint32_t kDensificationViewLimit = (1u << kDensificationCountBits) - 1u;
constexpr uint32_t kDensificationMetadataMask = ~kDensificationViewLimit;
static_assert(sizeof(DensificationViewCount) * 8 == kDensificationCountBits);
static_assert(kMomentStartStepShift + kMomentStartStepBits == 32);

struct DensificationStats
{
	float xyz_gradient_accum, xyz_gradient_accum_abs;
	DensificationViewCount denom;
	DensificationViewCount ever_visible : 1, moment_start_step : kMomentStartStepBits;
};
static_assert(sizeof(DensificationStats) == kDensificationStatsWords * sizeof(int), "DensificationStats row width");

using EmaResidual = __half;

struct AdamPenalties
{
	float entropy_probability_cutoff;
	float normalized_penalty_limit;
};

struct AdamStep
{
	STORAGE::Parameter* xyz_param;
	std::make_unsigned_t<STORAGE::AdamElementWord>* xyz_moments;
	STORAGE::AdamExponent* xyz_exponents;
	STORAGE::Parameter* dc_param;
	STORAGE::AdamRgbBits* sh_state;
	STORAGE::AdamExponent* sh_exponents;
	STORAGE::Parameter* opacity_param;
	std::make_unsigned_t<STORAGE::AdamElementWord>* opacity_moments;
	STORAGE::AdamExponent* opacity_exponents;
	STORAGE::Parameter* scale_param;
	std::make_unsigned_t<STORAGE::AdamElementWord>* scale_moments;
	STORAGE::AdamExponent* scale_exponents;
	STORAGE::Parameter* rotation_param;
	std::make_unsigned_t<STORAGE::AdamElementWord>* rotation_moments;
	STORAGE::AdamExponent* rotation_exponents;
	int sparse;
	float opacity_raw_lr;
	const float* entropy_reciprocals;
	DensificationStats* densification_stats;
	float entropy_weight;
	AdamPenalties penalties;
	float xyz_step;
	float dc_step;
	float opacity_step;
	ScaleRegConfig scale_reg;
	float scale_step;
	float rotation_step;
	float beta1;
	float beta2;
	float eps;
	float inv_bias_correction2_sqrt;
	unsigned int adam_step;
	float sh_step;
	EmaResidual* ema_opacity;
	EmaResidual* ema_scaling;
	float ema_weight;
};

namespace ADAM
{
void commitEma(float* opacity, float* scaling, const EmaResidual* residual_opacity,
	const EmaResidual* residual_scaling, long long gaussian_count, float weight, cudaStream_t stream);
void rescaleEma(EmaResidual* residual_opacity, EmaResidual* residual_scaling, long long gaussian_count,
	float weight, cudaStream_t stream);
void loadEmaKernels();
}
