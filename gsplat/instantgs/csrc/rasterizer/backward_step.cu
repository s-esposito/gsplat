#include "rasterizer/kernels.h"

#include "common/cuda.cuh"
#include "common/overflow.cuh"
#include "rasterizer/projection.cuh"
#include "training/adam.cuh"

#include <algorithm>
#include <cuda_pipeline.h>
namespace cg = cooperative_groups;
REGISTER_PAIR_OVERFLOW_TU

__device__ __forceinline__ float length2D(const float x, const float y)
{
	return sqrtApprox(x * x + y * y);
}

namespace
{

__device__ __forceinline__ unsigned long long descendingBlockThreadRank()
{
	return (unsigned long long)(gridDim.x - 1u - blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ vec3 colorGradient(
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const uint32_t* clamped_bits, const int clamp_plane,
		const int idx)
{
	const float4 tail = reinterpret_cast<const float4*>(dL_dmean2D_conic_color + idx)[1];
	vec3 dL_dRGB(tail.y, tail.z, tail.w);
	const uint32_t* const clamp_word = clamped_bits + (idx >> 5);
	const uint32_t bit = 1u << (idx & 31);
	dL_dRGB.x *= (clamp_word[0] & bit) ? 0 : 1;
	dL_dRGB.y *= (clamp_word[clamp_plane] & bit) ? 0 : 1;
	dL_dRGB.z *= (clamp_word[2 * clamp_plane] & bit) ? 0 : 1;
	return dL_dRGB;
}

__device__ void computeColorFromSHPositionGradient(int idx, int deg, const vec3 pos,
	vec3 campos, const signed char* sh_rest, const vec3 dL_dRGB, vec3& direction_out,
	vec3& dL_dmean_accum)
{
	float inv_dir_len;
	const vec3 dir = viewDirection(pos - campos, inv_dir_len);

	ShRestReader sh(sh_rest, idx);

	direction_out = dir;

	vec3 dL_ddir(0.0f);
	const ShDirection d(dir);

	const auto add = [&](int k)
	{
		const vec3 derivative = shRestBasis<true>(k, d);
		const vec3 coefficient = sh[k];
		dL_ddir += derivative * dot(coefficient, dL_dRGB);
	};
	forEachRestCoefficient(deg, add);

	dL_dmean_accum += dnormvdv(dir, dL_ddir, inv_dir_len);
}

__device__ __forceinline__ float inverseDiagonalNumerator(const float opposite_diag, const float mixed,
	const float determinant_residual, const float direct_grad, const float off_diag_grad,
	const float opposite_grad)
{
	const float direct = -opposite_diag * opposite_diag * direct_grad;
	const float coupling = mixed * off_diag_grad;
	return (direct + coupling) + determinant_residual * opposite_grad;
}

// The mean gradient arrives in NDC units and picks up the focal length and inverse depth.

__device__ __forceinline__ float3 computeCov2DBackward(const int idx, const float3 mean, const vec3 scale,
	const mat3& R, const ViewIntrinsics& intrinsics, const float* view_matrix,
	const Mean2DConicColorGrad* dL_dmean2D_conic_color, const float2 grad2d, mat3& grad_scaled_rotation)
{
	const float h_x = intrinsics.focal_x, h_y = intrinsics.focal_y;
	const float limx = intrinsics.limx, limy = intrinsics.limy;
	const float3 dL_dconic = dL_dmean2D_conic_color[idx].dL_dconic2D;
	const float3 mean_view = transformPoint4x3(mean, view_matrix);

	const float inv_tz = rcpApprox(mean_view.z);
	const float2 ratios = perspectiveRatios(mean_view, inv_tz);
	const float3 t = clampCovarianceMean(ratios, mean_view.z, intrinsics);

	const float x_grad_mul = (ratios.x < -limx || ratios.x > limx) ? 0.0f : 1.0f;
	const float y_grad_mul = (ratios.y < -limy || ratios.y > limy) ? 0.0f : 1.0f;

	const ProjectedCov pc = projectCov(t, inv_tz, intrinsics, scale, R, view_matrix);
	const vec3 T0 = pc.T0, T1 = pc.T1;

	const float3 cov = pc.entries();
	const float a = cov.x + kFilterVariance;
	const float b = cov.y;
	const float c = cov.z + kFilterVariance;
	const float denom = a * c - b * b;
	constexpr float kInverseRegularizer = 0.0000001f;
	const float denom2inv = rcpApprox((denom * denom) + kInverseRegularizer);
	float dL_da = 0.0f, dL_db = 0.0f, dL_dc = 0.0f;
	if (denom2inv != 0.0f)
	{
		const float determinant_residual = denom - a * c;
		dL_da = denom2inv * inverseDiagonalNumerator(c, 2 * b * c, determinant_residual,
			dL_dconic.x, dL_dconic.y, dL_dconic.z);
		dL_dc = denom2inv * inverseDiagonalNumerator(a, 2 * a * b, determinant_residual,
			dL_dconic.z, dL_dconic.y, dL_dconic.x);

		const float cross_from_x = b * c * dL_dconic.x;
		const float cross_from_z = a * b * dL_dconic.z;
		const float cross_from_y = (denom + 2 * b * b) * dL_dconic.y;
		dL_db = (denom2inv * 2) * ((cross_from_x - cross_from_y) + cross_from_z);
	}

	const vec3 dL_du0 = (2.0f * dL_da) * pc.u0 + dL_db * pc.u1;
	const vec3 dL_du1 = (2.0f * dL_dc) * pc.u1 + dL_db * pc.u0;
	#pragma unroll
	for (int k = 0; k < 3; ++k)
	{
		grad_scaled_rotation[k] += dL_du0 * T0[k];
		grad_scaled_rotation[k] += dL_du1 * T1[k];
	}

	const vec3 depth_axis = projectAxis(scale, R, vec3(view_matrix[2], view_matrix[6], view_matrix[10]));
	const float dL_dJ02 = dot(depth_axis, dL_du0);
	const float dL_dJ12 = dot(depth_axis, dL_du1);
	const float inv_tz2 = inv_tz * inv_tz;
	const float gx = grad2d.x * intrinsics.inv_tan_fovx;
	const float gy = grad2d.y * intrinsics.inv_tan_fovy;
	const float dL_dtx = x_grad_mul * -h_x * inv_tz2 * dL_dJ02 + gx * inv_tz;
	const float dL_dty = y_grad_mul * -h_y * inv_tz2 * dL_dJ12 + gy * inv_tz;
	// Along a camera ray the projected mean is fixed and unfiltered covariance scales as z^-2.
	const float radial = cov.x * dL_da + cov.y * dL_db + cov.z * dL_dc;
	const float dL_dtz = -2.0f * inv_tz * radial - (ratios.x * dL_dtx + ratios.y * dL_dty);

	return transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);
}

struct GaussianActivations
{
	vec3 scale;
	vec4 rotation;
	float rotation_inv_norm;
	bool rotation_clamped;
};

__device__ __forceinline__ GaussianActivations activateGaussian(const vec3 scale_raw, const vec4 rotation_raw)
{
	const float norm_squared = rotationNormSquared(rotation_raw);
	const float inv_norm = rotationInverseNorm(norm_squared);
	return {activateScale(scale_raw), rotation_raw * inv_norm, inv_norm, norm_squared < kRotationNormSquaredFloor};
}

__device__ __forceinline__ vec4 quaternionNormalizationBackward(const vec4 rotation, const float inv_norm,
	const vec4 grad_normalized, const bool clamped)
{
	const float g_dot_q = clamped ? 0.0f : dot(grad_normalized, rotation);
	return (grad_normalized - rotation * g_dot_q) * inv_norm;
}

__device__ __forceinline__ void scaleRotationGrad(const GaussianActivations& act, const mat3& R,
	const mat3& grad_scaled_rotation, vec3& grad_scale, vec4& grad_rotation)
{
	const mat3 Rt = transpose(R);
	const mat3 dL_dMt = transpose(grad_scaled_rotation);
	const mat3 dL_dRt(dL_dMt[0] * act.scale.x, dL_dMt[1] * act.scale.y, dL_dMt[2] * act.scale.z);
	grad_scale = vec3(dot(Rt[0], dL_dRt[0]), dot(Rt[1], dL_dRt[1]), dot(Rt[2], dL_dRt[2]));
	grad_rotation = quatToRotationBackward(act.rotation, dL_dRt);
	grad_rotation = quaternionNormalizationBackward(act.rotation, act.rotation_inv_norm, grad_rotation, act.rotation_clamped);
}

__device__ __forceinline__ float2 meanGrad2D(const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const size_t f)
{
	return dL_dmean2D_conic_color[f].dL_dmean2D;
}
__device__ __forceinline__ float2 absGrad2D(const float2* __restrict__ dL_dmean2D_abs, const size_t f)
{
	return dL_dmean2D_abs != nullptr ? dL_dmean2D_abs[f] : make_float2(0.f, 0.f);
}

__device__ __forceinline__ void addDensificationStats(DensificationStats& stats, const float2 grad,
	const float2 abs_grad)
{
	stats.xyz_gradient_accum += length2D(grad.x, grad.y);
	stats.xyz_gradient_accum_abs += length2D(abs_grad.x, abs_grad.y);
	++stats.denom;
}

struct CovarianceBackwardResult
{
	float3 mean_gradient;
	unsigned int update_mask;
	OpacityEntropy opacity_only;
};

template<int B>
__device__ __forceinline__ bool renderGradientIsZero(
	const float* __restrict__ projected_grads, const int P, const int idx, const unsigned int visible_views)
{
	if (projected_grads[projected_grads::opacityOffset(B, P) + idx] != 0.f)
		return false;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(visible_views, v))
			continue;
		const float4* const record = reinterpret_cast<const float4*>(projected_grads)
			+ projected_grads::kRecordVectors * ((size_t)v * (size_t)P + (size_t)idx);
		const float4 a = record[0], b = record[1];
		const uint32_t bits = __float_as_uint(a.x) | __float_as_uint(a.y) | __float_as_uint(a.z) | __float_as_uint(a.w)
			| __float_as_uint(b.x) | __float_as_uint(b.y) | __float_as_uint(b.z) | __float_as_uint(b.w);
		if ((bits & 0x7fffffffu) != 0u)
			return false;
	}
	return true;
}

template<int B>
struct BatchIntrinsics
{
	ViewIntrinsics view[B];
};
}

template<int B>
__device__ __forceinline__ CovarianceBackwardResult computeCov2DAndStep(const int idx, const int P,
	const unsigned int visible_views, const float3* __restrict__ means, const vec3* __restrict__ scales,
	const vec4* __restrict__ rotations, const BatchIntrinsics<B>& intrinsics, const float* __restrict__ viewmatrix,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const CameraImageIndicesFor<B>& image_indices, const AdamStep& step, float3& mean)
{
	__shared__ float scale_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	__shared__ float rotation_gradient_warp[kShBatchThreads / 32][warpScratchFloats(4)];
	const int lane = (int)(threadIdx.x & 31);
	const int warp = (int)(threadIdx.x >> 5);
	const bool valid = idx < P;
	const bool visible_any = visible_views != 0u;
	CovarianceBackwardResult result{};
	if (__any_sync(kFullMask, valid && (step.sparse == 0 || visible_any)))
		covAdamPrefetchWarpGaussians(step, idx - lane);
	vec3 scale_raw(0.0f);
	vec4 rotation_raw(0.0f);
	if (visible_any)
	{
		scale_raw = scales[idx];
		rotation_raw = loadRotation(rotations, idx);
		mean = means[idx];
	}
	const bool skip_main_update = visible_any && step.sparse != 0
		&& renderGradientIsZero<B>(reinterpret_cast<const float*>(dL_dmean2D_conic_color), P, idx, visible_views);
	mat3 R;
	GaussianActivations activations{};
	if (visible_any && !skip_main_update)
	{
		activations = activateGaussian(scale_raw, rotation_raw);
		R = quatToRotation(activations.rotation);
	}
	const unsigned int cov_views = skip_main_update ? 0u : visible_views;
	if (skip_main_update && step.entropy_weight != 0.0f)
	{
		const float raw = step.opacity_param[idx];
		result.opacity_only = opacityEntropy<B>(step, sigmoidApprox(raw), raw, visible_views);
	}

	static_assert(kRegisterViews == 2, "the register views below");
	const float2 grad2d_views[kRegisterViews] = {
		viewVisible(visible_views, 0) ? meanGrad2D(dL_dmean2D_conic_color, idx) : make_float2(0.f, 0.f),
		viewVisible(visible_views, 1) ? meanGrad2D(dL_dmean2D_conic_color, (size_t)P + idx) : make_float2(0.f, 0.f)};
	const auto grad2d = [&](const int v)
	{
		return v < kRegisterViews ? grad2d_views[v] : meanGrad2D(dL_dmean2D_conic_color, (size_t)P * (size_t)v + idx);
	};
	mat3 grad_scaled_rotation(0.0f);
	float3 mean_grad = {0.0f, 0.0f, 0.0f};
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(cov_views, v))
			continue;
		const float3 mean_grad_v = computeCov2DBackward(idx, mean, activations.scale, R, intrinsics.view[v],
			viewmatrix + 16u * (unsigned)image_indices.index[v],
			dL_dmean2D_conic_color + (size_t)P * (size_t)v, grad2d(v), grad_scaled_rotation);
		mean_grad.x = v == 0 ? mean_grad_v.x : mean_grad.x + mean_grad_v.x;
		mean_grad.y = v == 0 ? mean_grad_v.y : mean_grad.y + mean_grad_v.y;
		mean_grad.z = v == 0 ? mean_grad_v.z : mean_grad.z + mean_grad_v.z;
	}
	if (step.densification_stats != nullptr && visible_any)
	{
		DensificationStats stats = step.densification_stats[idx];
		#pragma unroll
		for (int v = 0; v < B; ++v)
			if (viewVisible(visible_views, v))
				addDensificationStats(stats, grad2d(v), absGrad2D(dL_dmean2D_abs, (size_t)P * (size_t)v + idx));
		stats.ever_visible = 1;
		step.densification_stats[idx] = stats;
	}
	if (visible_any && !skip_main_update)
		result.mean_gradient = mean_grad;

	const bool update = valid && (step.sparse == 0 || visible_any) && !skip_main_update;
	vec3 grad_scale(0.f);
	vec4 grad_rotation(0.f);
	if (update && visible_any)
		scaleRotationGrad(activations, R, grad_scaled_rotation, grad_scale, grad_rotation);
	float* scale_warp = scale_gradient_warp[warp];
	float* rotation_warp = rotation_gradient_warp[warp];
	stageWarpGradient<3>(scale_warp, lane, {grad_scale.x, grad_scale.y, grad_scale.z});
	stageWarpGradient<4>(rotation_warp, lane, {grad_rotation.x, grad_rotation.y, grad_rotation.z, grad_rotation.w});
	const unsigned int update_mask = __ballot_sync(kFullMask, update);
	__syncwarp();
	mainAdamStepWarpGaussians<3, true>(step, step.scale_param, step.scale_moments, step.scale_exponents,
		idx, P, ScratchGradient{scale_warp}, update_mask, step.scale_step, kAdamStreamScale, 0.0f,
		step.ema_scaling);
	mainAdamStepWarpGaussians<4>(step, step.rotation_param, step.rotation_moments, step.rotation_exponents,
		idx, P, ScratchGradient{rotation_warp}, update_mask, step.rotation_step, kAdamStreamRotation, 0.0f);
	result.update_mask = update_mask;
	return result;
}

template<int B>
__device__ __forceinline__ void computeColorFromSHAndStep(const int idx, const int P, const unsigned int visible_views,
	const float3 mean, const CovarianceBackwardResult& covariance, const int degree,
	const signed char* __restrict__ sh_rest, const uint32_t* __restrict__ clamped_bits,
	const vec3* __restrict__ campos, const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color,
	const float* __restrict__ dL_dopacity, const CameraImageIndicesFor<B>& image_indices,
	const ShAdamState& sh_adam, const AdamStep& step)
{
	extern __shared__ float sh_batch_view_stage[];
	const bool visible_any = visible_views != 0u;
	const bool update_self = viewVisible(covariance.update_mask, threadIdx.x & 31);
	const unsigned int color_views = update_self ? visible_views : 0u;
	const bool warp_update_color = __any_sync(kFullMask, update_self);
	const vec3 pos(mean.x, mean.y, mean.z);
	vec3 xyz_accum(0.f);
	if (visible_any)
		xyz_accum = vec3(covariance.mean_gradient.x, covariance.mean_gradient.y, covariance.mean_gradient.z);
	constexpr int EARLY = B < 4 ? B : 4;
	vec3 color_gradient[EARLY];
	#pragma unroll
	for (int v = 0; v < EARLY; ++v)
		if (viewVisible(color_views, v))
			color_gradient[v] = colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v,
				clamped_bits + v * visibilityWords(P), B * visibilityWords(P), idx);
	const bool warp_visible = __any_sync(kFullMask, color_views != 0u);
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpGaussians(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
	{
		const int lane = (int)(threadIdx.x & 31);
		const int warp_first_gaussian = idx - lane;
		const void* line = nullptr;
		if (lane == 0) line = step.opacity_param + warp_first_gaussian;
		else if (lane == 1) line = step.opacity_moments + warp_first_gaussian;
		if (line != nullptr)
			prefetchL2(line);
	}
	if (degree > 0 && warp_visible)
		shAdamPrefetchWarpValues(sh_adam, idx - (int)(threadIdx.x & 31), degree);
	if (warp_update_color)
		mainAdamPrefetchWarpGaussians(step, idx - (int)(threadIdx.x & 31));

	vec3 direction[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	vec3 gradient[kRegisterViews] = {vec3(0.f), vec3(0.f)};
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(color_views, v))
			continue;
		vec3 direction_v(0.f);
		const vec3 gradient_v = v < EARLY ? color_gradient[v]
			: colorGradient(dL_dmean2D_conic_color + (size_t)P * (size_t)v, clamped_bits + v * visibilityWords(P),
				B * visibilityWords(P), idx);
		if (degree > 0)
			computeColorFromSHPositionGradient(idx, degree, pos, campos[image_indices.index[v]], sh_rest,
				gradient_v, direction_v, xyz_accum);
		if (v < kRegisterViews)
		{
			direction[v] = direction_v;
			gradient[v] = gradient_v;
		}
		else
			shStoreBatchStage(sh_batch_view_stage, v - kRegisterViews, direction_v, gradient_v);
	}

	vec3 dc_gradient(0.f);
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		if (!viewVisible(color_views, v))
			continue;
		vec3 gradient_v;
		if (v < kRegisterViews)
			gradient_v = gradient[v];
		else
			gradient_v = stagedGradient(shBatchStageBase(sh_batch_view_stage, v - kRegisterViews));
		dc_gradient = B == 1 ? SH_C0 * gradient_v : dc_gradient + SH_C0 * gradient_v;
	}
	__shared__ float xyz_gradient_warp[kShBatchThreads / 32][warpScratchFloats(3)];
	float* xyz_scratch = xyz_gradient_warp[threadIdx.x >> 5];
	stageWarpGradient<3>(xyz_scratch, (int)(threadIdx.x & 31), {xyz_accum.x, xyz_accum.y, xyz_accum.z});
	const unsigned int update_mask = covariance.update_mask;
	__syncwarp();
	const float dc_gradients[3] = {dc_gradient.x, dc_gradient.y, dc_gradient.z};
	dcAdamStepGaussian(step, idx, P, dc_gradients, update_self, update_mask);
	mainAdamStepWarpGaussians<3>(step, step.xyz_param, step.xyz_moments, step.xyz_exponents,
		idx, P, ScratchGradient{xyz_scratch}, update_mask, step.xyz_step, kAdamStreamXyz, 0.0f);

	float opacity_gradient = 0.0f;
	float opacity_entropy = 0.0f;
	bool opacity_step = update_self;
	if (covariance.opacity_only.applies)
	{
		opacity_step = true;
		opacity_entropy = covariance.opacity_only.gradient;
	}
	if (update_self)
	{
		const float raw = step.opacity_param[idx];
		const float sig = sigmoidApprox(raw);
		const float accumulated = visible_any ? dL_dopacity[idx] : 0.0f;
		opacity_gradient = accumulated * (1.0f - sig) * sig;
		if (step.entropy_weight != 0.0f)
			opacity_entropy = opacityEntropy<B>(step, sig, raw, visible_views).gradient;
	}
	mainAdamStepWarpGaussians<1>(step, step.opacity_param, step.opacity_moments, step.opacity_exponents, idx, P,
		RegisterGradient{opacity_gradient}, __ballot_sync(kFullMask, opacity_step), step.opacity_step,
		kAdamStreamOpacity, opacity_entropy, step.ema_opacity);

	shAdamStepGaussian<B>(sh_adam, idx, degree, direction, gradient, color_views, sh_batch_view_stage,
		step.sh_step, step.inv_bias_correction2_sqrt, step.adam_step);
}

template<int B>
__global__ void __launch_bounds__(kShBatchThreads) preprocessAndStepCUDA(const int P, const int degree,
	const float3* __restrict__ means, const unsigned int* __restrict__ visibility_filter_bits,
	const vec3* __restrict__ scales, const vec4* __restrict__ rotations, const BatchIntrinsics<B> intrinsics,
	const float* __restrict__ viewmatrix, const signed char* __restrict__ sh_rest,
	const uint32_t* __restrict__ clamped_bits, const vec3* __restrict__ campos,
	const Mean2DConicColorGrad* __restrict__ dL_dmean2D_conic_color, const float2* __restrict__ dL_dmean2D_abs,
	const float* __restrict__ dL_dopacity, const CameraImageIndicesFor<B> image_indices,
	const __grid_constant__ ShAdamState sh_adam, const __grid_constant__ AdamStep step)
{
	if (pair_overflow::overflowed())
		return;
	static_assert(B >= 1 && B <= kMaxBatchViews, "one to kMaxBatchViews views");
	const int idx = (int)descendingBlockThreadRank();
	unsigned int visible_views = 0u;
	if constexpr (B == 1)
		visible_views = idx < P && gaussianVisible(visibility_filter_bits, idx);
	else if (idx < P)
	{
		#pragma unroll
		for (int v = 0; v < B; ++v)
			visible_views |= (unsigned int)gaussianVisible(visibility_filter_bits + v * visibilityWords(P), idx) << v;
	}
	float3 mean = {0.0f, 0.0f, 0.0f};
	const auto covariance = computeCov2DAndStep<B>(idx, P, visible_views, means, scales,
		rotations, intrinsics, viewmatrix, dL_dmean2D_conic_color, dL_dmean2D_abs, image_indices, step, mean);
	computeColorFromSHAndStep<B>(idx, P, visible_views, mean, covariance, degree, sh_rest, clamped_bits,
		campos, dL_dmean2D_conic_color, dL_dopacity, image_indices, sh_adam, step);
}

void BACKWARD::preprocessAndStep(int B, int P, int degree, const float3* means,
	const unsigned int* visibility_filter_bits, const vec3* scales, const vec4* rotations, int width, int height,
	const float* tan_fovx, const float* tan_fovy, const float* viewmatrix, const signed char* sh_rest,
	const uint32_t* clamped_bits, const vec3* campos, const Mean2DConicColorGrad* dL_dmean2D_conic_color,
	const float2* dL_dmean2D_abs, const float* dL_dopacity, const CameraImageIndices& image_indices,
	const ShAdamState& sh, const AdamStep& step, cudaStream_t stream, launch_graph::List* record)
{
	dispatchBatch<1>(B, [&](auto b) {
		constexpr int batch = decltype(b)::value;
		BatchIntrinsics<batch> intrinsics;
		for (int v = 0; v < batch; ++v)
			intrinsics.view[v] = viewIntrinsics(width, height, tan_fovx[v], tan_fovy[v]);
		launch_graph::launchOrRecord(stream, record, preprocessAndStepCUDA<batch>, dim3(blocksFor(P, kShBatchThreads)),
			dim3(kShBatchThreads), shBatchStageBytes(batch),
			P, degree, means, visibility_filter_bits, scales, rotations,
			intrinsics, viewmatrix, sh_rest, clamped_bits, campos, dL_dmean2D_conic_color, dL_dmean2D_abs,
			dL_dopacity, CameraImageIndicesFor<batch>(image_indices), sh, step);
	});
}

void BACKWARD::loadStepKernels(int B)
{
	dispatchBatch<1>(B, [](auto b) { loadKernels("backward kernel load", preprocessAndStepCUDA<decltype(b)::value>); });
}
