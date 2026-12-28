// The second half of InstantGS's backward pass, from the gradients of the projected Gaussians to those of the
// parameters. InstantGS steps Adam in the same kernel (preprocessAndStepCUDA); this one writes the gradients out.
// It includes InstantGS's file, which is therefore not compiled on its own, to share its projection code.
#include "rasterizer/backward_step.cu"
#include "rasterizer/buffers.h"
#include "renderer/gradients.h"

namespace
{
template<int B>
__global__ void parameterGradientsCUDA(const int P, const int degree, const float3* __restrict__ means,
	const uint32_t* __restrict__ visibility, const vec3* __restrict__ scales, const vec4* __restrict__ rotations,
	const float* __restrict__ opacities, const signed char* __restrict__ sh_rest, const BatchIntrinsics<B> intrinsics,
	const float* __restrict__ viewmatrix, const vec3* __restrict__ campos, const uint32_t* __restrict__ clamped_bits,
	const Mean2DConicColorGrad* __restrict__ projected, const float* __restrict__ dL_dopacity,
	const ParameterGradients out)
{
	const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (idx >= P)
		return;
	const int words = visibilityWords(P);
	vec3 grad_mean(0.f), grad_scale(0.f), grad_sh[1 + kShRestCoefficients];
	vec4 grad_rotation(0.f);
	#pragma unroll
	for (int k = 0; k <= kShRestCoefficients; ++k)
		grad_sh[k] = vec3(0.f);
	float grad_opacity = 0.f;

	unsigned int views = 0u;
	#pragma unroll
	for (int v = 0; v < B; ++v)
		views |= (unsigned int)gaussianVisible(visibility + v * words, idx) << v;
	if (views != 0u)
	{
		const float3 mean = means[idx];
		const GaussianActivations act = activateGaussian(scales[idx], loadRotation(rotations, idx));
		const mat3 R = quatToRotation(act.rotation);
		mat3 grad_scaled_rotation(0.0f);
		#pragma unroll 1
		for (int v = 0; v < B; ++v)
		{
			if (!viewVisible(views, v))
				continue;
			const Mean2DConicColorGrad* const grads = projected + (size_t)P * v;
			const float3 g = computeCov2DBackward(idx, mean, act.scale, R, intrinsics.view[v], viewmatrix + 16 * v, grads,
				meanGrad2D(grads, idx), grad_scaled_rotation);
			grad_mean += vec3(g.x, g.y, g.z);
			const vec3 color = colorGradient(grads, clamped_bits + v * words, B * words, idx);
			grad_sh[0] += SH_C0 * color;
			if (degree == 0)
				continue;
			vec3 direction(0.f);
			computeColorFromSHPositionGradient(idx, degree, vec3(mean.x, mean.y, mean.z), campos[v], sh_rest, color,
				direction, grad_mean);
			const ShDirection d(direction);
			forEachRestCoefficient(degree, [&](int k) { grad_sh[1 + k] += shRestBasis(k, d) * color; });
		}
		scaleRotationGrad(act, R, grad_scaled_rotation, grad_scale, grad_rotation);
		const float opacity = sigmoidApprox(opacities[idx]);
		grad_opacity = dL_dopacity[idx] * (1.0f - opacity) * opacity;
	}
	out.means[idx] = {grad_mean.x, grad_mean.y, grad_mean.z};
	out.scales[idx] = {grad_scale.x, grad_scale.y, grad_scale.z};
	out.rotations[idx] = {grad_rotation.x, grad_rotation.y, grad_rotation.z, grad_rotation.w};
	out.opacities[idx] = grad_opacity;
	// Four coefficients of three channels in three words
	float4* const sh = out.sh + (size_t)idx * 12;
	#pragma unroll
	for (int k = 0; k < 4; ++k)
	{
		const vec3 *const g = grad_sh + 4 * k;
		sh[3 * k] = {g[0].x, g[0].y, g[0].z, g[1].x};
		sh[3 * k + 1] = {g[1].y, g[1].z, g[2].x, g[2].y};
		sh[3 * k + 2] = {g[2].z, g[3].x, g[3].y, g[3].z};
	}
}

__global__ void packShRestCUDA(const float* __restrict__ sh, const int P, signed char* __restrict__ out)
{
	const int lane = (int)threadIdx.x, first = (int)blockIdx.x * kExponentBlockGaussians;
	const bool live = first + lane < P;
	#pragma unroll 1
	for (int k = 0; k < kShRestCoefficients; ++k)
	{
		signed char code[kShChannels];
		unsigned int exponents = 0u;
		#pragma unroll
		for (int c = 0; c < kShChannels; ++c)
		{
			const float value = live ? sh[((size_t)(first + lane) * (1 + kShRestCoefficients) + 1 + k) * kShChannels + c] : 0.f;
			const int exponent = ADAM::shRestExponent(warpMaxAbsLive(value, live));
			code[c] = ADAM::quantizeShRest(value, exponent, 0.5f);
			exponents |= (unsigned int)(exponent & 0xff) << (8 * c);
		}
		signed char* const row = shRestRow(out, k, first);
		reinterpret_cast<unsigned short*>(row)[lane] = packShRedGreen(code[0], code[1]);
		row[kShBlueOffset + lane] = code[2];
		if (lane == 0)
			reinterpret_cast<unsigned int*>(recordRow<kShRestRows>(out, kShRestValues, first))[k] = exponents;
	}
}
}

void packShRest(const float* sh, int P, signed char* out, cudaStream_t stream)
{
	launch_graph::launchKernel(stream, packShRestCUDA, dim3(blocksFor(P, kExponentBlockGaussians)),
		dim3(kExponentBlockGaussians), 0u, sh, P, out);
}

void parameterGradients(const CudaRasterizer::Rasterizer::Cameras& cams,
	const CudaRasterizer::Rasterizer::GaussianInputs& scene, int width, int height, char* geometry,
	const float* projected_grads, const ParameterGradients& out, cudaStream_t stream)
{
	auto cursor = reinterpret_cast<std::uintptr_t>(geometry);
	const auto state = CudaRasterizer::GeometryState::fromChunk(cursor, (size_t)cams.B * scene.P);
	dispatchBatch<1>(cams.B, [&](auto b) {
		constexpr int B = decltype(b)::value;
		BatchIntrinsics<B> intrinsics;
		for (int v = 0; v < B; ++v)
			intrinsics.view[v] = viewIntrinsics(width, height, cams.tan_fovx[v], cams.tan_fovy[v]);
		constexpr int kThreads = 128;
		launch_graph::launchKernel(stream, parameterGradientsCUDA<B>, dim3(blocksFor(scene.P, kThreads)), dim3(kThreads), 0u,
			scene.P, scene.D, (const float3*)scene.means3D, (const uint32_t*)state.visibility_filter_bits,
			(const vec3*)scene.scales, (const vec4*)scene.rotations, scene.opacities, scene.sh_rest, intrinsics,
			cams.viewmatrix, (const vec3*)cams.campos, (const uint32_t*)state.clamped_bits,
			(const Mean2DConicColorGrad*)projected_grads,
			projected_grads + projected_grads::opacityOffset(B, scene.P), out);
	});
}
