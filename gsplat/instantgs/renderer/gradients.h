#pragma once
#include "rasterizer/rasterizer.h"

// Gradients of the raw parameters, [P, ...]: log scales, unnormalized wxyz rotations, opacity logits.
struct ParameterGradients
{
	float3* means;
	float3* scales;
	float4* rotations;
	float* opacities;
	float4* sh;  // [P, 16, 3], 12 words per Gaussian
};

// SH bands 1 to 3 in InstantGS's 8 bits: for 32 Gaussians at a time, one exponent per coefficient and channel.
// sh is [P, 16, 3]; out is [P rounded up to 32, kShRestRows].
void packShRest(const float* sh, int P, signed char* out, cudaStream_t stream);

// projected_grads holds the opacities' gradients per view, [B, P] from projected_grads::opacityOffset(B, P)
void parameterGradients(const CudaRasterizer::Rasterizer::Cameras& cams,
	const CudaRasterizer::Rasterizer::GaussianInputs& scene, int width, int height, char* geometry,
	const float* projected_grads, const ParameterGradients& out, cudaStream_t stream);
