// L1 and SSIM (the usual 11x11 Gaussian window, over the pixels whose window lies inside the image) with their gradient,
// in one pass over the images. InstantGS's own loss kernel (training/loss.cu) has a 3x3 window; its idea is used here:
// each thread walks down one column and keeps the vertical filters' partial sums in registers.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros.h>
#include <torch/csrc/utils/pybind.h>

#include "common/cuda.cuh"

namespace
{
constexpr int kRadius = 5, kTaps = 2 * kRadius + 1;
constexpr int kHalo = 2 * kRadius;  // the gradient filters the SSIM's derivatives, which filter the images
constexpr int kThreads = 128, kColumns = kThreads - 2 * kHalo, kRows = 192;

__device__ __forceinline__ float weight(int k)
{
	static constexpr float weights[kRadius + 1] = {0.26601171493530273f, 0.21300552785396576f, 0.10936068743467331f,
		0.036000773310661316f, 0.0075987582094967365f, 0.001028380123898387f};
	return weights[k < kRadius ? kRadius - k : k - kRadius];
}

// Takes one row's value, returns the filtered value of the row kRadius above
__device__ __forceinline__ float filterDown(float partial[kTaps - 1], const float value)
{
	const float sum = partial[0] + weight(0) * value;
	#pragma unroll
	for (int k = 0; k < kTaps - 2; ++k)
		partial[k] = partial[k + 1] + weight(k + 1) * value;
	partial[kTaps - 2] = weight(kTaps - 1) * value;
	return sum;
}

// One block: kColumns x kRows pixels of one channel of one view. sums is [views, 2]: the absolute errors and the SSIM.
__global__ void l1SsimCUDA(const int H, const int W, const int channels, const int strips_x, const float C1, const float C2,
	const float l1_weight, const float ssim_weight, const float* __restrict__ image, const float* __restrict__ target,
	float* __restrict__ grad, float* __restrict__ sums)
{
	__shared__ float pixels[2][kThreads];
	__shared__ float derivatives[3][kThreads];
	__shared__ float totals[2][kThreads];

	const int tid = threadIdx.x, x = (int)(blockIdx.x % strips_x) * kColumns + tid - kHalo;
	const int y0 = (int)(blockIdx.x / strips_x) * kRows, y1 = min(y0 + kRows, H);
	const size_t plane = (size_t)blockIdx.y * H * W;
	const bool in_image = x >= 0 && x < W, in_ssim = x >= kRadius && x < W - kRadius;
	const bool filters = tid >= kRadius && tid < kThreads - kRadius, owns = tid >= kHalo && tid < kThreads - kHalo && x < W;

	enum { X, Y, XX, YY, XY, kMoments };
	float moment_sums[kMoments][kTaps - 1] = {}, derivative_sums[3][kTaps - 1] = {};
	float l1 = 0.f, ssim = 0.f;
	for (int row = y0 - kHalo; row < y1 + kHalo; ++row)
	{
		const bool reads = in_image && row >= 0 && row < H;
		const size_t at = plane + (size_t)max(row, 0) * W + max(x, 0);
		pixels[0][tid] = reads ? image[at] : 0.f;
		pixels[1][tid] = reads ? target[at] : 0.f;
		__syncthreads();

		// The images' moments around the row kRadius above, and the SSIM's derivatives with respect to them
		const int middle = row - kRadius;
		float3 d = {0.f, 0.f, 0.f};
		if (filters)
		{
			float across[kMoments] = {};
			#pragma unroll
			for (int k = 0; k < kTaps; ++k)
			{
				const float a = pixels[0][tid + k - kRadius], b = pixels[1][tid + k - kRadius];
				const float wa = weight(k) * a, wb = weight(k) * b;
				across[X] += wa;
				across[Y] += wb;
				across[XX] += wa * a;
				across[YY] += wb * b;
				across[XY] += wa * b;
			}
			float m[kMoments];
			#pragma unroll
			for (int i = 0; i < kMoments; ++i)
				m[i] = filterDown(moment_sums[i], across[i]);
			if (in_ssim && middle >= kRadius && middle < H - kRadius)
			{
				const float A = 2.f * m[X] * m[Y] + C1, B = 2.f * (m[XY] - m[X] * m[Y]) + C2;
				const float C = m[X] * m[X] + m[Y] * m[Y] + C1, D = m[XX] - m[X] * m[X] + m[YY] - m[Y] * m[Y] + C2;
				const float inverse = 1.f / (C * D), value = A * B * inverse;
				d.y = -value * C * inverse;       // by the mean of x^2
				d.z = 2.f * A * inverse;          // by the mean of xy
				d.x = 2.f * m[Y] * B * inverse - 2.f * m[X] * (value * D * inverse + d.y) - m[Y] * d.z;  // by the mean of x
				if (owns && middle >= y0 && middle < y1)
					ssim += value;
			}
		}
		derivatives[0][tid] = d.x;
		derivatives[1][tid] = d.y;
		derivatives[2][tid] = d.z;
		__syncthreads();

		if (owns)
		{
			float filtered[3];
			#pragma unroll
			for (int i = 0; i < 3; ++i)
			{
				float across = 0.f;
				#pragma unroll
				for (int k = 0; k < kTaps; ++k)
					across += weight(k) * derivatives[i][tid + k - kRadius];
				filtered[i] = filterDown(derivative_sums[i], across);
			}
			const int y = row - kHalo;
			if (y >= y0)
			{
				const size_t pixel = plane + (size_t)y * W + x;
				const float a = image[pixel], b = target[pixel], error = a - b;
				l1 += fabsf(error);
				grad[pixel] = l1_weight * (float)((error > 0.f) - (error < 0.f))
					+ ssim_weight * (filtered[0] + 2.f * a * filtered[1] + b * filtered[2]);
			}
		}
		__syncthreads();  // before the next row overwrites the shared values
	}

	totals[0][tid] = l1;
	totals[1][tid] = ssim;
	__syncthreads();
	if (tid < 2)
	{
		float total = 0.f;
		for (int i = 0; i < kThreads; ++i)
			total += totals[tid][i];
		atomicAdd(sums + 2 * (blockIdx.y / channels) + tid, total);
	}
}
}

namespace instantgs
{
// Images [V, C, H, W] in fp32. The gradient of l1_weight * (sum of |image - target|) + ssim_weight * (sum of the SSIM),
// and both sums per view, [V, 2].
std::tuple<at::Tensor, at::Tensor> l1Ssim(const at::Tensor& image, const at::Tensor& target, float l1_weight, float ssim_weight)
{
	TORCH_CHECK(image.dim() == 4 && image.is_cuda() && target.is_cuda() && image.sizes().equals(target.sizes())
		&& image.scalar_type() == at::kFloat && target.scalar_type() == at::kFloat, "two fp32 [V, C, H, W] images on the GPU");
	const c10::cuda::CUDAGuard guard(image.device());
	const auto x = image.detach().contiguous(), y = target.detach().contiguous();
	const int V = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
	auto grad = at::empty_like(x), sums = at::zeros({V, 2}, x.options());
	const int strips_x = (W + kColumns - 1) / kColumns, strips_y = (H + kRows - 1) / kRows;
	launch_graph::launchKernel(c10::cuda::getCurrentCUDAStream().stream(), l1SsimCUDA, dim3(strips_x * strips_y, V * C),
		dim3(kThreads), 0u, H, W, C, strips_x, 0.01f * 0.01f, 0.03f * 0.03f, l1_weight, ssim_weight, x.data_ptr<float>(),
		y.data_ptr<float>(), grad.data_ptr<float>(), sums.data_ptr<float>());
	return {grad, sums};
}

void bindL1Ssim(pybind11::module_& m) { m.def("l1_ssim", &l1Ssim); }
}
