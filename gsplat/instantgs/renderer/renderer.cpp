// InstantGS's training renderer on its own: draw a batch of views, then turn any gradient of their pixels into
// gradients of the parameters. InstantGS joins the same steps with its loss and Adam in trainingForward and
// backwardAndApplyAdam (tensors.cpp).
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <stdexcept>

#include "common/launch_graph.h"
#include "rasterizer/buffers.h"
#include "rasterizer/pairs.h"
#include "renderer/gradients.h"
#include "scene.h"
#include "tensors.h"
#include "training/training.h"

namespace instantgs
{
using CudaRasterizer::Rasterizer;

struct Renderer
{
	at::Tensor background;
	std::array<float, 3> color;
	float compact_box_mult, depth_scale;
	ForwardScratch scratch;
	at::Tensor projected_grads;
	launch_graph::List list;
	launch_graph::Graph graph;

	// The last draw, which backward() needs
	GaussianParameters parameters;
	at::Tensor viewmats, centers, pixels;
	std::vector<float> tan_x, tan_y;
	int width = 0, height = 0, degree = 0;
	Rasterizer::ForwardResult drawn{};

	Renderer(const at::Tensor& background, float compact_box_mult, float depth_scale)
		: background(background.to(at::kFloat).cuda().contiguous()), compact_box_mult(compact_box_mult),
		  depth_scale(depth_scale), scratch(this->background.options()),
		  projected_grads(at::empty({0}, this->background.options()))
	{
		const auto host = this->background.cpu();
		for (int c = 0; c < 3; ++c)
			color[c] = host.data_ptr<float>()[c];
	}

	Rasterizer::Cameras cameras() const
	{
		return {(int)tan_x.size(), viewmats.data_ptr<float>(), centers.data_ptr<float>(), tan_x.data(), tan_y.data(),
			CameraImageIndices{{0, 1, 2, 3, 4, 5, 6, 7}}, depth_scale};
	}

	Rasterizer::GaussianInputs gaussians() const
	{
		return {(int)parameters.xyz.size(0), degree, parameters.xyz.data_ptr<float>(), parameters.dc.data_ptr<float>(),
			(const signed char*)parameters.sh_rest.data_ptr(), parameters.opacity.data_ptr<float>(),
			parameters.scaling.data_ptr<float>(), parameters.rotation.data_ptr<float>(), compact_box_mult};
	}

	// Views [B, 4, 4] are world to camera, transposed. The pixels are FP16 [B, 3, ceil(H / 2), W, 2]: the last axis
	// holds two rows.
	at::Tensor forward(const at::Tensor& means, const at::Tensor& rotations, const at::Tensor& scales,
		const at::Tensor& opacities, const at::Tensor& sh, at::Tensor views,
		at::Tensor view_centers, std::vector<float> tan_fovx, std::vector<float> tan_fovy, int w, int h, int sh_degree)
	{
		const c10::cuda::CUDAGuard guard(background.device());
		const auto stream = c10::cuda::getCurrentCUDAStream().stream();
		const int device = background.get_device(), B = (int)tan_fovx.size(), P = (int)means.size(0);
		if (B < 1 || B > kMaxBatchViews || P < 1)
			throw py::value_error(c10::str("a draw takes 1 to ", kMaxBatchViews, " views and at least 1 Gaussian, got ",
				B, " and ", P));
		TORCH_CHECK(sh.dim() == 3 && sh.size(1) == 1 + kShRestCoefficients && sh.size(2) == 3, "sh must be [N, 16, 3], got ",
			sh.sizes());
		const auto raw = [](const at::Tensor& x) { return x.detach().to(at::kFloat).contiguous(); };
		const auto all_sh = raw(sh);
		parameters = {raw(means), raw(opacities), raw(scales), raw(rotations), all_sh.select(1, 0).contiguous(),
			at::empty({wholeExponentBlocks((int64_t)P), kShRestRows}, background.options().dtype(at::kChar))};
		packShRest(all_sh.data_ptr<float>(), P, (signed char*)parameters.sh_rest.data_ptr(), stream);
		viewmats = std::move(views);
		centers = std::move(view_centers);
		tan_x = std::move(tan_fovx);
		tan_y = std::move(tan_fovy);
		width = w, height = h, degree = sh_degree;
		try
		{
			CudaRasterizer::selectTrainingRoute(device, B > 1);
		}
		catch (const std::runtime_error&)  // not prepared yet, or reset by a training run
		{
			CudaRasterizer::prepareTrainingRoutes(device, {{B, false, false}});
		}

		if (scratch.binning.numel() == 0)
			CudaRasterizer::invalidateBinningCounterReuse();
		const auto resize = [](at::Tensor& buffer, const char* name) {
			return [&buffer, name](size_t bytes) {
				if ((size_t)buffer.numel() < bytes)
					ReserveStateBufferCUDA(buffer, (int64_t)(bytes + bytes / 8), name);
				return reinterpret_cast<char*>(buffer.data_ptr());
			};
		};
		const Rasterizer::ResizeBuffers buffers{resize(scratch.geom, "geometry"), resize(scratch.binning, "binning"),
			resize(scratch.img, "image"), resize(scratch.sample, "samples")};
		const int64_t tiles = horizontalTiles((int64_t)w) * verticalTiles((int64_t)h);
		const auto tile_orders = at::empty({B * tiles}, background.options().dtype(at::kInt));
		Rasterizer::TileOrder order{};
		for (int v = 0; v < B; ++v)
			order.cache[v] = order.target[v] = reinterpret_cast<uint32_t*>(tile_orders.data_ptr<int>()) + v * tiles;
		pixels = at::empty({B, NUM_CHANNELS, pixel2Rows(h), w, 2}, background.options().dtype(at::kHalf));
		const Rasterizer::ImageSettings image{w, h, background.data_ptr<float>()};
		// A draw reserves room for the splat-tile pairs it expects. One that needs more is drawn again
		do
		{
			drawn = Rasterizer::forward(buffers, cameras(), gaussians(), image, reinterpret_cast<__half*>(pixels.data_ptr()),
				nullptr, order, -1, device, stream, list);
			requireCuda(graph.launch(list, stream), "forward graph launch");
		} while (drawn.pair_slot >= 0 && pair_capacity::pairTracker(B).consumeRender(drawn.pair_slot));
		return pixels;
	}

	// Which Gaussians each view of the last draw kept: [B, ceil(P / 32)] words, bit i % 32 of word i / 32
	at::Tensor visibility()
	{
		TORCH_CHECK(pixels.defined(), "nothing drawn yet");
		const c10::cuda::CUDAGuard guard(background.device());
		const int64_t B = (int64_t)tan_x.size(), P = parameters.xyz.size(0);
		const auto* const words = CudaRasterizer::geometryVisibilityWords(
			reinterpret_cast<char*>(scratch.geom.data_ptr()), (size_t)(B * P));
		return at::from_blob(const_cast<uint32_t*>(words), {B, visibilityWords(P)}, background.options().dtype(at::kInt)).clone();
	}

	// The loss's gradient of the last draw's pixels, in their layout and times pixelGradientScale(H * W). With
	// screen_space also two [B, P, 2]: the gradient of each view's projected means in [-1, 1] across the image, then the
	// sum over the pixels of its absolute value. Both are undefined where visibility() is false.
	std::vector<at::Tensor> backward(const at::Tensor& pixel_grads, bool screen_space)
	{
		const c10::cuda::CUDAGuard guard(background.device());
		const auto stream = c10::cuda::getCurrentCUDAStream().stream();
		const int device = background.get_device(), B = (int)tan_x.size(), P = (int)parameters.xyz.size(0);
		TORCH_CHECK(pixels.defined() && pixel_grads.sizes().equals(pixels.sizes()) && pixel_grads.is_contiguous()
			&& pixel_grads.scalar_type() == at::kHalf, "pixel gradients must have the last draw's layout");
		// InstantGS sums the opacities' gradients over the views. Here they are apart, [B, P]: each has its own compensation
		const auto opacity_offset = (int64_t)projected_grads::opacityOffset(B, P);
		ReserveStateBufferCUDA(projected_grads, opacity_offset + (int64_t)B * P, "projected gradients");
		float* const grads = projected_grads.data_ptr<float>();
		float* const abs_grads = screen_space ? grads + projected_grads::absOffset(B, P) : nullptr;

		auto geometry_cursor = reinterpret_cast<std::uintptr_t>(scratch.geom.data_ptr());
		auto binning_cursor = reinterpret_cast<std::uintptr_t>(scratch.binning.data_ptr());
		auto image_cursor = reinterpret_cast<std::uintptr_t>(scratch.img.data_ptr());
		auto sample_cursor = reinterpret_cast<std::uintptr_t>(scratch.sample.data_ptr());
		const int tiles = B * horizontalTiles(width) * verticalTiles(height);
		const unsigned int bucket_cap = (unsigned int)drawn.bucket_word >> FORWARD::kBucketShiftBits;
		const int max_shift = FORWARD::bucketWordShift(drawn.bucket_word);
		const auto geometry = CudaRasterizer::GeometryState::fromChunk(geometry_cursor, (size_t)B * P);
		const auto binning = CudaRasterizer::BinningState::fromChunk(binning_cursor, drawn.sort_capacity);
		const auto image = CudaRasterizer::ImageState::fromChunk(
			image_cursor, CudaRasterizer::contributorWords(B, width, height), tiles, B == 1);
		const auto sample = CudaRasterizer::SampleState::fromChunk(sample_cursor, bucket_cap);

		CudaRasterizer::clearProjectedGrads(B, P, geometry.visibility_filter_bits, grads, reinterpret_cast<float2*>(abs_grads),
			nullptr, nullptr, nullptr, stream, nullptr);
		projected_grads.narrow(0, opacity_offset, (int64_t)B * P).zero_();
		if (bucket_cap != 0)
		{
			CudaRasterizer::setRenderBackground(device, color[0], color[1], color[2]);
			const auto variant = BACKWARD::launchedRenderVariant(device, renderVariant(screen_space, false));
			int per_sm = 0;
			requireCuda(BACKWARD::queryBucketOccupancy(B, variant, max_shift, per_sm), "render backward occupancy query");
			auto* const status = bucketStatusTail(image.bucket_scan_status, tiles);
			BACKWARD::render(B, image.ranges, binning.point_list, width, height,
				{image.bucket_offsets + tiles - 1, sample.work_order, &status->order_base, &status->image_plan,
					&status->backward_work_counter, bucket_cap},
				max_shift, 0, image.bucket_offsets, sample.bucket_to_tile, sample.sampled_T_ar,
				geometry.means2D_conic_opacity, geometry.rgb_opacity, image.n_contrib, image.max_contrib,
				reinterpret_cast<const __half2*>(pixels.data_ptr()), reinterpret_cast<const uint32_t*>(pixel_grads.data_ptr()),
				reinterpret_cast<Mean2DConicColorGrad*>(grads), reinterpret_cast<float2*>(abs_grads),
				grads + opacity_offset, nullptr,
				variant, multiprocessorCount(device) * requireResidentBlocks(per_sm, "render backward"), 0u, stream, nullptr);
		}
		const auto empty = [&](at::IntArrayRef shape) { return at::empty(shape, background.options()); };
		std::vector<at::Tensor> out{empty({P, 3}), empty({P, 4}), empty({P, 3}), empty({P}), empty({P, 16, 3})};
		parameterGradients(cameras(), gaussians(), width, height, reinterpret_cast<char*>(scratch.geom.data_ptr()), grads,
			{(float3*)out[0].data_ptr(), (float3*)out[2].data_ptr(), (float4*)out[1].data_ptr(), out[3].data_ptr<float>(),
				(float4*)out[4].data_ptr()}, stream);
		if (screen_space)
		{
			constexpr int kMeanOffset = offsetof(Mean2DConicColorGrad, dL_dmean2D) / sizeof(float);
			out.push_back(projected_grads.narrow(0, 0, (int64_t)B * P * projected_grads::kRecordFloats).view({B, P, -1})
				.narrow(2, kMeanOffset, 2).clone());
			out.push_back(projected_grads.narrow(0, (int64_t)projected_grads::absOffset(B, P), (int64_t)B * P * 2)
				.view({B, P, 2}).clone());
		}
		return out;
	}
};

void bindL1Ssim(py::module_& m);  // l1_ssim.cu

void bindRenderer(py::module_& m)
{
	bindL1Ssim(m);
	// Finishes the steps launched so far, repeating those that ran out of room, so that the parameters can be read
	m.def("settle", [](TrainingState& state) {
		const c10::cuda::CUDAGuard guard(state.scene_args.background.device());
		CheckPairOverflowCUDA(state.execution, state.optimizer, PairCountMode::Consume);
	});
	m.def("pixel_gradient_scale", &pixelGradientScale);
	py::class_<Renderer>(m, "Renderer")
		.def(py::init<const at::Tensor&, float, float>(), py::arg("background"), py::arg("compact_box_mult"),
			py::arg("depth_scale"))
		.def("forward", &Renderer::forward)
		.def("visibility", &Renderer::visibility)
		.def("backward", &Renderer::backward);
}
}
