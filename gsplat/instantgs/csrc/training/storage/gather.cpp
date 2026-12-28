#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>
#include "training/adam.h"
#include "training/storage/storage.h"
#include "common/cuda.h"

namespace STORAGE
{
namespace
{
unsigned int commonChunkBytes(const unsigned long long* values, const int count)
{
	for (unsigned int c = 16; c > 1; c >>= 1)
		if (std::all_of(values, values + count, [c](unsigned long long v) { return v % c == 0; })) return c;
	return 1;
}

unsigned int elementChunkBytes(const void* a, const void* b, const unsigned int element_bytes)
{
	const unsigned long long values[] = {reinterpret_cast<uintptr_t>(a), reinterpret_cast<uintptr_t>(b), element_bytes};
	return commonChunkBytes(values, 3);
}

long long zeroWindowsFor(const long long bytes, const unsigned int align)
{
	return bytes > 0 ? zeroWindowCount(bytes, 16ll - align) : 0;
}

void checkFieldElements(const long long elements, const char* what)
{
	TORCH_CHECK(elements <= std::numeric_limits<int>::max(), what, ": field elements must be at most ",
		std::numeric_limits<int>::max(), ", got ", elements);
}

long long planZero(ZeroPlan& plan, const std::vector<at::Tensor>& tensors, const int threads)
{
	plan.count = static_cast<int>(tensors.size());
	long long blocks = 0;
	for (size_t i = 0; i < tensors.size(); ++i)
	{
		const auto& tensor = tensors[i];
		const auto words = static_cast<long long>(tensor.nbytes() / sizeof(unsigned int));
		plan.fields[i] = {static_cast<unsigned int*>(tensor.data_ptr()), words, blocks};
		blocks += blocksFor(zeroWindows16(reinterpret_cast<uintptr_t>(tensor.data_ptr()), words), threads);
	}
	return blocks;
}

void describeIndexedGaussianField(IndexedGaussianField& f, const at::Tensor& src, const at::Tensor& dst,
	const unsigned int targets)
{
	f.src = static_cast<const unsigned char*>(src.data_ptr());
	f.dst = static_cast<unsigned char*>(dst.data_ptr());
	f.element_bytes = static_cast<unsigned int>(src.nbytes() / src.size(0));
	f.chunk = elementChunkBytes(f.src, f.dst, f.element_bytes);
	f.chunks_per_gaussian = divisor(f.element_bytes / f.chunk);
	const long long total = static_cast<long long>(targets) * f.chunks_per_gaussian.d;
	checkFieldElements(total, "gather_gaussians");
	f.total = static_cast<unsigned int>(total);
}

struct ShAdamGatherPair
{
	const at::Tensor *src_state, *dst_state, *src_exponents, *dst_exponents;
	unsigned int coefficients;
	bool moment_reset;
};

unsigned int describeShAdamField(MomentResetField &f, const ShAdamGatherPair &p, const unsigned int m)
{
	const at::Tensor &src_state = *p.src_state, &dst_state = *p.dst_state;
	f.src = static_cast<const unsigned char*>(src_state.data_ptr());
	f.dst = static_cast<unsigned char*>(dst_state.data_ptr());
	f.coefficients = p.coefficients;
	f.mode = p.moment_reset ? GatherMode::ZeroResetGaussians : GatherMode::Copy;
	f.total = wholeExponentBlocks(m);
	return f.total;
}

template <bool SH_ADAM>
void gatherGaussiansWave(const std::vector<GatherCopy>& copies, size_t begin, size_t end,
	const at::Tensor& indices, const ShRestSourceMap& sh_rest_sources,
	const ShAdamGatherPair* sh_adam, unsigned int sh_rest_coefficients, unsigned int rounding_step)
{
	const long long m64 = indices.numel();
	const unsigned int m = static_cast<unsigned int>(m64);
	do
	{
		typename GatherPlanOf<SH_ADAM>::type plan{};
		long long blocks = 0;
		const size_t stop = std::min(end, begin + kMaxFields - SH_ADAM);
		for (size_t i = begin; i < stop; ++i)
		{
			auto& field = plan.fields[plan.count++];
			const auto& [tensors, mode] = copies[i];
			describeIndexedGaussianField(field, tensors.first, tensors.second, m);
			field.mode = mode;
			if (mode == GatherMode::ShRest)
			{
				field.total = wholeExponentBlocks(m);
				field.coefficients = sh_rest_coefficients;
			}
			field.block_begin = static_cast<unsigned int>(blocks);
			blocks += blocksFor(static_cast<long long>(field.total), kGatherGaussiansThreads);
		}
		if constexpr (SH_ADAM)
		{
			plan.sh_adam_field = plan.count;
			auto& field = plan.fields[plan.count++];
			const unsigned int total = describeShAdamField(field, *sh_adam, m);
			field.block_begin = static_cast<unsigned int>(blocks);
			blocks += blocksFor(static_cast<long long>(total), kGatherGaussiansThreads);
			plan.sh_adam_src_exponents = sh_adam->src_exponents->data_ptr<STORAGE::AdamExponent>();
			plan.sh_adam_dst_exponents = sh_adam->dst_exponents->data_ptr<STORAGE::AdamExponent>();
		}
		if (blocks > 0)
			gatherGaussians(plan, int64Data(indices), m, sh_rest_sources, rounding_step,
				static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
		begin = stop;
		if constexpr (SH_ADAM)
			break;
	} while (begin < end);
	if constexpr (SH_ADAM)
		if (begin < end)
			gatherGaussiansWave<false>(copies, begin, end, indices, sh_rest_sources, nullptr, sh_rest_coefficients,
				rounding_step);
}

void gatherGaussianAdamStatesWave(const std::vector<const GatherState*> &pairs, const bool moment_reset,
	const at::Tensor &gaussians, unsigned int rounding_step)
{
	if (pairs.empty())
		return;
	const long long m = gaussians.numel();
	AdamGatherPlan plan{};
	const long long warps = wholeExponentBlocks(m) / kExponentBlockGaussians;
	const long long blocks_per_pair = blocksFor(warps, kGatherAdamWarps);
	for (size_t i = 0; i < pairs.size(); ++i)
	{
		const auto& [src, dst] = pairs[i]->moments;
		const auto& [src_e, dst_e] = pairs[i]->exponents;
		const int64_t c = src.numel() / src.size(0);
		AdamGatherPair &pair = plan.fields[i];
		pair.src_words = reinterpret_cast<const std::make_unsigned_t<STORAGE::AdamElementWord>*>(src.data_ptr());
		pair.src_exponents = static_cast<const STORAGE::AdamExponent*>(src_e.data_ptr());
		pair.dst_words = reinterpret_cast<std::make_unsigned_t<STORAGE::AdamElementWord>*>(dst.data_ptr());
		pair.dst_exponents = static_cast<STORAGE::AdamExponent*>(dst_e.data_ptr());
		pair.components = static_cast<int>(c);
		pair.moment_reset = moment_reset ? 1 : 0;
		pair.block_begin = static_cast<unsigned int>(i * blocks_per_pair);
	}
	plan.count = static_cast<int>(pairs.size());
	const long long blocks = blocks_per_pair * (long long)pairs.size();
	gatherGaussianAdamStates(plan, int64Data(gaussians), static_cast<unsigned int>(m),
		rounding_step, static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

template <bool CEILING>
void launchOpacityUpdateAndZeroMoments(at::Tensor &opacity, const double value,
	const std::vector<at::Tensor> &moment_tensors, at::Tensor *slot)
{
	const long long n = opacity.numel();
	const bool has_slot = slot != nullptr && slot->numel() > 0;
	const unsigned int value_blocks = CEILING || value != 1.0
		? static_cast<unsigned int>(blocksFor(n, kOpacityUpdateThreads)) : 0u;
	ZeroPlan plan{};
	const long long blocks = value_blocks + planZero(plan, moment_tensors, kOpacityUpdateThreads);
	if (blocks > 0)
		updateOpacityAndZeroMoments(CEILING, plan, value_blocks, opacity.data_ptr<STORAGE::Parameter>(),
			static_cast<float>(value), static_cast<unsigned int>(n), has_slot ? slot->data_ptr<int>() : nullptr,
			static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}
}

void ZeroTensorsCUDA(const std::vector<at::Tensor> &tensors)
{
	ZeroPlan plan{};
	const long long blocks = planZero(plan, tensors, kZeroTensorThreads);
	if (blocks > 0)
		zeroTensors(plan, static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

void GatherGaussiansMappedCUDA(const GatherArgs& gather, const at::Tensor &indices,
	const ShRestSourceMap &sh_rest_sources)
{
	at::Tensor gaussians = indices;
	if (gather.moment_reset)
	{
		gaussians = at::empty_like(indices);
		const unsigned int m = static_cast<unsigned int>(indices.numel());
		encodeMomentResetIndices(int64Data(indices), gather.moment_reset_mask.data_ptr<bool>(),
			static_cast<unsigned int>(gather.moment_reset_from), m,
			reinterpret_cast<long long*>(gaussians.data_ptr<int64_t>()),
			c10::cuda::getCurrentCUDAStream());
	}
	for (const auto& [copies, states] : gather.waves)
	{
		ShAdamGatherPair sh_adam{};
		std::vector<const GatherState*> adam_pairs;
		for (const auto& state : states)
		{
			const auto& [group, moments, exponents] = state;
			if (group == MomentGroup::Sh)
				sh_adam = {&moments.first, &moments.second, &exponents.first, &exponents.second,
					static_cast<unsigned int>(gather.adam_coefficients), gather.moment_reset};
			else
				adam_pairs.push_back(&state);
		}
		if (sh_adam.src_state)
			gatherGaussiansWave<true>(copies, 0, copies.size(), gaussians, sh_rest_sources,
				&sh_adam, static_cast<unsigned int>(gather.sh_rest_coefficients), gather.rounding_step);
		else
			gatherGaussiansWave<false>(copies, 0, copies.size(), gaussians, sh_rest_sources,
				nullptr, static_cast<unsigned int>(gather.sh_rest_coefficients), gather.rounding_step);
		gatherGaussianAdamStatesWave(adam_pairs, gather.moment_reset, gaussians, gather.rounding_step);
	}
}

void CopyStorageRangeCUDA(const at::Tensor &source, const at::Tensor &destination, const int64_t elements,
	const bool zero_tail)
{
	CopyStorageRangeField f{};
	f.src = static_cast<const unsigned char*>(source.data_ptr());
	f.dst = static_cast<unsigned char*>(destination.data_ptr());
	const auto element_bytes = static_cast<unsigned int>(destination.nbytes() / destination.size(0));
	f.copy_bytes = static_cast<unsigned long long>(elements) * element_bytes;
	f.chunk = elementChunkBytes(f.src, f.dst, 16u);
	const unsigned long long bytes = zero_tail ? destination.nbytes() : f.copy_bytes;
	const long long total = static_cast<long long>((bytes + f.chunk - 1) / f.chunk);
	checkFieldElements(total, "copy_storage_range");
	f.total = static_cast<unsigned int>(total);
	const long long blocks = blocksFor(total, kCopyStorageThreads);
	if (blocks > 0)
		copyStorageRange(f, static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

void CompactProbeTensorsCUDA(const std::vector<at::Tensor> &sources, const std::vector<at::Tensor> &destinations,
	at::Tensor &slot, const int64_t n)
{
	const unsigned int gather_blocks = static_cast<unsigned int>(blocksFor(n, kCompactProbeThreads));
	CompactProbeTensorsPlan plan{};
	long long tail_blocks = 0;
	const long long tail_slots = destinations.front().size(0) - n;
	for (size_t i = 0; i < sources.size(); ++i)
	{
		const at::Tensor& src = sources[i];
		const at::Tensor& dst = destinations[i];
		auto& field = plan.fields[i];
		const long long element_bytes = dst.numel() / dst.size(0) * dst.element_size();
		field.src = static_cast<const unsigned char*>(src.data_ptr());
		field.dst = static_cast<unsigned char*>(dst.data_ptr());
		field.element_bytes = static_cast<unsigned int>(element_bytes);
		field.chunk = elementChunkBytes(field.src, field.dst, field.element_bytes);
		const auto tail = reinterpret_cast<uintptr_t>(field.dst) + static_cast<uintptr_t>(n * element_bytes);
		const unsigned long long tail_align[] = {static_cast<unsigned long long>(tail)};
		const auto windows = zeroWindowsFor(tail_slots * element_bytes, commonChunkBytes(tail_align, 1));
		checkFieldElements(windows, "compact_probe_tensors");
		field.total = static_cast<unsigned int>(windows);
		field.block_begin = static_cast<unsigned int>(tail_blocks);
		tail_blocks += blocksFor(windows, kCompactProbeThreads);
	}
	plan.count = sources.size();
	const long long blocks = gather_blocks + tail_blocks;
	compactProbeTensors(plan, slot.data_ptr<int>(), static_cast<unsigned int>(n),
		static_cast<unsigned int>(tail_slots), gather_blocks,
		static_cast<unsigned int>(blocks), c10::cuda::getCurrentCUDAStream());
}

void DecayOpacityCUDA(at::Tensor &opacity, const double decay, const std::vector<at::Tensor> &moment_tensors)
{
	launchOpacityUpdateAndZeroMoments<false>(opacity, decay, moment_tensors, nullptr);
}

void ResetOpacityCUDA(at::Tensor &opacity, const double ceiling,
	const std::vector<at::Tensor> &moment_tensors, at::Tensor &slot)
{
	launchOpacityUpdateAndZeroMoments<true>(opacity, ceiling, moment_tensors, &slot);
}

void AssignProbeSlotsCUDA(at::Tensor &slots, const int64_t first)
{
	const int64_t count = slots.numel();
	assignProbeSlots(slots.data_ptr<int>(), static_cast<int>(first), static_cast<unsigned int>(count),
		c10::cuda::getCurrentCUDAStream());
}

InitialAttributes CreateFromPcdCUDA(
	const at::Tensor &colors, const at::Tensor &dist2, const double min_dist2, const double opacity,
	const double sh_c0)
{
	const int64_t n = dist2.numel();
	const int64_t gaussian_count = wholeExponentBlocks(n);
	const auto options = colors.options().dtype(kParamDtype);
	at::Tensor features_dc = at::empty({n, 1, 3}, options);
	at::Tensor sh_rest = at::empty({gaussian_count, kShRestRows}, options.dtype(at::kChar));
	at::Tensor scales = at::empty({n, 3}, options);
	at::Tensor rots = at::empty({n, 4}, options);
	at::Tensor opacity_logits = at::empty({n, 1}, options);
	createFromPcd(colors.data_ptr<float>(), dist2.data_ptr<float>(), static_cast<unsigned int>(n),
		static_cast<unsigned int>(gaussian_count), static_cast<float>(min_dist2), static_cast<float>(opacity),
		1.0f / static_cast<float>(sh_c0), features_dc.data_ptr<float>(), sh_rest.data_ptr<int8_t>(),
		scales.data_ptr<float>(), rots.data_ptr<float>(), opacity_logits.data_ptr<float>(),
		c10::cuda::getCurrentCUDAStream());
	return {features_dc, sh_rest, scales, rots, opacity_logits};
}

void AppendBboxFacesCUDA(at::Tensor &xyz, at::Tensor &features_dc, at::Tensor &sh_rest,
	at::Tensor &scaling, at::Tensor &rotation, at::Tensor &opacity, const int64_t start,
	const std::vector<double> &low, const std::vector<double> &high, const int64_t grid, const double opacity_value)
{
	const int64_t end = wholeExponentBlocks(start + bboxFaceCells(grid));
	BboxFaceGaussians gaussians{xyz.data_ptr<float>(), features_dc.data_ptr<float>(), sh_rest.data_ptr<int8_t>(),
		scaling.data_ptr<float>(), rotation.data_ptr<float>(), opacity.data_ptr<float>(), start, end,
		wholeExponentBlocks(start)};
	const auto bound = [](const std::vector<double> &v) {
		return make_float3(static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])); };
	appendBboxFaces(gaussians, bound(low), bound(high), static_cast<int>(grid), static_cast<float>(opacity_value),
		c10::cuda::getCurrentCUDAStream());
}

ScratchKey scratchKey(std::vector<int64_t> shape, at::ScalarType dtype, StorageTensor state_tensor)
{
	shape.erase(shape.begin());
	return {std::move(shape), dtype, state_tensor};
}

ScratchKey scratchKey(const at::Tensor& tensor, StorageTensor state_tensor)
{
	return scratchKey(tensor.sizes().vec(), tensor.scalar_type(), state_tensor);
}

namespace
{
at::Tensor zerosLike(const at::Tensor& source)
{
	const auto zeros = at::empty(source.sizes(), source.options());
	ZeroTensorsCUDA({zeros});
	return zeros;
}

at::Tensor storageScratch(const ScratchTensors& scratch, const ScratchKey& key, const at::Tensor& source, bool zero)
{
	const auto buffer = scratch.find(key);
	if (buffer != scratch.end() && buffer->second.size(0) >= source.size(0))
		return buffer->second;
	return zero ? zerosLike(source) : at::empty(source.sizes(), source.options());
}
}

PreparedGather prepareGather(const instantgs::TrainingStorage& storage, const GatherRequest& request,
	const bool reblock_only)
{
	std::vector<GatherWave> waves(request.waves);
	PreparedGather plan;
	plan.rotation.reserve(request.groups->size());
	for (const auto& [scratch_key, tensors] : *request.groups)
	{
		GatherRotation rotation{scratch_key, {}, {}};
		size_t wave_index = 0;
		at::Tensor previous;
		for (const auto& slot : tensors)
		{
			auto& wave = waves[wave_index++];
			const auto* mode = std::get_if<GatherMode>(&slot.field);
			if (reblock_only && mode && (*mode == GatherMode::Copy || *mode == GatherMode::ZeroResetGaussians))
				continue;
			const auto& tensor = storage.tensors[slot.tensor];
			auto source = tensor;
			if (!previous.defined())
			{
				rotation.first = storageScratch(storage.scratch, scratch_key, source, shRecords(slot.tensor));
				previous = rotation.first;
				rotation.tensors.reserve(tensors.size());
			}
			auto destination = previous;
			if (mode)
			{
				const auto copy_mode = request.moment_reset || *mode == GatherMode::ShRest ? *mode : GatherMode::Copy;
				wave.copies.push_back({{std::move(source), std::move(destination)}, copy_mode});
			}
			else if (!request.skip_moments)
			{
				const auto& [group, moments] = std::get<GatherAdamField>(slot.field);
				auto state = std::find_if(wave.states.begin(), wave.states.end(),
					[&](const GatherState& entry) { return entry.group == group; });
				auto& pair = state == wave.states.end() ? wave.states.emplace_back(GatherState{group, {}, {}}) : *state;
				auto& pair_tensors = moments ? pair.moments : pair.exponents;
				pair_tensors = {std::move(source), std::move(destination)};
			}
			rotation.tensors.push_back({slot.tensor, tensor});
			previous = tensor;
		}
		if (!rotation.tensors.empty())
			plan.rotation.push_back(std::move(rotation));
	}
	plan.args = {.waves = std::move(waves), .sh_rest_coefficients = request.parameter_coefficients,
		.adam_coefficients = request.adam_coefficients,
		.rounding_step = request.rounding_step, .moment_reset = request.moment_reset,
		.moment_reset_mask = request.moment_reset_mask,
		.moment_reset_from = request.moment_reset_from};
	return plan;
}

void gatherGaussians(instantgs::TrainingStorage& storage, PreparedGather gather, const at::Tensor& indices,
	const ShRestSourceMap& sh_rest_sources)
{
	GatherGaussiansMappedCUDA(gather.args, indices, sh_rest_sources);
	for (const auto& [key, first, tensors] : gather.rotation)
	{
		auto previous = first;
		for (const auto& [slot, source] : tensors)
		{
			storage.tensors[slot] = std::move(previous);
			previous = source;
		}
		storage.scratch[key] = std::move(previous);
	}
}

void compactProbeTensors(instantgs::TrainingStorage& storage, int64_t gaussian_count)
{
	std::vector<const StorageView*> compacted;
	std::vector<at::Tensor> sources, destinations;
	for (const auto& binding : storage.bindings)
	{
		if (!probeSlotIndexed(binding.tensor))
			continue;
		const auto& tensor = storage.tensors[binding.tensor];
		compacted.push_back(&binding);
		sources.push_back(tensor);
		destinations.push_back(at::empty_like(tensor));
	}
	CompactProbeTensorsCUDA(sources, destinations, storage.tensors[kProbeSlot], gaussian_count);
	for (size_t i = 0; i < compacted.size(); ++i)
	{
		const auto& binding = *compacted[i];
		storage.tensors[binding.tensor] = destinations[i];
		binding.view.set_(destinations[i].slice(0, 0, gaussian_count));
	}
}

}
