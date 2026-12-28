#include "training/densification/densification.h"
#include "common/cuda.h"
#include "common/formats.h"
#include "common/radix_sort.h"
#include "training/densification/statistics_kernels.h"
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/ops/arange.h>
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <utility>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <mutex>
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

struct StructureParents {
	at::Tensor clone, split_candidates, prune;
};

struct SplitParameters {
	at::Tensor xyz, scaling, rotation, dc, opacity;
};

struct StructureDensifyAndPruneResult {
	int64_t live;
	int64_t clones, children;
	bool retry;
};
enum class LongAxisSplitOutcome { GrowStorage, Gathered };

struct LongAxisSplitAndPruneResult {
	int64_t live, children, probe_slots_used;
	LongAxisSplitOutcome outcome;
};

namespace
{
constexpr const char* kStructureEventOperation = "structure_densify_and_prune";
constexpr double kProbeLossEpsilon = 1.0e-12;

at::Tensor cubScratch(const at::Tensor& like, const std::initializer_list<size_t> bytes)
{
	return at::empty({(int64_t)std::max<size_t>(std::max(bytes), 1)}, like.options().dtype(at::kByte));
}

size_t flaggedGaussiansBytes(bool* flags, int64_t* gaussians, int64_t* count, const int n, const cudaStream_t stream)
{
	size_t bytes = 0;
	C10_CUDA_CHECK(flaggedGaussians(nullptr, bytes, flags, gaussians, count, n, stream));
	return bytes;
}

void selectFlaggedGaussians(const at::Tensor& scratch, bool* flags, int64_t* gaussians, int64_t* count, const int n,
	const cudaStream_t stream)
{
	size_t bytes = (size_t)scratch.numel();
	C10_CUDA_CHECK(flaggedGaussians(scratch.data_ptr(), bytes, flags, gaussians, count, n, stream));
}
}

namespace
{

struct SplitParameterArgs
{
	float* xyz;
	float* scaling;
	float* rotation;
	float* opacity;
	float* dc;
};

SplitParameterArgs splitParameterArgs(const SplitParameters& parameters)
{
	return {parameters.xyz.data_ptr<STORAGE::Parameter>(), parameters.scaling.data_ptr<STORAGE::Parameter>(),
		parameters.rotation.data_ptr<STORAGE::Parameter>(), parameters.opacity.data_ptr<STORAGE::Parameter>(),
		parameters.dc.data_ptr<STORAGE::Parameter>()};
}

DensifyProbeArgs densifyProbeArgs(const std::vector<at::Tensor> &probe_tensors)
{
	DensifyProbeArgs probes{};
	for (const auto &t : probe_tensors)
	{
		probes.tensors[probes.count] = static_cast<unsigned int*>(t.data_ptr());
		probes.probe_words[probes.count] = (int)(t.numel() / t.size(0));
		++probes.count;
	}
	return probes;
}
}

static std::unique_ptr<void, decltype(&cudaFreeHost)> g_readback_host{nullptr, cudaFreeHost};
static int64_t* g_readback_dev = nullptr;
static unsigned int g_readback_seq = 0u;

void allocateEventReadback()
{
	static std::once_flag initialized;
	std::call_once(initialized, [] {
		loadEventReadbackKernel();
		void* host = nullptr;
		C10_CUDA_CHECK(cudaHostAlloc(&host, (kReadbackWords + 1) * sizeof(int64_t), cudaHostAllocMapped));
		std::unique_ptr<void, decltype(&cudaFreeHost)> allocation(host, cudaFreeHost);
		void* device = nullptr;
		C10_CUDA_CHECK(cudaHostGetDevicePointer(&device, host, 0));
		auto* words = static_cast<int64_t*>(host);
		reinterpret_cast<volatile unsigned int*>(words + kReadbackWords)[0] = 0u;
		g_readback_dev = static_cast<int64_t*>(device);
		g_readback_host = std::move(allocation);
	});
}

void loadDensityEventKernels(const DensityEventKinds& events, const LoadScratch& scratch)
{
	DENSIFICATION::loadEventKernels(events);
	STORAGE::loadEventKernels(events);
	loadEventSelectionKernels(events, scratch);
	if (events.movesGaussians())
		allocateEventReadback();
}

namespace
{
struct EventReadback
{
	const int64_t* counts;
	unsigned int sequence;
	cudaStream_t stream;
};

EventReadback beginEventReadback(const int64_t* dev, const int words, cudaStream_t stream)
{
	allocateEventReadback();
	++g_readback_seq;
	launchEventReadback(dev, words, g_readback_dev, g_readback_seq, stream);
	return {static_cast<const int64_t*>(g_readback_host.get()), g_readback_seq, stream};
}

void waitEventReadback(const EventReadback& readback)
{
	const volatile unsigned int* const ready =
		reinterpret_cast<const volatile unsigned int*>(readback.counts + kReadbackWords);
	waitForMappedWord(readback.stream, [&] { return *ready == readback.sequence; }, "event count readback");
}

// The queued Morton order and the inputs and scratch its kernels read until finishMortonOrder.
struct PendingMortonOrder
{
	const char* entry;
	int64_t upper;
	at::Tensor kept, work, keys, high, count, ordered_gaussians, sort_temp;
	at::Tensor xyz, counts;
};
PendingMortonOrder enqueueMortonOrder(const char* entry, const at::Tensor& kept, const int64_t upper,
	const int64_t* count, const int64_t* gate, const int64_t gate_lo, const int64_t gate_hi,
	const at::Tensor& xyz_storage, const at::Tensor& counts)
{
	c10::cuda::CUDAGuard guard(xyz_storage.device());
	const auto stream = c10::cuda::getCurrentCUDAStream();
	const auto long_opts = xyz_storage.options().dtype(at::kLong);
	auto keys = at::empty({3 * upper}, long_opts);
	auto high = at::empty({upper}, xyz_storage.options().dtype(at::kInt));
	auto ordered = at::empty({1}, xyz_storage.options().dtype(at::kInt));
	auto ordered_gaussians = at::empty({upper}, long_opts);
	const unsigned int cap = static_cast<unsigned int>(upper);
	const size_t sort_bytes = radix_sort::tempBytes(cap, radix_sort::passes(32, 64));
	auto sort_temp = at::empty({(int64_t)sort_bytes}, xyz_storage.options().dtype(at::kByte));
	const MortonGaussianCount live{reinterpret_cast<const long long*>(count), reinterpret_cast<const long long*>(gate),
		(long long)gate_lo, (long long)gate_hi};
	const int blocks = DENSIFICATION::mortonBoundsBlocks(upper);
	auto work = at::empty({(int64_t)blocks * 6 + 6}, xyz_storage.options());
	DENSIFICATION::mortonOrder(xyz_storage.data_ptr<STORAGE::Parameter>(), kept.data_ptr<int64_t>(), live, cap, blocks,
		work.data_ptr<float>(), reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),
		reinterpret_cast<uint32_t*>(high.data_ptr<int>()), reinterpret_cast<unsigned int*>(ordered.data_ptr<int>()),
		ordered_gaussians.data_ptr<int64_t>(), sort_temp.data_ptr(), stream);
	return {entry, upper, kept, work, keys, high, ordered, ordered_gaussians, sort_temp, xyz_storage, counts};
}

STORAGE::PreparedGather prepareGatherAndWait(const instantgs::TrainingStorage& storage,
	const STORAGE::GatherRequest& request,
	const EventReadback& readback)
{
	auto gather = STORAGE::prepareGather(storage, request, false);
	waitEventReadback(readback);
	return gather;
}

STORAGE::ShRestSourceMap shRestSources(const int64_t n, const long long* clone_sources, const int64_t clone_count,
	const long long* split_parents = nullptr, const int64_t split_count = 0)
{
	if (clone_count + split_count == 0)
		return {nullptr, nullptr, std::numeric_limits<long long>::max(), 0};
	return {clone_sources, split_parents, n, clone_count};
}

at::Tensor finishMortonOrder(PendingMortonOrder p, const int64_t m)
{
	TORCH_CHECK(m > 0, p.entry, ": kept Gaussians must be at least 1, got ", m);
	return p.ordered_gaussians.narrow(0, 0, m);
}
}

StructureParents StructureDensifySelectCUDA(const at::Tensor &densification_stats,
	const at::Tensor &freq_stats, const at::Tensor &scaling_raw,
	const instantgs::StructureSelection& selection, at::Tensor* protected_parents)
{
	const int P = densification_stats.size(0);
	auto bool_opts = densification_stats.options().dtype(at::kBool);
	StructureParents parents{
		.clone = at::empty({P}, bool_opts), .split_candidates = at::empty({P}, bool_opts),
		.prune = at::empty({P}, bool_opts),};
	if (protected_parents)
		*protected_parents = at::empty({P}, bool_opts);
	DENSIFICATION::structureDensifySelect({
		P, reinterpret_cast<const DensificationStats*>(densification_stats.data_ptr<int>()),
		reinterpret_cast<const FreqStats*>(freq_stats.data_ptr<int>()),
		scaling_raw.data_ptr<STORAGE::Parameter>(), (float)selection.split_ratio_grad_threshold,
		(float)selection.split_ratio_threshold, (float)selection.prune_ratio_threshold,
		(float)selection.structure_grad_threshold, (float)selection.structure_grad_abs_threshold,
		(float)selection.dense_extent_threshold, (float)selection.importance_score_threshold,
		parents.clone.data_ptr<bool>(), parents.split_candidates.data_ptr<bool>(), parents.prune.data_ptr<bool>(),
		protected_parents ? protected_parents->data_ptr<bool>() : nullptr},
		c10::cuda::getCurrentCUDAStream());
	return parents;
}

void MarkOptimizerPruneCUDA(const at::Tensor &opacity_raw, const at::Tensor &opacity_moments,
	const at::Tensor &opacity_exponents, at::Tensor &prune_mask, const at::Tensor &protected_parent_mask,
	const at::Tensor &densification_stats, const int64_t moments_zeroed_step, const int64_t moment_step,
	const double beta2, const double prune_fraction, const double exclude_opacity_below, float denominator_floor,
	at::Tensor &workspace)
{
	const int P = static_cast<int>(opacity_raw.numel());
	const int max_remove = std::min(static_cast<int>(P * prune_fraction), P - 1);
	if (max_remove <= 0)
		return;
	DENSIFICATION::markOptimizerPrune(P, max_remove,
			opacity_raw.data_ptr<STORAGE::Parameter>(),
			reinterpret_cast<const std::make_unsigned_t<STORAGE::AdamElementWord>*>(opacity_moments.data_ptr()),
			static_cast<const STORAGE::AdamExponent*>(opacity_exponents.data_ptr()), prune_mask.data_ptr<bool>(),
			protected_parent_mask.data_ptr<bool>(),
			reinterpret_cast<const DensificationStats*>(densification_stats.data_ptr<int>()),
			static_cast<int>(moments_zeroed_step), static_cast<int>(moment_step), static_cast<float>(beta2),
			static_cast<float>(exclude_opacity_below), denominator_floor,
			reinterpret_cast<unsigned int*>(workspace.data_ptr<int>()),
			c10::cuda::getCurrentCUDAStream());
}

namespace
{
CloneAppendPlan cloneAppendPlanOf(const std::vector<at::Tensor> &tensors)
{
	CloneAppendPlan plan{};
	for (size_t i = 0; i < tensors.size(); ++i)
	{
		const auto &t = tensors[i];
		auto &fd = plan.fields[plan.count++];
		fd.base = static_cast<unsigned char*>(t.data_ptr());
		fd.element_bytes = (long long)(t.numel() / t.size(0)) * (long long)t.element_size();
	}
	return plan;
}

struct StructureEventPlan
{
	at::Tensor event_counts_and_flags, clone_gaussians, split_gaussians, split_k, full, repeats, starts, keep_bits;
	long long* counts() const { return (long long*)event_counts_and_flags.data_ptr<int64_t>(); }
};

StructureEventPlan enqueueStructureEventPlan(
	const at::Tensor &clone_mask, const at::Tensor &split_candidates, const at::Tensor &freq_stats,
	const at::Tensor &probe_slot, const at::Tensor &probe_count,
	const at::Tensor &probe_lossgrad, const double probe_split_ratio_threshold,
	const double probe_loss_ratio_threshold, const double loss_eps,
	const bool probes, const int64_t capacity, const int64_t probe_used, const cudaStream_t stream)
{
	const bool full_grid = !probes;
	const int64_t n64 = clone_mask.size(0);
	const int n = (int)n64;
	const auto long_opts = clone_mask.options().dtype(at::kLong);
	StructureEventPlan plan;
	plan.event_counts_and_flags = at::empty({kEvCount}, long_opts);
	C10_CUDA_CHECK(cudaMemsetAsync(plan.event_counts_and_flags.data_ptr<int64_t>(), 0, kEvCount * sizeof(int64_t),
		stream));
	long long* const counts = plan.counts();
	plan.clone_gaussians = at::empty({n64}, long_opts);
	const size_t select_bytes = flaggedGaussiansBytes(clone_mask.data_ptr<bool>(),
		plan.clone_gaussians.data_ptr<int64_t>(),
		plan.event_counts_and_flags.data_ptr<int64_t>(), n, stream);
	size_t scan_bytes = 0;
	const auto int_opts = clone_mask.options().dtype(at::kInt);
	plan.split_gaussians = at::empty({n64}, long_opts);
	plan.split_k = at::empty({n64, 3}, int_opts);
	plan.full = at::empty({n64}, long_opts);
	plan.repeats = at::empty({n64}, long_opts);
	plan.starts = at::empty({n64}, long_opts);
	if (!full_grid)
		plan.keep_bits = at::empty({n64}, int_opts);
	C10_CUDA_CHECK(exclusiveChildSum(nullptr, scan_bytes, plan.repeats.data_ptr<int64_t>(),
		plan.starts.data_ptr<int64_t>(), n, stream));
	auto temp = cubScratch(clone_mask, {select_bytes, scan_bytes});
	selectFlaggedGaussians(temp, clone_mask.data_ptr<bool>(), plan.clone_gaussians.data_ptr<int64_t>(),
		plan.event_counts_and_flags.data_ptr<int64_t>(), n, stream);
	selectFlaggedGaussians(temp, split_candidates.data_ptr<bool>(), plan.split_gaussians.data_ptr<int64_t>(),
		plan.event_counts_and_flags.data_ptr<int64_t>() + kEvSplit, n, stream);
	DENSIFICATION::planSplitGrid({
		n, int64Data(plan.split_gaussians), counts + kEvSplit,
		reinterpret_cast<const FreqStats*>(freq_stats.data_ptr<int>()),
		plan.split_k.data_ptr<int>(), (long long*)plan.full.data_ptr<int64_t>()}, stream);
	DENSIFICATION::splitParentKeepCount({
		n, counts + kEvSplit, int64Data(plan.split_gaussians), plan.split_k.data_ptr<int>(), int64Data(plan.full),
		full_grid ? nullptr : probe_slot.data_ptr<int>(),
		full_grid ? nullptr : reinterpret_cast<const ProbeCount*>(probe_count.data_ptr<int>()),
		full_grid ? nullptr : probe_lossgrad.data_ptr<float>(), (float)probe_split_ratio_threshold,
		(float)probe_loss_ratio_threshold, (float)loss_eps,
		full_grid ? nullptr : (unsigned int*)plan.keep_bits.data_ptr<int>(),
		(long long*)plan.repeats.data_ptr<int64_t>(), (unsigned long long*)(counts + kEvFlag)}, stream);
	C10_CUDA_CHECK(exclusiveChildSum(temp.data_ptr(), scan_bytes, plan.repeats.data_ptr<int64_t>(),
		plan.starts.data_ptr<int64_t>(), n, stream));
	DENSIFICATION::splitPlanTotals({
		int64Data(plan.starts), int64Data(plan.repeats), counts, n64, capacity, probes ? 1 : 0, probe_used}, stream);
	return plan;
}

struct StructureEventGather
{
	at::Tensor survivor_indices;
	at::Tensor child_parents;
};

StructureEventGather emitStructureChildrenAndSelectSurvivors(
	const StructureEventPlan &plan, const bool probes, const int64_t n64, const int64_t capacity, const int64_t probe_used,
	const std::vector<at::Tensor> &tensors, const SplitParameters &parameters,
	at::Tensor &probe_slot_tensor, const double structure_child_opacity_scale,
	const double structure_child_scale_power,
	const at::Tensor &prune_mask, const double prune_min_opacity, const double prune_max_scale,
	const cudaStream_t stream)
{
	const int n = (int)n64;
	const CloneAppendPlan append = cloneAppendPlanOf(tensors);
	const SplitParameterArgs parameter_args = splitParameterArgs(parameters);
	const bool full_grid = !probes;
	const bool has_prune_mask = prune_mask.numel() > 0;
	int* const slot = probes ? probe_slot_tensor.data_ptr<int>() : nullptr;
	const auto long_opts = plan.event_counts_and_flags.options();
	const auto bool_opts = plan.event_counts_and_flags.options().dtype(at::kBool);
	long long* const event_counts_and_flags = plan.counts();
	DENSIFICATION::densifyAndClone({
		append, event_counts_and_flags, int64Data(plan.clone_gaussians), n64, slot, probe_used}, stream);
	const int64_t room = std::max<int64_t>(capacity - n64, 1);
	auto child_parents = at::empty({room}, long_opts);
	auto parent_marks = at::empty({capacity}, bool_opts);
	bool* const parents_with_children = parent_marks.data_ptr<bool>();
	C10_CUDA_CHECK(cudaMemsetAsync(parents_with_children, 0, (size_t)capacity, stream));
	if (capacity > n64)
		DENSIFICATION::densifyAndSplit(capacity - n64, {
			event_counts_and_flags, n, probe_used, int64Data(plan.split_gaussians), plan.split_k.data_ptr<int>(),
			int64Data(plan.starts), full_grid ? nullptr : (const unsigned int*)plan.keep_bits.data_ptr<int>(),
			(long long*)child_parents.data_ptr<int64_t>(), parents_with_children, parameter_args.xyz,
			parameter_args.scaling,
			reinterpret_cast<vec4*>(parameter_args.rotation), reinterpret_cast<float3*>(parameter_args.dc),
			parameter_args.opacity, slot,
			(float)structure_child_scale_power, (float)structure_child_opacity_scale},
			stream);
	auto survivor_mask = at::empty({capacity}, bool_opts);
	DENSIFICATION::markSurvivors(PruneMaskArgs<StructureEventGaussians>{
		(int)capacity, StructureEventGaussians{n, event_counts_and_flags}, parameter_args.opacity,
			parameter_args.scaling,
		(float)prune_min_opacity, prune_max_scale > 0.0 ? 1 : 0, (float)prune_max_scale,
		has_prune_mask ? (int)prune_mask.numel() : 0,
		has_prune_mask ? prune_mask.data_ptr<bool>() : nullptr, parents_with_children,
		survivor_mask.data_ptr<bool>()}, stream);
	auto survivor_indices = at::empty({capacity}, long_opts);
	int64_t* const survivors = plan.event_counts_and_flags.data_ptr<int64_t>() + kEvSurvivors;
	auto keep_temp = cubScratch(plan.event_counts_and_flags,
		{flaggedGaussiansBytes(survivor_mask.data_ptr<bool>(), survivor_indices.data_ptr<int64_t>(), survivors,
			(int)capacity, stream)});
	selectFlaggedGaussians(keep_temp, survivor_mask.data_ptr<bool>(), survivor_indices.data_ptr<int64_t>(),
		survivors, (int)capacity, stream);
	return {std::move(survivor_indices), std::move(child_parents)};
}
}

StructureDensifyAndPruneResult StructureDensifyAndPruneCUDA(
	const StructureParents& parents, const at::Tensor& freq_stats,
	const at::Tensor& probe_count, const at::Tensor& probe_lossgrad, const bool probes,
	int64_t capacity, int64_t probe_used, const std::vector<at::Tensor>& tensors,
	const SplitParameters& parameters, at::Tensor& probe_slot_tensor,
	const instantgs::CompiledDensityEvent& event, const instantgs::DensitySettings& settings,
	instantgs::TrainingStorage& storage, const STORAGE::GatherRequest& request)
{
	const auto& density = settings.structure;
	const int64_t n64 = parents.clone.size(0);
	const auto stream = c10::cuda::getCurrentCUDAStream();
	const auto probe_slot = probes ? probe_slot_tensor.slice(0, 0, n64) : at::Tensor{};
	const StructureEventPlan plan = enqueueStructureEventPlan(parents.clone, parents.split_candidates, freq_stats,
		probe_slot, probe_count, probe_lossgrad, density.probe_split_ratio_threshold,
		density.probe_loss_ratio_threshold, kProbeLossEpsilon, probes, capacity, probe_used, stream);
	const auto [survivor_indices, child_parents] = emitStructureChildrenAndSelectSurvivors(plan, probes, n64,
		capacity, probe_used, tensors, parameters, probe_slot_tensor,
		density.structure_child_opacity_scale, density.structure_child_scale_power,
		parents.prune, settings.prune_min_opacity, settings.prune_max_scale, stream);
	const auto readback = beginEventReadback(plan.event_counts_and_flags.data_ptr<int64_t>(), kEvCount, stream);
	auto morton = enqueueMortonOrder(kStructureEventOperation, survivor_indices, capacity,
		plan.event_counts_and_flags.data_ptr<int64_t>() + kEvSurvivors,
		plan.event_counts_and_flags.data_ptr<int64_t>() + kEvFits, 1, std::numeric_limits<int64_t>::max(),
		parameters.xyz, plan.event_counts_and_flags);
	auto gather = prepareGatherAndWait(storage, request, readback);
	int64_t host[kEvCount];
	std::copy_n(readback.counts, kEvCount, host);
	TORCH_CHECK(host[kEvFlag] == 0, kStructureEventOperation,
		": split grid cells must be in the int32 range, got more");
	if (host[kEvFits] == 0)
	{
		morton = {};
		return {0, host[kEvClone], host[kEvTotal], true};
	}
	const auto survivors = finishMortonOrder(std::move(morton), host[kEvSurvivors]);
	STORAGE::gatherGaussians(storage, std::move(gather), survivors,
		shRestSources(n64, int64Data(plan.clone_gaussians), host[kEvClone],
		host[kEvTotal] > 0 ? int64Data(child_parents) : nullptr, host[kEvTotal]));
	return {host[kEvSurvivors], host[kEvClone], host[kEvTotal], false};
}

at::Tensor SelectLongAxisParentsCUDA(const at::Tensor &densification_stats, const double grad_threshold,
	const at::Tensor *opacity, const double densify_child_opacity_scale,
	const double prune_min_opacity, LongAxisScore score)
{
	const int P = densification_stats.size(0);
	auto split_mask = at::empty({P}, densification_stats.options().dtype(at::kBool));
	DENSIFICATION::selectLongAxisParents({
		P, reinterpret_cast<const DensificationStats*>(densification_stats.data_ptr<int>()),
		(float)grad_threshold, split_mask.data_ptr<bool>(),
		opacity != nullptr ? opacity->data_ptr<STORAGE::Parameter>() : nullptr,
		(float)densify_child_opacity_scale, (float)prune_min_opacity, score}, c10::cuda::getCurrentCUDAStream());
	return split_mask;
}

LongAxisSplitAndPruneResult LongAxisSplitAndPruneCUDA(const at::Tensor& densify_parent_mask, int64_t capacity,
	const SplitParameters& parameters, const std::vector<at::Tensor>& probe_tensors,
	at::Tensor& probe_slot, int64_t probe_used, const instantgs::CompiledDensityEvent& event,
	const instantgs::DensitySettings& settings, instantgs::TrainingStorage& storage,
	const STORAGE::GatherRequest& request)
{
	const auto& density = settings.long_axis;
	constexpr const char* kEntry = "long_axis_split_and_prune";
	const int64_t n64 = densify_parent_mask.size(0);
	const int n = (int)n64;
	const SplitParameterArgs parameter_args = splitParameterArgs(parameters);
	const bool has_probe = probe_slot.numel() > 0;
	const DensifyProbeArgs probes = has_probe ? densifyProbeArgs(probe_tensors) : DensifyProbeArgs{};
	int* const slot = has_probe ? probe_slot.data_ptr<int>() : nullptr;
	const auto stream = c10::cuda::getCurrentCUDAStream();
	const auto long_opts = densify_parent_mask.options().dtype(at::kLong);
	// Both CUB selections write their 64-bit counts before use, including empty selections.
	auto out = at::empty({2}, long_opts);
	const long long* const count = int64Data(out);
	const int64_t mask_gaussians = std::min<int64_t>(2 * n64, capacity);
	auto gaussians = at::empty({n64}, long_opts);
	auto survivor_mask = at::empty({mask_gaussians}, densify_parent_mask.options());
	auto kept = at::empty({mask_gaussians}, long_opts);
	auto temp = cubScratch(densify_parent_mask, {
		flaggedGaussiansBytes(densify_parent_mask.data_ptr<bool>(), gaussians.data_ptr<int64_t>(),
			out.data_ptr<int64_t>(),
			n,
			stream),
		flaggedGaussiansBytes(survivor_mask.data_ptr<bool>(), kept.data_ptr<int64_t>(), out.data_ptr<int64_t>() + 1,
			(int)mask_gaussians, stream)});
	selectFlaggedGaussians(temp, densify_parent_mask.data_ptr<bool>(), gaussians.data_ptr<int64_t>(),
		out.data_ptr<int64_t>(), n,
		stream);
	DENSIFICATION::longAxisSplit(count, (long long)capacity, int64Data(gaussians), n,
		(float)density.densify_child_shrink, (float)density.densify_child_opacity_scale,
		(float)density.densify_child_offset,
		parameter_args.xyz, parameter_args.scaling, parameter_args.rotation, parameter_args.dc, parameter_args.opacity,
		probes, slot, (long long)(has_probe ? probe_used : 0), stream);
	DENSIFICATION::markSurvivors(PruneMaskArgs<DensifyGaussians>{
		(int)mask_gaussians, DensifyGaussians{n, count, (long long)capacity}, parameter_args.opacity, parameter_args.scaling,
		(float)density.densify_prune_min_opacity, settings.prune_max_scale > 0.0 ? 1 : 0,
		(float)settings.prune_max_scale, 0, nullptr, nullptr, survivor_mask.data_ptr<bool>()}, stream);
	selectFlaggedGaussians(temp, survivor_mask.data_ptr<bool>(), kept.data_ptr<int64_t>(), out.data_ptr<int64_t>() + 1,
		(int)mask_gaussians, stream);
	const auto readback = beginEventReadback(out.data_ptr<int64_t>(), 2, stream);
	auto morton = enqueueMortonOrder(kEntry, kept, mask_gaussians, out.data_ptr<int64_t>() + 1, out.data_ptr<int64_t>(),
		std::numeric_limits<int64_t>::min(), capacity - n64, parameters.xyz, out);
	auto gather = prepareGatherAndWait(storage, request, readback);
	const int64_t K = readback.counts[0], survivors = readback.counts[1];
	if (n64 + K > capacity)
	{
		morton = {};
		return {0, K, probe_used, LongAxisSplitOutcome::GrowStorage};
	}
	const bool probe_full = has_probe && probe_used + K > capacity;
	const auto order = finishMortonOrder(std::move(morton), survivors);
	auto first_child_slot = probe_used;
	if (probe_full)
	{
		gather = {};
		STORAGE::compactProbeTensors(storage, n64);
		first_child_slot = n64;
		auto child_slots = storage.tensors[STORAGE::kProbeSlot].slice(0, n64, n64 + K);
		STORAGE::AssignProbeSlotsCUDA(child_slots, first_child_slot);
		auto all_coefficients = request;
		all_coefficients.parameter_coefficients = kShRestCoefficients;
		gather = STORAGE::prepareGather(storage, all_coefficients, false);
	}
	STORAGE::gatherGaussians(storage, std::move(gather), order, shRestSources(n64, int64Data(gaussians), K));
	return {survivors, K, has_probe ? first_child_slot + K : probe_used, LongAxisSplitOutcome::Gathered};
}

at::Tensor PruneMaskCUDA(const at::Tensor &opacity, const at::Tensor &scaling, const double min_opacity,
	const double max_scale)
{
	const int64_t n64 = opacity.size(0);
	const int n = (int)n64;
	auto out = at::empty({n64}, opacity.options().dtype(at::kBool));
	DENSIFICATION::pruneMask(PruneMaskArgs<AllGaussians>{
			n, AllGaussians{n}, opacity.data_ptr<STORAGE::Parameter>(), max_scale > 0.0 ? scaling.data_ptr<float>()
				: nullptr,
			(float)min_opacity, max_scale > 0.0 ? 1 : 0, (float)max_scale, 0, nullptr, nullptr, out.data_ptr<bool>()},
		c10::cuda::getCurrentCUDAStream());
	return out;
}

void GatherInitialGaussiansCUDA(int64_t live, instantgs::TrainingStorage& storage,
	const STORAGE::GatherRequest& request)
{
	const auto& xyz_storage = storage.tensors[STORAGE::kXyz];
	c10::cuda::CUDAGuard guard(xyz_storage.device());
	const auto long_opts = xyz_storage.options().dtype(at::kLong);
	const auto gaussians = at::arange(live, long_opts);
	const auto count = at::full({1}, live, long_opts);
	auto morton = enqueueMortonOrder("gather_initial_gaussians", gaussians, live, count.data_ptr<int64_t>(), nullptr,
		0, 0, xyz_storage, count);
	const auto order = finishMortonOrder(std::move(morton), live);
	STORAGE::gatherGaussians(storage, STORAGE::prepareGather(storage, request, false), order,
		shRestSources(0, nullptr, 0));
}

int64_t GatherSurvivorsCUDA(const at::Tensor& prune_mask, instantgs::TrainingStorage& storage,
	const STORAGE::GatherRequest& request, bool reuse_morton_order_if_unchanged)
{
	const auto xyz_storage = storage.tensors[STORAGE::kXyz];
	c10::cuda::CUDAGuard guard(xyz_storage.device());
	const auto stream = c10::cuda::getCurrentCUDAStream();
	const int64_t n64 = prune_mask.size(0);
	const int n = static_cast<int>(n64);
	auto long_opts = xyz_storage.options().dtype(at::kLong);
	auto byte_opts = xyz_storage.options().dtype(at::kByte);
	at::Tensor kept = at::empty({n64}, long_opts);
	at::Tensor count = at::empty({1}, long_opts);
	size_t select_bytes = 0;
	C10_CUDA_CHECK(unprunedGaussians(nullptr, select_bytes, prune_mask.data_ptr<bool>(), kept.data_ptr<int64_t>(),
		count.data_ptr<int64_t>(), n, stream));
	at::Tensor select_temp = at::empty({(int64_t)std::max<size_t>(select_bytes, 1)}, byte_opts);
	C10_CUDA_CHECK(unprunedGaussians(select_temp.data_ptr(), select_bytes, prune_mask.data_ptr<bool>(),
		kept.data_ptr<int64_t>(), count.data_ptr<int64_t>(), n, stream));
	const auto readback = beginEventReadback(count.data_ptr<int64_t>(), 1, stream);
	if (reuse_morton_order_if_unchanged)
	{
		waitEventReadback(readback);
		if (readback.counts[0] == n64)
		{
			STORAGE::gatherGaussians(storage, STORAGE::prepareGather(storage, request, true), kept,
				shRestSources(0, nullptr, 0));
			return n64;
		}
	}
	auto morton = enqueueMortonOrder("gather_survivors", kept, n64, count.data_ptr<int64_t>(), nullptr,
		0, 0, xyz_storage, count);
	auto gather = reuse_morton_order_if_unchanged ? STORAGE::prepareGather(storage, request, false)
		: prepareGatherAndWait(storage, request, readback);
	const auto order = finishMortonOrder(std::move(morton), readback.counts[0]);
	STORAGE::gatherGaussians(storage, std::move(gather), order, shRestSources(0, nullptr, 0));
	return order.size(0);
}

namespace instantgs {

using namespace STORAGE;

void TrainingStorage::markOptimizerPrune(at::Tensor prune, const at::Tensor& parents, int64_t iteration,
		double prune_fraction, double min_opacity, float denominator_floor, bool release)
{
	const auto& main = raster_bindings.adam;
	auto& workspace = optimizer_prune_workspace;
	const auto words = DENSIFICATION::optimizerPruneWorkspaceWords(static_cast<int>(capacity));
	if (!workspace.defined() || workspace.numel() < words)
		workspace = at::empty({words}, opacity.options().dtype(at::kInt));
	MarkOptimizerPruneCUDA(opacity.detach(), main.moments[ADAM::kOpacity].detach(),
			main.exponents[ADAM::kOpacity].detach(), prune, parents, raster_bindings.statistics.densification_statistics,
			moments_zeroed_step, iteration, adam.beta2, prune_fraction, min_opacity, denominator_floor, workspace);
	if (release)
		workspace.reset();
}

struct StructureGaussians {
	int64_t live;
	int64_t added;
};

enum class MomentState { AlreadyCleared, ClearNow };

void releaseStructureStatistics(TrainingStorage& storage)
{
	auto& tensors = storage.tensors;
	const auto density_key = scratchKey(tensors[kDensity]);
	for (const auto slot : {kProbeSlot, kFreqStats}) {
		if (!tensors[slot].defined())
			continue;
		const auto key = scratchKey(tensors[slot]);
		if (key != density_key)
			storage.scratch.erase(key);
	}
	auto& bindings = storage.bindings;
	bindings.erase(std::remove_if(bindings.begin(), bindings.end(), [&](const StorageView& binding) {
		const auto& [view, slot] = binding;
		if (slot < kFreqStats || slot > kProbeSlot)
			return false;
		tensors[slot].reset();
		auto shape = view.sizes().vec();
		shape[0] = 0;
		view.set_(view.new_empty(shape));
		return true;
	}), bindings.end());
}

SplitParameters splitParameters(const StorageTensors& tensors)
{
	return {tensors[kXyz], tensors[kScale], tensors[kRotation], tensors[kDc], tensors[kOpacity]};
}

void decayOpacity(TrainingStorage& storage, const CompiledDensityEvent& event, double decay, MomentState moment_state)
{
	std::vector<at::Tensor> moments;
	if (moment_state == MomentState::ClearNow) {
		moments = momentTensors(storage.tensors, storage.gaussian_count);
		storage.moments_zeroed_step = event.iteration;
	}
	DecayOpacityCUDA(storage.opacity, decay, moments);
}

StructureParents selectStructureParents(TrainingStorage& storage, const StructureDensity& density,
		double prune_min_opacity, const CompiledDensityEvent& event)
{
	constexpr float kOptimizerScoreDenominatorFloor = 1.0e-6f;
	const bool optimizer_prune = usesOptimizerPrune(event.plan.kind);
	const auto& selection = density.selection;
	const auto& model = storage.raster_bindings;
	const auto& frequency_stats = model.statistics.freq_stats;
	at::Tensor protected_parents;
	const auto parents = StructureDensifySelectCUDA(model.statistics.densification_statistics, frequency_stats,
			model.parameters.scaling, selection, optimizer_prune ? &protected_parents : nullptr);
	if (optimizer_prune)
		storage.markOptimizerPrune(parents.prune, protected_parents, event.iteration,
				event.plan.optimizer_prune_fraction, prune_min_opacity, kOptimizerScoreDenominatorFloor,
				event.release_optimizer_prune_workspace);
	return parents;
}

StructureGaussians structureDensifyWithCapacityRetry(TrainingStorage& storage, const StructureParents& parents,
		const CompiledDensityEvent& event, const DensitySettings& settings, bool probes)
{
	const auto& frequency_stats = storage.raster_bindings.statistics.freq_stats;
	const auto gaussian_count = storage.gaussian_count;
	auto& capacity = storage.capacity;
	auto& probe_slots_used = storage.probe_slots_used;
	const auto& [groups, waves] = storage.gather({.structure = false, .densification = false});
	const auto coefficients = event.sh_rest_coefficients;
	const GatherRequest request{.groups = &groups, .waves = waves, .skip_moments = true,
															.adam_coefficients = coefficients, .parameter_coefficients = coefficients,
															.moment_reset = false, .rounding_step = static_cast<unsigned int>(event.iteration)};
	while (true) {
		const auto parameters = splitParameters(storage.tensors);
		auto slot = probes ? storage.tensors[kProbeSlot] : storage.empty_indices;
		auto counts = probes ? storage.tensors[kProbeCount] : at::Tensor{};
		auto lossgrad = probes ? storage.tensors[kProbeLossgrad] : at::Tensor{};
		std::vector<at::Tensor> tensors;
		for (const auto slot : {kXyz, kDc, kOpacity, kScale, kRotation})
			tensors.push_back(storage.tensors[slot]);
		const auto result = StructureDensifyAndPruneCUDA(parents, frequency_stats, counts, lossgrad, probes, capacity,
				probes ? probe_slots_used : 0, tensors, parameters, slot, event, settings, storage, request);
		const auto added = result.clones + result.children;
		if (result.retry) {
			if (gaussian_count + added > capacity) {
				capacity = growStorage(storage, capacity, gaussian_count + added, gaussian_count, probe_slots_used);
			} else {
				compactProbeTensors(storage, gaussian_count);
				probe_slots_used = gaussian_count;
			}
			continue;
		}
		return {result.live, added};
	}
}

at::Tensor selectLongAxisParents(const TrainingStorage& storage, const LongAxisDensity& density,
																bool opacity_gate, double prune_min_opacity)
{
	constexpr float kScoreBase = 0.8f, kScoreWeight = 25.0f, kScoreRatioEpsilon = 1.0e-8f;
	const LongAxisScore score{kScoreBase, kScoreWeight, kScoreRatioEpsilon};
	return SelectLongAxisParentsCUDA(storage.raster_bindings.statistics.densification_statistics,
			density.densify_split_threshold,
			opacity_gate ? &storage.opacity : nullptr, opacity_gate ? density.densify_child_opacity_scale : 0.0,
			opacity_gate ? prune_min_opacity : 0.0, score);
}

int64_t longAxisSplitAndPrune(TrainingStorage& storage, const at::Tensor& parents,
		const CompiledDensityEvent& event, const DensitySettings& settings, bool resets_moments, bool probes_read)
{
	const auto gaussian_count = storage.gaussian_count;
	auto& capacity = storage.capacity;
	const auto probe_slots_used = storage.probe_slots_used;
	const auto& [groups, waves] = storage.gather(event.retained_statistics);
	const auto coefficients = event.sh_rest_coefficients;
	const GatherRequest request{.groups = &groups, .waves = waves, .skip_moments = resets_moments,
															.adam_coefficients = coefficients, .parameter_coefficients = coefficients,
															.moment_reset = true, .moment_reset_mask = parents, .moment_reset_from = gaussian_count,
															.rounding_step = static_cast<unsigned int>(event.iteration)};
	while (true) {
		const auto parameters = splitParameters(storage.tensors);
		std::vector<at::Tensor> probes;
		auto slot = storage.empty_indices;
		if (probes_read) {
			probes = {storage.tensors[kProbeCount], storage.tensors[kProbeLossgrad]};
			slot = storage.tensors[kProbeSlot];
		}
		const auto result = LongAxisSplitAndPruneCUDA(parents, capacity, parameters, probes, slot,
				probe_slots_used, event, settings, storage, request);
		if (result.outcome == LongAxisSplitOutcome::GrowStorage) {
			capacity = growStorage(storage, capacity, gaussian_count + result.children, gaussian_count, probe_slots_used);
			continue;
		}
		storage.probe_slots_used = result.probe_slots_used;
		return result.live;
	}
}

void densifyAndPrune(TrainingStorage& storage, const CompiledDensityEvent& event, const DensitySettings& settings,
		bool probes)
{
	const auto retain = event.retained_statistics;
	const auto& density = settings.structure;
	const auto parents = selectStructureParents(storage, density, settings.prune_min_opacity, event);
	const bool retain_probe_slots = retain.structure && probes;
	const auto result = structureDensifyWithCapacityRetry(storage, parents, event, settings, probes);
	auto& probe_slots_used = storage.probe_slots_used;
	const auto& statistics = storage.raster_bindings.statistics;
	const auto live = result.live;
	const auto probe_clear_end = probe_slots_used + result.added;
	std::vector<at::Tensor> accumulators;
	if (retain.structure) {
		accumulators.push_back(statistics.freq_stats);
		if (probes) {
			accumulators.push_back(storage.tensors[kProbeCount].slice(0, 0, probe_clear_end));
			accumulators.push_back(storage.tensors[kProbeLossgrad].slice(0, 0, probe_clear_end));
		}
	}
	if (retain.densification)
		accumulators.push_back(statistics.densification_statistics);
	auto slots = retain_probe_slots ? statistics.probe_slot : storage.empty_indices;
	probe_slots_used = probes ? live : 0;
	rebindGaussians(storage, live, probe_slots_used);
	storage.moments_zeroed_step = event.iteration;
	constexpr double kOpacityCeiling = 0.8;
	ResetOpacityCUDA(storage.opacity, kOpacityCeiling, momentTensors(storage.tensors, live), slots);
	ZeroTensorsCUDA(accumulators);
	if (!retain.structure) {
		releaseStructureStatistics(storage);
		probe_slots_used = 0;
		storage.gather_groups.clear();
	}
	storage.gaussian_count = live;
}

void longAxisSplitAndRebind(TrainingStorage& storage, const CompiledDensityEvent& event,
		const DensitySettings& settings,
													 bool probes_read, bool reset_moments)
{
	const bool opacity_gate = event.plan.kind == DensityKind::LongAxisWithOpacityGate;
	const auto parents = selectLongAxisParents(storage, settings.long_axis, opacity_gate, settings.prune_min_opacity);
	const auto live = longAxisSplitAndPrune(storage, parents, event, settings, reset_moments, probes_read);
	rebindDensityGaussians(storage, live);
	if (reset_moments)
		decayOpacity(storage, event, settings.opacity_reset_decay, MomentState::ClearNow);
}

void gatherMortonOrderedGaussians(TrainingStorage& storage, RetainedStatistics retain, int64_t coefficients,
		const at::Tensor& prune_mask, bool reuse_morton_order_if_unchanged, int64_t iteration)
{
	const auto request = historyGatherRequest(storage, retain, coefficients, iteration);
	const auto live = GatherSurvivorsCUDA(prune_mask, storage, request, reuse_morton_order_if_unchanged);
	rebindDensityGaussians(storage, live);
}

void densifyAndPruneGaussians(TrainingStorage& storage, bool probes, const DensitySettings& settings,
		const CompiledDensityEvent& event)
{
	const auto& plan = event.plan;
	const auto coefficients = event.sh_rest_coefficients;
	const auto retain = event.retained_statistics;
	switch (plan.kind) {
		case DensityKind::Structure:
		case DensityKind::StructureWithOptimizerPrune:
			densifyAndPrune(storage, event, settings, probes);
			if (plan.opacity_decay_placement == OpacityDecayPlacement::AfterStructureCap)
				decayOpacity(storage, event, settings.opacity_reset_decay, MomentState::AlreadyCleared);
			break;
		case DensityKind::LongAxis:
		case DensityKind::LongAxisWithOpacityGate:
			longAxisSplitAndRebind(storage, event, settings, probes && retain.structure,
														 plan.opacity_decay_placement == OpacityDecayPlacement::DuringLongAxisRebind);
			break;
		case DensityKind::None:
			if (plan.opacity_decay_placement == OpacityDecayPlacement::Standalone)
				decayOpacity(storage, event, settings.opacity_reset_decay, MomentState::ClearNow);
			break;
	}
	if (plan.opacity_prune) {
		const auto prune_mask = PruneMaskCUDA(storage.opacity, storage.raster_bindings.parameters.scaling,
																					settings.prune_min_opacity, settings.prune_max_scale);
		gatherMortonOrderedGaussians(storage, retain, coefficients, prune_mask,
														plan.reuse_morton_order_if_unchanged, event.iteration);
	}
}


}
