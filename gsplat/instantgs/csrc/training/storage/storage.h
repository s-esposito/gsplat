#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include "scene.h"
#include "training/optimizer.h"
#include "training/storage/storage_kernels.h"

constexpr at::ScalarType kParamDtype = c10::CppTypeToScalarType<STORAGE::Parameter>::value;
constexpr at::ScalarType kShRestValueDtype = c10::CppTypeToScalarType<STORAGE::ShRestValue>::value;
constexpr at::ScalarType kAdamElementDtype = c10::CppTypeToScalarType<STORAGE::AdamElementWord>::value;
constexpr at::ScalarType kAdamRgbDtype = c10::CppTypeToScalarType<STORAGE::AdamRgbWord>::value;
constexpr at::ScalarType kAdamExponentDtype = c10::CppTypeToScalarType<STORAGE::AdamExponent>::value;

inline const long long* int64Data(const at::Tensor& t) { return (const long long*)t.data_ptr<int64_t>(); }

namespace instantgs { struct TrainingStorage; }

namespace STORAGE
{
struct InitialAttributes {
	at::Tensor features_dc, sh_rest, scales, rotations, opacity_logits;
};
InitialAttributes CreateFromPcdCUDA(
	const at::Tensor &colors, const at::Tensor &dist2, const double min_dist2, const double opacity,
	const double sh_c0);
void AppendBboxFacesCUDA(at::Tensor &xyz, at::Tensor &features_dc, at::Tensor &sh_rest,
	at::Tensor &scaling, at::Tensor &rotation, at::Tensor &opacity, int64_t start,
	const std::vector<double> &low, const std::vector<double> &high, int64_t grid, double opacity_value);

void ZeroTensorsCUDA(const std::vector<at::Tensor> &tensors);
using GatherTensors = std::pair<at::Tensor, at::Tensor>;

struct GatherCopy {
	GatherTensors tensors;
	GatherMode mode;
};
enum class MomentGroup { Xyz, Sh, Opacity, Scale, Rotation };
struct GatherState {
	MomentGroup group;
	GatherTensors moments, exponents;
};
struct GatherWave {
	std::vector<GatherCopy> copies;
	std::vector<GatherState> states;
};
struct GatherArgs {
	std::vector<GatherWave> waves;
	int64_t sh_rest_coefficients = 0, adam_coefficients = 0;
	unsigned int rounding_step = 0;
	bool moment_reset = false;
	at::Tensor moment_reset_mask;
	int64_t moment_reset_from = 0;
};
void GatherGaussiansMappedCUDA(const GatherArgs& gather, const at::Tensor &indices,
	const ShRestSourceMap &sh_rest_sources);
void CopyStorageRangeCUDA(const at::Tensor &source, const at::Tensor &destination, const int64_t elements,
	const bool zero_tail);
void CompactProbeTensorsCUDA(const std::vector<at::Tensor> &sources, const std::vector<at::Tensor> &destinations,
	at::Tensor &slot, const int64_t n);
void DecayOpacityCUDA(at::Tensor &opacity, const double decay, const std::vector<at::Tensor> &moment_tensors);
void ResetOpacityCUDA(at::Tensor &opacity, const double ceiling,
	const std::vector<at::Tensor> &moment_tensors, at::Tensor &slot);

void AssignProbeSlotsCUDA(at::Tensor &slots, const int64_t first);

enum StorageTensor {
	kXyz, kDc, kRest, kOpacity, kScale, kRotation,
	kDensity, kFreqStats, kProbeCount, kProbeLossgrad, kProbeSlot,
	kXyzMoments, kXyzExponents, kShRest, kShExponents, kOpacityMoments, kOpacityExponents,
	kScaleMoments, kScaleExponents, kRotationMoments, kRotationExponents, kStorageTensorCount
};
using StorageTensors = std::array<at::Tensor, kStorageTensorCount>;

inline bool probeSlotIndexed(StorageTensor slot)
{
	return slot == kProbeCount || slot == kProbeLossgrad;
}

// Gathers write only the active coefficients of the SH records, so every buffer of them starts as zeros.
inline bool shRecords(StorageTensor slot)
{
	return slot == kRest || slot == kShRest || slot == kShExponents;
}

struct StorageView {
	at::Tensor view;
	StorageTensor tensor;
};

// A scratch buffer serves tensors that share a per-Gaussian shape, dtype and Adam state slot.
struct ScratchKey {
	std::vector<int64_t> shape;
	at::ScalarType dtype;
	StorageTensor state_tensor;
	auto tied() const { return std::tie(shape, dtype, state_tensor); }
	bool operator<(const ScratchKey& other) const { return tied() < other.tied(); }
	bool operator==(const ScratchKey& other) const { return tied() == other.tied(); }
	bool operator!=(const ScratchKey& other) const { return tied() != other.tied(); }
};
using ScratchTensors = std::map<ScratchKey, at::Tensor>;
ScratchKey scratchKey(std::vector<int64_t> shape, at::ScalarType dtype,
	StorageTensor state_tensor = kStorageTensorCount);
ScratchKey scratchKey(const at::Tensor& tensor, StorageTensor state_tensor = kStorageTensorCount);

struct GatherAdamField {
	MomentGroup group;
	bool moments;
};

struct GatherTensor {
	StorageTensor tensor;
	std::variant<GatherMode, GatherAdamField> field;
};

struct GatherGroup {
	ScratchKey scratch_key;
	std::vector<GatherTensor> tensors;
};

struct GatherStorageTensor {
	StorageTensor tensor;
	at::Tensor source;
};

struct GatherRotation {
	ScratchKey scratch_key;
	at::Tensor first;
	std::vector<GatherStorageTensor> tensors;
};

struct GatherRequest {
	const std::vector<GatherGroup>* groups;
	size_t waves;
	bool skip_moments;
	int64_t adam_coefficients, parameter_coefficients;
	bool moment_reset;
	at::Tensor moment_reset_mask;
	int64_t moment_reset_from;
	unsigned int rounding_step;
};

struct PreparedGather {
	GatherArgs args;
	std::vector<GatherRotation> rotation;
};

PreparedGather prepareGather(const instantgs::TrainingStorage& storage, const GatherRequest& request,
	bool reblock_only);
void gatherGaussians(instantgs::TrainingStorage& storage, PreparedGather gather, const at::Tensor& indices,
	const ShRestSourceMap& sh_rest_sources);
void compactProbeTensors(instantgs::TrainingStorage& storage, int64_t gaussian_count);

}

namespace instantgs {

struct RetainedStatistics {
	bool structure, densification;
};

struct TrainingStatistics {
	at::Tensor densification_statistics, freq_stats, probe_count, probe_lossgrad_sum, probe_slot;
};

struct RasterModelBindings {
	GaussianParameters parameters;
	TrainingStatistics statistics;
	MainAdamTensors adam;
	ShAdamTensors sh;
};

struct TrainingGaussians {
	TrainingStorage& storage;
	const RasterModelBindings& model;
	MainAdamSteps& adam;
	int64_t live;
	bool probes;
};

struct GatherGroups {
	std::vector<STORAGE::GatherGroup> groups;
	size_t waves = 0;
};

struct TrainingStorage {
	STORAGE::StorageTensors tensors;
	STORAGE::ScratchTensors scratch;
	std::vector<STORAGE::StorageView> bindings;
	MainAdamSteps adam;
	at::Tensor opacity, empty_indices;
	int64_t gaussian_count, capacity, probe_slots_used, moments_zeroed_step = 0;
	RasterModelBindings raster_bindings;
	at::Tensor optimizer_prune_workspace;
	bool probes;
	std::map<std::pair<bool, bool>, GatherGroups> gather_groups;

	const GatherGroups& gather(RetainedStatistics retain);
	void markOptimizerPrune(at::Tensor prune, const at::Tensor& parents, int64_t iteration, double prune_fraction,
		double min_opacity, float denominator_floor, bool release);
};

struct StorageSettings {
	double probe_split_ratio_threshold, adam_beta1, adam_beta2, adam_eps, feature_lr, feature_rest_lr, opacity_lr;
};

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, const StorageSettings& settings,
		RetainedStatistics statistics, int64_t initial_capacity, const std::vector<double>& xyz_lr,
		const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr);
void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces, const at::Tensor& points);
TrainingGaussians trainingGaussians(TrainingStorage& storage);
void releaseParameterScratch(TrainingStorage& storage);
int64_t growStorage(TrainingStorage& storage, int64_t old_capacity, int64_t need, int64_t gaussian_count,
		int64_t probe_slots_used);
void rebindGaussians(TrainingStorage& storage, int64_t live, int64_t probe_slots_used);
void rebindDensityGaussians(TrainingStorage& storage, int64_t live);
std::vector<at::Tensor> momentTensors(const STORAGE::StorageTensors& tensors, int64_t gaussian_count);
STORAGE::GatherRequest historyGatherRequest(TrainingStorage& storage, RetainedStatistics retain, int64_t coefficients,
		int64_t iteration);

}
