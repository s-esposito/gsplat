#pragma once
#include <ATen/core/Tensor.h>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <vector>
#include "common/batch.h"
#include "common/formats.h"
#include "common/launch_graph.h"
#include "training/optimizer.h"
#include "training/densification/statistics_kernels.h"

// Tile-order state kinds; a state is slot | kind << 1.
constexpr int64_t kTileOrderNone = 0, kTileOrderStale = 1, kTileOrderReady = 2;

constexpr int64_t encodeTileOrder(int64_t kind, int64_t slot) { return slot | (kind << 1); }
constexpr int64_t tileOrderKind(int64_t state) { return state >> 1; }
constexpr int64_t tileOrderSlot(int64_t state) { return state & 1; }
constexpr int64_t tileOrderTargetSlot(int64_t state) { return tileOrderSlot(state) ^ 1; }

struct TileCacheStates
{
	std::array<int64_t, kMaxBatchViews> entries{};
};

struct PendingIteration
{
	int B = 0;
	std::vector<at::Tensor> keep;
};

// The handles alias TrainingState's parameters and buffers: every writer rebinds them with set_, never assigns.
struct TrainingSceneArgs
{
	at::Tensor means3D, opacity, scales, rotations, dc, sh_rest;
	at::Tensor background;
	float compact_box_mult = 0.0f;
	at::Tensor geomBuffer, binningBuffer, imgBuffer, sampleBuffer, projectedGradBuffer, cov2D_depth_buffer;
};

struct TrainingDrawArgs
{
	at::Tensor viewmatrix, campos;
	std::vector<float> tan_fovx, tan_fovy;
	std::vector<int64_t> image_indices;
	int image_height = 0;
	int image_width = 0;
	int degree = 0;
	std::vector<at::Tensor> tile_caches;
	at::Tensor color_buffer;
	bool freq_statistics = false;
	bool abs_grad = false;
};

struct ForwardContext
{
	const TrainingSceneArgs& scene;
	const TrainingDrawArgs& draw;
	CameraImageIndices image_indices{};
	at::Tensor cov2D_depth;
	int sort_capacity = 0;
	int bucket_word = 0;
	int pair_slot = -1;  // Pair readback sequence; -1 means no readback.
	int render_record = 0;
};

struct TrainingForwardStatistics
{
	at::Tensor cov2D_depth, means2D_conic_opacity, visibility_filter_bits;
};

// Training-owned FP16 pixel2 views become readable after graph submission. The next draw reuses their storage.
struct TrainingForwardResult
{
	ForwardContext context;
	at::Tensor projected_grads;
};

struct TrainingCall
{
	int64_t sequence = -1;
	OptimizerCheckpoint checkpoint;
	MainAdamBindArgs bind;
	TrainingSceneArgs* scene = nullptr;
	const TrainingDrawArgs* draw = nullptr;
	TileCacheStates tile_cache_states;
	launch_graph::Record loss;
	std::vector<at::Tensor> loss_targets;
	at::Tensor packed_gradient, raster_gradient;
	int stats_records = 0;
	launch_graph::Record stats[kMaxFreqChunks];
	std::vector<at::Tensor> stats_inputs;
};

struct ReplayLog
{
	static constexpr int kCalls = 8;
	TrainingCall calls[kCalls];
	TrainingCall* open = nullptr;
	int64_t next_sequence = 0;

	TrainingCall& at(const int64_t call) { return calls[call % kCalls]; }
};

struct Execution
{
	explicit Execution(float depth_scale, uint32_t freq_transmittance_gate)
		: depth_scale(depth_scale), freq_transmittance_gate(freq_transmittance_gate) {}
	~Execution();
	Execution(const Execution&) = delete;
	Execution& operator=(const Execution&) = delete;
	void abortReplay() noexcept;

	const float depth_scale;
	const uint32_t freq_transmittance_gate;
	c10::DeviceIndex replay_device = -1;
	PendingIteration pending;
	launch_graph::List list;
	ReplayLog replay;
	launch_graph::Graph graph;
};

void DrainPairCountsCUDA(Execution& execution);
void SetPairOverflowReplayEnabledCUDA(Execution& execution, bool on);
enum class PairCountMode { CheckOnly, Consume };
void CheckPairOverflowCUDA(Execution& execution, Optimizer& optimizer, PairCountMode counts);
void logTrainingLoss(Execution& execution, TrainingCall& call, int loss_record,
	const std::vector<at::Tensor>& targets, const at::Tensor& packed_gradient,
	const at::Tensor& raster_gradient);
void launchPendingIteration(Execution& execution);
void dropPendingIteration(Execution& execution);
void launchIteration(Execution& execution);
void launchRemainingLoss(Execution& execution);
void joinAfter(launch_graph::List& list, int first);
void markForwardPending(Execution& execution, int B, std::initializer_list<const at::Tensor*> owners,
	const std::vector<at::Tensor>& tile_caches);
bool backwardJoinsPendingForward(Execution& execution, int B);
void launchStatistics(launch_graph::List& stats);

TrainingCall& bindTrainingStep(Execution& execution, Optimizer& optimizer, const MainAdamBindArgs& bind);
void completeTrainingStep(Execution& execution, Optimizer& optimizer);
void logTrainingStatistics(TrainingCall& call, const launch_graph::List& stats,
	std::initializer_list<const at::Tensor*> inputs,
	std::initializer_list<const std::vector<at::Tensor>*> camera_inputs);
void replayTrainingCalls(Execution& execution, Optimizer& optimizer, int64_t call);

TrainingForwardResult trainingForward(Execution& execution, TrainingCall& call, bool replay);
TrainingForwardStatistics geometryStatistics(const at::Tensor& geomBuffer, const at::Tensor& cov2D_depth, int B, int P);
at::Tensor projectedGradTensor(const at::Tensor& projected_grads, int64_t views, int64_t points);
void backwardAndApplyAdam(Execution& execution, const ForwardContext& c, const at::Tensor& projected_grad_tensor,
	const at::Tensor& raster_gradient, Optimizer& optimizer);
