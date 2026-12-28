#pragma once
#include <array>
#include <cstdint>
#include <ATen/core/Tensor.h>
#include <vector>

using FreqSeedHash = std::array<unsigned int, 2>;
FreqSeedHash freqSeedHash(uint64_t seed);

struct TrainingCall;

struct TrainingForwardStatistics;
namespace instantgs {
struct FreqCameras {
	std::vector<at::Tensor> maps, view_rotations;
	std::vector<FreqSeedHash> seed_hashes;
};
struct FreqSettings;
struct GaussianParameters;
struct TrainingStatistics;
}

void UpdateFreqStatsCUDA(TrainingCall& call, const instantgs::FreqCameras& cameras,
	const std::vector<float>& tanfovx, const std::vector<float>& tanfovy,
	const instantgs::FreqSettings& settings, const TrainingForwardStatistics& forward,
	const instantgs::GaussianParameters& parameters, const at::Tensor& projected_grads,
	const at::Tensor& pixel_gradient, const instantgs::TrainingStatistics& statistics, bool probes);
