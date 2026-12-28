#pragma once

#include "training/adam.h"
#include "common/quantization.cuh"

constexpr uint32_t packMomentStartStep(uint32_t step)
{
	return step << kMomentStartStepShift;
}

__device__ __forceinline__ void storeParamIfChanged(float& param, const float old, const float x)
{
	if (__float_as_uint(x) != __float_as_uint(old))
		param = x;
}

namespace ADAM
{
namespace e4m3
{
__device__ __forceinline__ float meanSquareMomentWeight(const float beta2)
{
	return __fmul_rn(1.0f - beta2, 1.0f / 3.0f);
}

__device__ __forceinline__ unsigned int sharedSecondMomentStep(float* __restrict__ param,
	unsigned int* __restrict__ word_address, const unsigned int word, const unsigned int exponents,
	const float (&gradients)[3], const bool live, const bool update,
	const float beta1, const float beta2, const float moment2_weight, const float eps,
	const float step_size, const float inv_bias_correction2_sqrt,
	const unsigned int step, const int gaussian, const int stream, float (&delta)[3])
{
	float old_value[4];
	dequantizeWord(word, exponents, old_value);
	const float square_sum = __fmaf_rn(gradients[2], gradients[2],
		__fmaf_rn(gradients[1], gradients[1], __fmul_rn(gradients[0], gradients[0])));
	const float root = update
		? sqrtApprox(__fmaf_rn(moment2_weight, square_sum, __fmul_rn(__fmul_rn(old_value[3], old_value[3]), beta2)))
		: old_value[3];
	const float inv_denominator = rcpApprox(__fmaf_rn(root, inv_bias_correction2_sqrt, eps));
	const int root_exponent = blockExponent(warpMaxAbsLive(root, live));
	const float root_scaled = roundStochasticNonNegative(__fmul_rn(root, pow2(-root_exponent)),
		roundingUniform(step, stream, gaussian));

	float scaled_m1[3];
	int m1_exponent[3];
	#pragma unroll
	for (int k = 0; k < 3; ++k)
	{
		const float next_m1 = __fmaf_rn(1.0f - beta1, gradients[k], __fmul_rn(old_value[k], beta1));
		delta[k] = update ? __fmul_rn(__fmul_rn(step_size, next_m1), inv_denominator) : 0.0f;
		if (param != nullptr && live && update)
		{
			const float old_param = param[k];
			storeParamIfChanged(param[k], old_param, __fsub_rn(old_param, delta[k]));
		}
		const float stored = update ? next_m1 : old_value[k];
		m1_exponent[k] = blockExponent(warpMaxAbsLive(stored, live));
		scaled_m1[k] = __fmul_rn(stored, pow2(-m1_exponent[k]));
	}
	const unsigned int next_word = quantizePairRne(scaled_m1[0], scaled_m1[1])
		| (quantizePairRne(scaled_m1[2], root_scaled) << 16);
	if (live && next_word != word)
		*word_address = next_word;
	return packExponents(m1_exponent[0], m1_exponent[1], m1_exponent[2], root_exponent);
}
}

}

__device__ __forceinline__ unsigned int resetDensificationStatsWord(const unsigned int* source_stats,
	const unsigned int element,
	const unsigned int words, const bool reset_gaussian, const unsigned int step)
{
	return element + 1 < words ? 0u : reset_gaussian ? packMomentStartStep(step)
		: source_stats[element] & kDensificationMetadataMask;
}

__device__ __forceinline__ unsigned int* shStateRow(unsigned int* state, const int row, const long long gaussian)
{
	return recordRow<ADAM::sh_rest::kStateRows>(state, row, gaussian);
}

__device__ __forceinline__ unsigned int* shStateExponentWords(signed char* exponents, const long long gaussian)
{
	return reinterpret_cast<unsigned int*>(recordRow<ADAM::sh_rest::kExponentRows>(exponents, 0, gaussian));
}

__device__ __forceinline__ void shAdamPrefetchWarpGaussians(const ShAdamState& sh, const int warp_first_gaussian,
	const int degree)
{
	const int coefficients = shRestCoefficients(degree);
	const int t = (int)(threadIdx.x & 31);
	if (t < coefficients)
		prefetchL2(shStateRow(sh.state, t + 1, warp_first_gaussian));
	else if (t == coefficients)
		prefetchL2(shStateExponentWords(sh.exponents, warp_first_gaussian));
}

__device__ __forceinline__ void shAdamPrefetchWarpValues(const ShAdamState& sh, const int warp_first_gaussian,
	const int degree)
{
	constexpr int kLineRows = 128 / kExponentBlockGaussians;
	const int row = (int)(threadIdx.x & 31) * kLineRows;
	const int rows = shRestCoefficients(degree) * kShChannels;
	if (row < rows + kLineRows)
		prefetchL2(recordRow<kShRestRows>(sh.param, row < rows ? row : kShRestValues, warp_first_gaussian));
}

__device__ __forceinline__ void mainAdamPrefetchWarpGaussians(const AdamStep& step, const long long warp_first_gaussian)
{
	const int l = (int)(threadIdx.x & 31);
	const void* line = nullptr;
	if (l < 3) line = reinterpret_cast<const char*>(step.dc_param + warp_first_gaussian * 3) + l * 128;
	else if (l == 3) line = shStateRow(step.sh_state, 0, warp_first_gaussian);
	else if (l < 7) line = reinterpret_cast<const char*>(step.xyz_param + warp_first_gaussian * 3) + (l - 4) * 128;
	else if (l < 9) line = reinterpret_cast<const char*>(step.xyz_moments + warp_first_gaussian * 3) + (l - 7) * 128;
	else if (l == 9) line = shStateExponentWords(step.sh_exponents, warp_first_gaussian);
	else if (l == 10) line = step.xyz_exponents + ADAM::main_groups::recordOffset(warp_first_gaussian);
	else if (l == 11) line = step.opacity_exponents + ADAM::main_groups::recordOffset(warp_first_gaussian);
	else if (step.ema_opacity != nullptr && l == 12) line = step.ema_opacity + warp_first_gaussian;
	if (line != nullptr)
		prefetchL2(line);
}

__device__ __forceinline__ void covAdamPrefetchWarpGaussians(const AdamStep& step, const long long warp_first_gaussian)
{
	const int l = (int)(threadIdx.x & 31);
	const void* line = nullptr;
	if (l < 2) line = reinterpret_cast<const char*>(step.scale_moments + warp_first_gaussian * 3) + l * 128;
	else if (l < 4) line = reinterpret_cast<const char*>(step.rotation_moments + warp_first_gaussian * 4)
		+ (l - 2) * 128;
	else if (l == 4) line = step.scale_exponents + ADAM::main_groups::recordOffset(warp_first_gaussian);
	else if (l == 5) line = step.rotation_exponents + ADAM::main_groups::recordOffset(warp_first_gaussian);
	if (line != nullptr)
		prefetchL2(line);
}

struct ShCoefficientRecord
{
	unsigned int word;
	unsigned short red_green;
	signed char blue;
};

__device__ __forceinline__ ShCoefficientRecord shLoadCoefficient(const ShAdamState& sh, const int idx,
	const int coefficient)
{
	ShCoefficientRecord record = {0u, 0u, 0};
	if (idx < sh.gaussian_count)
	{
		const int lane = (int)(threadIdx.x & 31);
		const signed char* const sh_rest = shRestRow(sh.param, coefficient, idx);
		record.word = shStateRow(sh.state, coefficient + 1, idx)[lane];
		record.red_green = reinterpret_cast<const unsigned short*>(sh_rest)[lane];
		record.blue = sh_rest[kShBlueOffset + lane];
	}
	return record;
}

template <bool ROUND_INACTIVE, unsigned int STREAM, typename Value>
__device__ __forceinline__ unsigned int quantizeShCoefficient(Value value, bool live, bool owns_exponent,
	unsigned int step, int coefficient, int gaussian, signed char (&sh_rest)[3])
{
	unsigned int word = 0;
	#pragma unroll
	for (int k = 0; k < 3; ++k)
	{
		const float x = value(k);
		const int exponent = ADAM::shRestExponent(warpMaxAbsLive(x, live));
		if (ROUND_INACTIVE || live)
			sh_rest[k] = ADAM::quantizeShRest(x, exponent,
				roundingUniform(step, STREAM + coefficient * static_cast<int>(kAdamRgbStreamStride) + k, gaussian));
		if (owns_exponent)
			word |= (unsigned int)(exponent & 0xff) << (8 * k);
	}
	return word;
}

__device__ __forceinline__ void shAdamStepCoefficient(const ShAdamState& sh, const int idx, const int coefficient,
	const ShCoefficientRecord old, const float (&gradients)[3],
	const float step_size, const float inv_bias_correction2_sqrt, const unsigned int step, const float moment2_weight,
	const bool update, const unsigned int moment_exponent_words, unsigned int& next_moment_exponent_words,
	const unsigned int param_exponent_words, unsigned int& next_param_exponent_words)
{
	const bool live = idx < sh.gaussian_count;
	const int lane = (int)(threadIdx.x & 31);
	float delta[3];
	const unsigned int next_exponents = ADAM::e4m3::sharedSecondMomentStep(nullptr,
		shStateRow(sh.state, coefficient + 1, idx) + lane, old.word,
		__shfl_sync(kFullMask, moment_exponent_words, coefficient), gradients, live, update, sh.beta1, sh.beta2,
		moment2_weight, sh.eps, step_size, inv_bias_correction2_sqrt, step, idx,
		kAdamStreamShRoot + coefficient * kAdamRgbStreamStride, delta);
	const unsigned int param_exponents = __shfl_sync(kFullMask, param_exponent_words, coefficient);
	signed char* const sh_rest = shRestRow(sh.param, coefficient, idx);
	signed char next_values[3];
	const auto next_param_exponents = quantizeShCoefficient<true, kAdamStreamShRest>([&](int k) {
		const signed char old_value = k == 2 ? old.blue : unpackShRedGreen(old.red_green, k);
		return __fsub_rn(__fmul_rn((float)old_value, shRestScale(param_exponents, k)), delta[k]);
	}, live, true, step, coefficient, idx, next_values);
	const unsigned short next_red_green = packShRedGreen(next_values[0], next_values[1]);
	if (live && next_red_green != old.red_green)
		reinterpret_cast<unsigned short*>(sh_rest)[lane] = next_red_green;
	if (live && next_values[2] != old.blue)
		sh_rest[kShBlueOffset + lane] = next_values[2];
	if (lane == coefficient)
	{
		next_moment_exponent_words = next_exponents;
		next_param_exponent_words = next_param_exponents;
	}
}

constexpr int kShBatchThreads = 128;
constexpr int kRegisterViews = 2;

constexpr unsigned int shBatchStageBytes(int views)
{
	return views > kRegisterViews ? (unsigned int)((views - kRegisterViews) * 6 * kShBatchThreads * sizeof(float)) : 0u;
}

__device__ __forceinline__ void shStoreBatchStage(
	float* __restrict__ stage, const int staged, const vec3 direction, const vec3 gradient)
{
	float* const base = stage + staged * 6 * kShBatchThreads + threadIdx.x;
	base[0 * kShBatchThreads] = direction.x;
	base[1 * kShBatchThreads] = direction.y;
	base[2 * kShBatchThreads] = direction.z;
	base[3 * kShBatchThreads] = gradient.x;
	base[4 * kShBatchThreads] = gradient.y;
	base[5 * kShBatchThreads] = gradient.z;
}

__device__ __forceinline__ const float* shBatchStageBase(const float* stage, int staged)
{
	return stage + staged * 6 * kShBatchThreads + threadIdx.x;
}

__device__ __forceinline__ vec3 stagedDirection(const float* base)
{
	return vec3(base[0], base[kShBatchThreads], base[2 * kShBatchThreads]);
}

__device__ __forceinline__ vec3 stagedGradient(const float* base)
{
	return vec3(base[3 * kShBatchThreads], base[4 * kShBatchThreads], base[5 * kShBatchThreads]);
}

template<int B>
__device__ __forceinline__ vec3 shRestGradient(const int k,
	const ShDirection (&direction)[kRegisterViews], const vec3 (&gradient)[kRegisterViews],
	const unsigned int views, const float* __restrict__ stage)
{
	vec3 g(0.f);
	#pragma unroll
	for (int v = 0; v < (B < kRegisterViews ? B : kRegisterViews); ++v)
		if (viewVisible(views, v))
			g += shRestBasis(k, direction[v]) * gradient[v];
	#pragma unroll
	for (int v = kRegisterViews; v < B; ++v)
	{
		if (viewVisible(views, v))
		{
			const float* base = shBatchStageBase(stage, v - kRegisterViews);
			g += shRestBasis(k, ShDirection(stagedDirection(base))) * stagedGradient(base);
		}
	}
	return g;
}

template<int B>
__device__ __forceinline__ void shAdamStepGaussian(const ShAdamState& sh, const int idx, const int degree,
	const vec3 (&direction)[kRegisterViews], const vec3 (&gradient)[kRegisterViews], const unsigned int views,
	const float* __restrict__ stage,
	const float step_size, const float inv_bias_correction2_sqrt, const unsigned int step)
{
	const bool active = views != 0u;
	if (!__any_sync(kFullMask, active) || degree <= 0)
		return;
	const int coefficients = shRestCoefficients(degree);
	const int lane = (int)(threadIdx.x & 31);
	unsigned int* const moment_exponents = shStateExponentWords(sh.exponents, idx) + 1 + lane;
	unsigned int* const param_exponents =
		reinterpret_cast<unsigned int*>(recordRow<kShRestRows>(sh.param, kShRestValues, idx)) + lane;
	const unsigned int moment_exponent_words = lane < coefficients ? *moment_exponents : 0u;
	unsigned int next_moment_exponent_words = moment_exponent_words;
	const unsigned int param_exponent_words = lane < coefficients ? *param_exponents : 0u;
	unsigned int next_param_exponent_words = param_exponent_words;
	const ShDirection d[kRegisterViews] = {ShDirection(direction[0]), ShDirection(direction[1])};
	const float moment2_weight = ADAM::e4m3::meanSquareMomentWeight(sh.beta2);
	#pragma unroll 1
	for (int k = 0; k < coefficients; ++k)
	{
		const ShCoefficientRecord old = shLoadCoefficient(sh, idx, k);
		const vec3 g = shRestGradient<B>(k, d, gradient, views, stage);
		const float gradients[3] = {g.x, g.y, g.z};
		shAdamStepCoefficient(sh, idx, k, old, gradients, step_size, inv_bias_correction2_sqrt, step, moment2_weight,
			active, moment_exponent_words, next_moment_exponent_words, param_exponent_words, next_param_exponent_words);
	}
	if (next_moment_exponent_words != moment_exponent_words)
		*moment_exponents = next_moment_exponent_words;
	if (next_param_exponent_words != param_exponent_words)
		*param_exponents = next_param_exponent_words;
}

__device__ __forceinline__ float loadEmaResidual(const EmaResidual* residual)
{
	return __half2float(*residual);
}

__device__ __forceinline__ void updateEma(EmaResidual* residual, const float delta, const float weight)
{
	const float value = fmaf(-delta, weight, loadEmaResidual(residual));
	*residual = __float2half_rn(value);
}

struct AdamElement { std::make_unsigned_t<STORAGE::AdamElementWord> word; float param; };

struct OpacityEntropy
{
	float gradient;
	bool applies;
};

template<int B>
__device__ __forceinline__ OpacityEntropy opacityEntropy(const AdamStep& step, const float p, const float raw,
	const unsigned int views)
{
	float inverse_counts = 0.0f;
	#pragma unroll
	for (int v = 0; v < B; ++v)
	{
		const float reciprocal = (step.entropy_reciprocals != nullptr && viewVisible(views, v))
			? step.entropy_reciprocals[v] : 0.0f;
		if (reciprocal > 0.0f)
			inverse_counts += reciprocal;
	}
	float entropy = 0.0f;
	bool applies = false;
	if (inverse_counts > 0.0f
		&& !(p <= step.penalties.entropy_probability_cutoff || p >= 1.0f - step.penalties.entropy_probability_cutoff))
	{
		applies = true;
		entropy = step.entropy_weight * inverse_counts * (p * (1.0f - p) * -raw);
	}
	return {entropy, applies};
}

__device__ __forceinline__ float applyPenalty(const float raw, const float raw_lr, const float gradient,
	const float inv_denominator, const float limit)
{
	return raw - raw_lr * fminf(fmaxf(__fmul_rn(gradient, inv_denominator), -limit), limit);
}

template<bool SCALE_DAR>
__device__ __forceinline__ float adamStepParam(float* __restrict__ param, const long long index,
	const AdamElement state, const float step_size, const AdamStep& step, const float opacity_entropy,
	const float moment1, const float root)
{
	const float inv_denominator = rcpApprox(__fmaf_rn(root, step.inv_bias_correction2_sqrt, step.eps));
	const float old_raw = state.param;
	float new_raw = __fsub_rn(old_raw, __fmul_rn(__fmul_rn(step_size, moment1), inv_denominator));
	if constexpr (SCALE_DAR)
		if (step.scale_reg.coefficient != 0.0f)
			new_raw = applyPenalty(new_raw, step.scale_reg.raw_lr, step.scale_reg.coefficient * expApprox(old_raw),
				inv_denominator, step.penalties.normalized_penalty_limit);
	if (opacity_entropy != 0.0f)
		new_raw = applyPenalty(new_raw, step.opacity_raw_lr, opacity_entropy,
			inv_denominator, step.penalties.normalized_penalty_limit);
	storeParamIfChanged(param[index], old_raw, new_raw);
	return new_raw;
}

template<int COMPONENTS>
__device__ __forceinline__ void adamQuantizeAndStore(
	std::make_unsigned_t<STORAGE::AdamElementWord>* __restrict__ moments, STORAGE::AdamExponent* __restrict__ exponents,
	const int warp_first_gaussian, const uint2 record, const bool (&live)[COMPONENTS],
	const std::make_unsigned_t<STORAGE::AdamElementWord> (&old_word)[COMPONENTS],
	const float (&moment1)[COMPONENTS], const float (&root)[COMPONENTS], const int stream, const unsigned int step)
{
	static_assert(COMPONENTS >= 1 && COMPONENTS <= ADAM::main_groups::kMaxComponents,
		"each 32-bit word holds four byte exponents");
	const int lane = (int)(threadIdx.x & 31);
	float m1_max[COMPONENTS];
	float root_max[COMPONENTS];
	#pragma unroll
	for (int k = 0; k < COMPONENTS; ++k)
	{
		m1_max[k] = 0.0f;
		root_max[k] = 0.0f;
	}
	#pragma unroll
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int component = (lane + round * 32) % COMPONENTS;
		#pragma unroll
		for (int k = 0; k < COMPONENTS; ++k)
			if (live[round] && k == component)
			{
				m1_max[k] = fmaxf(m1_max[k], fabsf(moment1[round]));
				root_max[k] = fmaxf(root_max[k], root[round]);
			}
	}
	int m1_exponents[ADAM::main_groups::kMaxComponents] = {0, 0, 0, 0};
	int root_exponents[ADAM::main_groups::kMaxComponents] = {0, 0, 0, 0};
	#pragma unroll
	for (int k = 0; k < COMPONENTS; ++k)
	{
		m1_exponents[k] = ADAM::e4m3::blockExponent(warpMaxNonNegative(kFullMask, m1_max[k]));
		root_exponents[k] = ADAM::e4m3::blockExponent(warpMaxNonNegative(kFullMask, root_max[k]));
	}
	#pragma unroll
	for (int round = 0; round < COMPONENTS; ++round)
	{
		if (!live[round])
			continue;
		const int linear = lane + round * 32;
		const int component = linear % COMPONENTS;
		int m1_exponent = m1_exponents[0];
		int root_exponent = root_exponents[0];
		#pragma unroll
		for (int k = 1; k < COMPONENTS; ++k)
			if (k == component)
			{
				m1_exponent = m1_exponents[k];
				root_exponent = root_exponents[k];
			}
		const float root_scaled = ADAM::e4m3::roundStochasticNonNegative(
			__fmul_rn(root[round], ADAM::e4m3::pow2(-root_exponent)),
			roundingUniform(step, stream + component, warp_first_gaussian + linear / COMPONENTS));
		const std::make_unsigned_t<STORAGE::AdamElementWord> word =
			ADAM::main_groups::quantize(moment1[round], m1_exponent, root_scaled);
		if (word != old_word[round])
			moments[(long long)warp_first_gaussian * COMPONENTS + linear] = word;
	}
	const uint2 next = make_uint2(
		ADAM::main_groups::packExponents(m1_exponents[0], m1_exponents[1], m1_exponents[2], m1_exponents[3]),
		ADAM::main_groups::packExponents(root_exponents[0], root_exponents[1], root_exponents[2], root_exponents[3]));
	if (lane == 0 && (next.x != record.x || next.y != record.y))
		ADAM::main_groups::storeGroupExponents(exponents, warp_first_gaussian, next);
}

constexpr int warpScratchFloats(const int components) { return 32 * components; }

template<int N>
__device__ __forceinline__ void stageWarpGradient(float* __restrict__ scratch, const int lane,
	const float (&gradient)[N])
{
	#pragma unroll
	for (int k = 0; k < N; ++k)
		scratch[lane * N + k] = gradient[k];
}

struct ScratchGradient
{
	const float* scratch;
	__device__ __forceinline__ float operator()(const int i) const { return scratch[i]; }
};

struct RegisterGradient
{
	float value;
	__device__ __forceinline__ float operator()(const int) const { return value; }
};

template<int COMPONENTS, bool SCALE_DAR = false, typename Gradient>
__device__ __forceinline__ void mainAdamStepWarpGaussians(const AdamStep& step, float* __restrict__ param,
	std::make_unsigned_t<STORAGE::AdamElementWord>* __restrict__ moments, STORAGE::AdamExponent* __restrict__ exponents,
	const int gaussian, const int gaussian_count,
	const Gradient& gradient, const unsigned int update_mask, const float step_size, const int stream,
	const float opacity_entropy, EmaResidual* tail_residual = nullptr)
{
	if (update_mask == 0u)
		return;
	const int lane = (int)(threadIdx.x & 31);
	const int warp_first_gaussian = gaussian - lane;
	const int elements = min(32, max(0, gaussian_count - warp_first_gaussian)) * COMPONENTS;
	const uint2 record = ADAM::main_groups::loadGroupExponents(exponents, warp_first_gaussian);
	bool live[COMPONENTS];
	bool update[COMPONENTS];
	AdamElement state[COMPONENTS];
	#pragma unroll
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int linear = lane + round * 32;
		live[round] = linear < elements;
		const int source_lane = live[round] ? linear / COMPONENTS : 0;
		update[round] = live[round] && ((update_mask >> source_lane) & 1u) != 0;
		state[round].word = 0;
		state[round].param = 0.0f;
		if (live[round])
		{
			const long long index = (long long)warp_first_gaussian * COMPONENTS + linear;
			state[round].word = moments[index];
			if (update[round])
				state[round].param = param[index];
		}
	}
	std::make_unsigned_t<STORAGE::AdamElementWord> old_word[COMPONENTS];
	float moment1[COMPONENTS];
	float root[COMPONENTS];
	#pragma unroll
	for (int round = 0; round < COMPONENTS; ++round)
	{
		const int linear = lane + round * 32;
		old_word[round] = state[round].word;
		ADAM::main_groups::dequantize(state[round].word, record, linear % COMPONENTS, moment1[round], root[round]);
		if (update[round])
		{
			const float g = gradient(linear);
			moment1[round] = __fmaf_rn(1.0f - step.beta1, g, __fmul_rn(moment1[round], step.beta1));
			const float moment2 = __fmul_rn(root[round], root[round]);
			root[round] = sqrtApprox(__fmaf_rn(1.0f - step.beta2, __fmul_rn(g, g), __fmul_rn(moment2, step.beta2)));
			const long long index = (long long)warp_first_gaussian * COMPONENTS + linear;
			const float next = adamStepParam<SCALE_DAR>(param, index, state[round], step_size, step,
				opacity_entropy, moment1[round], root[round]);
			if (tail_residual != nullptr)
				updateEma(tail_residual + index, next - state[round].param, step.ema_weight);
		}
	}
	adamQuantizeAndStore<COMPONENTS>(moments, exponents, warp_first_gaussian, record, live, old_word, moment1, root,
		stream, step.adam_step);
}

__device__ __forceinline__ void dcAdamStepGaussian(const AdamStep& step, const int idx, const int gaussian_count,
	const float (&gradients)[3], const bool update, const unsigned int update_mask)
{
	if (update_mask == 0u)
		return;
	unsigned int* const state = shStateRow(step.sh_state, 0, idx) + (threadIdx.x & 31);
	unsigned int* const exponent_address = shStateExponentWords(step.sh_exponents, idx);
	const unsigned int exponents = *exponent_address;
	float delta[3];
	const bool live = idx < gaussian_count;
	const unsigned int next_exponents = ADAM::e4m3::sharedSecondMomentStep(step.dc_param + idx * 3ll,
		state, live ? *state : 0u, exponents, gradients, live, update, step.beta1,
		step.beta2, ADAM::e4m3::meanSquareMomentWeight(step.beta2), step.eps, step.dc_step,
		step.inv_bias_correction2_sqrt, step.adam_step, idx, kAdamStreamDc, delta);
	if ((threadIdx.x & 31) == 0 && next_exponents != exponents)
		*exponent_address = next_exponents;
}
