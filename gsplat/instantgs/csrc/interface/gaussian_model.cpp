#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/TensorIndexing.h>
#include <ATen/TensorOperators.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/where.h>
#include <ATen/ops/ldexp.h>
#include "training/knn.h"
#include <ATen/ops/constant_pad_nd.h>
#include <algorithm>
#include <limits>
#include <pybind11/numpy.h>
#include "training/storage/storage.h"
#include "common/cuda.h"
#include "training/storage/storage_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace instantgs {

// SH values and exponents as records [blocks, rows, 32]; the last block reaches past the live Gaussians.
at::Tensor shRestRecords(const at::Tensor& sh_rest)
{
  const auto blocks = wholeExponentBlocks(sh_rest.size(0)) / kExponentBlockGaussians;
  return sh_rest.as_strided({blocks, kShRestRows, kExponentBlockGaussians},
      {kShRestRows * kExponentBlockGaussians, kExponentBlockGaussians, 1}, sh_rest.storage_offset());
}

// Each SH coefficient stores interleaved red and green values followed by a separate blue row.
std::pair<at::Tensor, at::Tensor> shRestViews(const at::Tensor& records)
{
  const auto coefficients = records.slice(1, 0, kShRestValues).unflatten(1, {kShRestCoefficients, kShChannels});
  const auto red_green = coefficients.slice(2, 0, 2).flatten(2).unflatten(2, {kExponentBlockGaussians, 2});
  return {red_green.permute({0, 2, 3, 1}), coefficients.select(2, 2).transpose(1, 2)};
}

// Exponents [blocks, channel, coefficient], the order of the PLY columns.
at::Tensor shRestExponents(const at::Tensor& records)
{
  return records.slice(1, kShRestValues).flatten(1).unflatten(1, {-1, kShExponentWordBytes})
      .slice(1, 0, kShRestCoefficients).slice(2, 0, kShChannels).transpose(1, 2);
}

// The smallest exponents [blocks, channel, coefficient] whose int8 codes reach the largest value of a block.
at::Tensor shRestBlockExponents(const at::Tensor& values)
{
  const auto bits = values.abs().amax({1}).view(at::kInt);
  const auto biased_exponent = bits.bitwise_right_shift(kFloatExponentShift);
  return at::where(bits.bitwise_and(kFloatMantissaMask).le(kShRestExponentMantissaCutoff),
      biased_exponent - (kFloatExponentBias + kShRestSmallMantissaShift),
      biased_exponent - (kFloatExponentBias + kShRestLargeMantissaShift))
      .clamp_min(ADAM::e4m3::kMinBlockExponent);
}

// PLY columns [Gaussians, 45] hold codes when the file has exponents, else values to quantize.
at::Tensor shRestFromPly(const at::Tensor& columns, const std::optional<at::Tensor>& stored_exponents)
{
  const auto gaussian_count = columns.size(0);
  const auto padded = wholeExponentBlocks(gaussian_count);
  const auto values = at::constant_pad_nd(columns, {0, 0, 0, padded - gaussian_count}, 0)
                          .view({-1, kExponentBlockGaussians, kShChannels, kShRestCoefficients});
  const auto exponents = stored_exponents ? stored_exponents->view({-1, kShChannels, kShRestCoefficients})
                                          : shRestBlockExponents(values);
  const auto codes = stored_exponents ? values : at::ldexp(values, -exponents.unsqueeze(1)).round();
  const auto sh_rest = at::zeros({padded, kShRestRows}, columns.options().dtype(at::kChar));
  const auto records = shRestRecords(sh_rest);
  const auto [red_green, blue] = shRestViews(records);
  red_green.copy_(codes.slice(2, 0, 2));
  blue.copy_(codes.select(2, 2));
  shRestExponents(records).copy_(exponents);
  return sh_rest.slice(0, 0, gaussian_count);
}

void writeShRestPly(const at::Tensor& records, const at::Tensor& columns)
{
  const auto [red_green, blue] = shRestViews(records);
  const auto output = columns.view({columns.size(0), kShChannels, kShRestCoefficients});
  output.slice(1, 0, 2).copy_(red_green.flatten(0, 1).slice(0, 0, columns.size(0)));
  output.select(1, 2).copy_(blue.flatten(0, 1).slice(0, 0, columns.size(0)));
}

std::pair<at::Tensor, at::Tensor> packModelPly(const GaussianParameters& parameters, int64_t vertex_width)
{
  const auto& [xyz, opacity, scaling, rotation, dc, rest] = parameters;
  const auto gaussian_count = xyz.size(0);
  auto vertex = at::empty({gaussian_count, vertex_width}, xyz.options().dtype(at::kByte));
  const auto records = shRestRecords(rest.detach());
  int64_t start = 0;
  auto append = [&](const at::Tensor& values) {
    auto bytes = values.detach().contiguous().view(at::kByte);
    vertex.slice(1, start, start + bytes.size(1)).copy_(bytes);
    start += bytes.size(1);
  };
  append(xyz);
  append(dc.flatten(1));
  writeShRestPly(records, vertex.slice(1, start, start + kShRestValues).view(at::kChar));
  start += kShRestValues;
  append(opacity);
  append(scaling);
  append(rotation);
  return {vertex.cpu(), shRestExponents(records).flatten(1).contiguous().cpu()};
}

using PlyColumns = std::pair<std::vector<int64_t>, at::ScalarType>;

std::vector<at::Tensor> unpackPlyProperties(const py::array& records, const std::vector<PlyColumns>& properties)
{
  const auto table = at::from_blob(const_cast<void*>(records.data()), {records.size(), records.itemsize()},
                                     at::TensorOptions().dtype(at::kByte)).cuda();
  std::vector<at::Tensor> values;
  values.reserve(properties.size());
  for (const auto& [columns, dtype] : properties) {
    auto index = at::tensor(columns, table.options().dtype(at::kLong));
    values.push_back(table.index({at::indexing::Slice(), index}).view(dtype));
  }
  return values;
}


static at::Tensor meanSquaredNeighborDistance(const at::Tensor& points)
{
  const int point_count = points.size(0);
  const auto xyz = points.contiguous();
  auto distances = at::empty({point_count}, xyz.options());
  at::Tensor scratch;
  const auto scratch_options = xyz.options().dtype(at::kByte);
  const auto allocate_scratch = [&](size_t bytes) {
    scratch = at::empty({static_cast<int64_t>(bytes)}, scratch_options);
    return static_cast<char*>(scratch.data_ptr());
  };
  SimpleKNN::knn(point_count, reinterpret_cast<const float3*>(xyz.data_ptr<float>()), distances.data_ptr<float>(),
                allocate_scratch, c10::cuda::getCurrentCUDAStream());
  return distances;
}

GaussianParameters pointCloudParameters(const at::Tensor& host_points, const at::Tensor& host_colors,
    double opacity, double sh_c0)
{
  const auto gaussian_count = host_points.size(0);
  if (gaussian_count < 4)
    throw py::value_error("point count must be at least 4, got " + std::to_string(gaussian_count));
  py::gil_scoped_release release;
  auto fused_point_cloud = host_points.cuda();
  auto colors = host_colors.cuda();
  const auto dist2 = meanSquaredNeighborDistance(fused_point_cloud);
  auto [dc, sh_rest, scales, rots, opacities] = STORAGE::CreateFromPcdCUDA(colors, dist2, 1e-7, opacity, sh_c0);
  return {fused_point_cloud, opacities, scales, rots, dc, sh_rest.slice(0, 0, gaussian_count).detach()};
}

GaussianParameters plyParameters(const at::Tensor& xyz, const at::Tensor& dc, const at::Tensor& rest,
    const at::Tensor& opacity, const at::Tensor& scaling, const at::Tensor& rotation,
    const std::optional<at::Tensor>& exponents)
{
  const auto parameter = [](const at::Tensor& tensor) { return tensor.detach().to(kParamDtype).contiguous(); };
  return {parameter(xyz), parameter(opacity), parameter(scaling), parameter(rotation),
          parameter(dc.reshape({-1, 1, 3})), shRestFromPly(rest, exponents).detach()};
}

GaussianParameters loadModelPly(const py::array& vertex, const std::vector<PlyColumns>& properties,
                                const std::optional<py::array>& records, const std::vector<int64_t>& offsets,
                                const std::string& path, const std::string& exponent_name)
{
  TORCH_CHECK(properties.size() == 6, "Gaussian property groups must be 6, got ", properties.size());
  std::optional<at::Tensor> exponents;
  if (records) {
    const int64_t blocks = wholeExponentBlocks(vertex.size()) / kExponentBlockGaussians;
    if (records->size() != blocks)
      throw py::value_error(c10::str(path, ": ", exponent_name, " count must be ", blocks, ", got ", records->size()));
    const auto* values = static_cast<const int8_t*>(records->data());
    int minimum = std::numeric_limits<int8_t>::max();
    for (const auto offset : offsets)
      TORCH_CHECK(offset >= 0 && offset < records->itemsize(), "exponent offset must be in [0, ", records->itemsize(),
                  "), got ", offset);
    for (int64_t block = 0; block < blocks; ++block) {
      for (const auto offset : offsets)
        minimum = std::min(minimum, static_cast<int>(values[offset]));
      values += records->itemsize();
    }
    if (minimum < ADAM::e4m3::kMinBlockExponent)
      throw py::value_error(c10::str(path, ": ", exponent_name, " values must be at least ",
                                     ADAM::e4m3::kMinBlockExponent, ", got ", minimum));
    exponents = unpackPlyProperties(*records, {{offsets, at::kChar}}).front();
  }
  auto columns = unpackPlyProperties(vertex, properties);
  return plyParameters(columns[0], columns[1], columns[2], columns[3], columns[4], columns[5], exponents);
}

at::Tensor features(const GaussianParameters& p, bool include_dc)
{
  const c10::cuda::CUDAGuard guard(p.xyz.device());
  const auto gaussian_count = p.xyz.size(0);
  auto out = at::empty({gaussian_count, kShRestCoefficients + int(include_dc), 3}, p.xyz.options());
  if (gaussian_count)
    STORAGE::readFeatures(p.sh_rest.data_ptr<int8_t>(),
        include_dc ? p.dc.data_ptr<float>() : nullptr, gaussian_count, out.data_ptr<float>(),
        c10::cuda::getCurrentCUDAStream());
  return out;
}

at::Tensor covariance(const GaussianParameters& p, float modifier)
{
  const c10::cuda::CUDAGuard guard(p.xyz.device());
  const auto gaussian_count = p.xyz.size(0);
  auto out = at::empty({gaussian_count, 6}, p.xyz.options());
  if (gaussian_count)
    STORAGE::readCovariance(p.scaling.data_ptr<float>(), p.rotation.data_ptr<float>(), modifier, gaussian_count,
        out.data_ptr<float>(), c10::cuda::getCurrentCUDAStream());
  return out;
}

void bindModelParameters(py::module_& gaussian_model)
{
  gaussian_model.def("pack_model_ply", &packModelPly);
  gaussian_model.def("load_model_ply", &loadModelPly);
  gaussian_model.def("features", &features, py::arg("parameters"), py::kw_only(), py::arg("include_dc"));
  gaussian_model.def("covariance", &covariance);
  gaussian_model.def("point_cloud_parameters", &pointCloudParameters, py::arg("points"), py::arg("colors"),
                py::kw_only(), py::arg("opacity"), py::arg("sh_c0"));
}

}
