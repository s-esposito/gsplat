#include "image.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/scalar_tensor.h>
#include "common/formats.h"
#include <ATen/ops/conv2d.h>
#include <cuda_runtime_api.h>
#include <map>
#include <mutex>
#include <c10/cuda/CUDAException.h>

namespace instantgs {

const at::Tensor& byteImageDivisor(c10::Device device)
{
  static std::mutex mutex;
  static std::map<c10::DeviceIndex, at::Tensor> divisors;
  const std::lock_guard lock(mutex);
  auto& divisor = divisors[device.index()];
  if (!divisor.defined())  // The copy completes before it returns, so any stream can read the value.
    divisor = at::scalar_tensor(static_cast<float>(kImageByteMax), at::kFloat).to(device);
  return divisor;
}

at::Tensor byteImageToNormalized(const at::Tensor& image, const at::Tensor& divisor)
{
  return image.to(at::kFloat).div_(divisor);
}

at::Tensor quantizeImageBytesInPlace(at::Tensor image)
{
  return image.clamp_(0.0, 1.0).mul_(kImageByteMax).add_(kImageRoundingOffset).to(at::kByte);
}

void bindMetricImages(py::module_& image_ops, py::module_& device)
{
  image_ops.def("metric_image_pair", [](const at::Tensor& image, const at::Tensor& target) {
    const auto normalized = [](const at::Tensor& bytes) {
      static const auto cpu_divisor = at::scalar_tensor(static_cast<float>(kImageByteMax), at::kFloat);
      return byteImageToNormalized(bytes, bytes.is_cuda() ? byteImageDivisor(bytes.device()) : cpu_divisor);
    };
    auto color = image.scalar_type() == at::kHalf
        ? image.to(at::kFloat).clamp_(0.0, 1.0) : normalized(image);
    color = color.unsqueeze(0);
    auto gt = normalized(target).unsqueeze(0);
    return std::make_pair(std::move(color), std::move(gt));
  });
  image_ops.def("png_pixels", [](const at::Tensor& image) {
    auto bytes = image.scalar_type() == at::kHalf ? quantizeImageBytesInPlace(image.to(at::kFloat)) : image;
    return bytes.permute({1, 2, 0}).contiguous().cpu();
  });
  device.def("prewarm_cudnn", [] {
    const auto options = at::TensorOptions().device(at::kCUDA);
    const std::array<int64_t, 2> unit{1, 1};
    auto image = at::zeros({1, 3, 64, 64}, options);
    auto filters = at::zeros({64, 3, 3, 3}, options);
    at::conv2d(image, filters, c10::nullopt, unit, at::IntArrayRef(unit), unit, 1);
    C10_CUDA_CHECK(cudaDeviceSynchronize());
  }, py::call_guard<py::gil_scoped_release>());
}

}
