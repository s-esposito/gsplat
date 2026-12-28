#pragma once
#include <ATen/core/Tensor.h>

namespace instantgs {
at::Tensor quantizeImageBytesInPlace(at::Tensor image);
const at::Tensor& byteImageDivisor(c10::Device device);
at::Tensor byteImageToNormalized(const at::Tensor& image, const at::Tensor& divisor);

}
