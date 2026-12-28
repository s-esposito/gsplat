#include "scene.h"
#include "image.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/_upsample_bilinear2d_aa.h>
#include <ATen/ops/linalg_inv.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

namespace instantgs {

constexpr int kCameraViewValues = 4 * 4;
constexpr int kCameraCenterValues = 3;
constexpr int kCameraRotationValues = 3 * 3;
std::array<int64_t, 3> cameraTransformRegionSizes(int64_t count)
{
  return {kCameraViewValues * count, kCameraCenterValues * count, kCameraRotationValues * count};
}

std::string shapeText(const py::array& array)
{
  return py::str(array.attr("shape"));
}

at::Tensor packCameraTransforms(const py::array_t<double>& rotations, const py::array_t<double>& translations)
{
  if (rotations.ndim() != 3 || rotations.shape(1) != 3 || rotations.shape(2) != 3)
    throw py::value_error("rotations shape must be (N, 3, 3), got " + shapeText(rotations));
  if (translations.ndim() != 2 || translations.shape(0) != rotations.shape(0) || translations.shape(1) != 3)
    throw py::value_error("translations shape must be (" + std::to_string(rotations.shape(0)) + ", 3), got "
                          + shapeText(translations));
  const auto R = rotations.unchecked<3>();
  const auto T = translations.unchecked<2>();
  const auto count = R.shape(0);
  py::gil_scoped_release release;
  const auto [view_size, center_size, rotation_size] = cameraTransformRegionSizes(count);
  auto packed = at::empty({view_size + center_size + rotation_size}, at::TensorOptions().dtype(at::kFloat));
  auto world_to_camera = at::empty_strided({count, 4, 4}, {kCameraViewValues, 1, 4}, at::kDouble);
  auto pose = world_to_camera.accessor<double, 3>();
  for (py::ssize_t i = 0; i < count; ++i) {
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col)
        pose[i][row][col] = R(i, col, row);
      pose[i][row][3] = T(i, row);
    }
    for (int col = 0; col < 4; ++col)
      pose[i][3][col] = col == 3 ? 1.0 : 0.0;
  }
  // Match the reference round trip through camera-to-world and its rounding before casting to float32.
  const auto matrices = at::linalg_inv(at::linalg_inv(world_to_camera));
  const auto transform = matrices.accessor<double, 3>();
  auto* view = packed.data_ptr<float>();
  auto* position = view + view_size;
  auto* rotation = position + center_size;
  for (py::ssize_t i = 0; i < count; ++i) {
    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 4; ++col)
        *view++ = static_cast<float>(transform[i][col][row]);
    for (int row = 0; row < 3; ++row) {
      const double second = R(i, row, 1) * T(i, 1);
      const double center = 0.0 + std::fma(R(i, row, 2), T(i, 2), std::fma(R(i, row, 0), T(i, 0), second));
      *position++ = static_cast<float>(-center);
      for (int col = 0; col < 3; ++col)
        *rotation++ = static_cast<float>(transform[i][row][col]);
    }
  }
  return packed;
}

std::pair<StackedCameraTransforms, py::list> uploadCameraTransforms(
    const py::array_t<double>& rotations, const py::array_t<double>& translations)
{
  const auto packed = packCameraTransforms(rotations, translations);
  const auto count = rotations.shape(0);
  const auto fields = packed.to(at::kCUDA).split_with_sizes(cameraTransformRegionSizes(count));
  const auto matrices = fields[0].reshape({count, 4, 4});
  const auto centers = fields[1].reshape({count, 3});
  const auto views = matrices.unbind();
  const auto positions = centers.unbind();
  const auto axes = fields[2].reshape({count, 3, 3}).unbind();
  py::list rows(views.size());
  for (size_t row = 0; row < views.size(); ++row)
    rows[row] = py::make_tuple(views[row], positions[row], axes[row]);
  return std::make_pair(StackedCameraTransforms(matrices, centers), std::move(rows));
}

using StackedCameraImage = std::tuple<at::Tensor, at::Tensor, int64_t>;

std::vector<StackedCameraImage> uploadCameraImages(const std::vector<at::Tensor>& images)
{
  std::map<std::array<int64_t, 3>, size_t> groups;
  std::vector<std::vector<size_t>> indices;
  for (size_t camera_index = 0; camera_index < images.size(); ++camera_index) {
    const auto& image = images[camera_index];
    const auto [group, fresh] = groups.try_emplace({image.size(0), image.size(1), image.size(2)}, indices.size());
    if (fresh)
      indices.emplace_back();
    indices[group->second].push_back(camera_index);
  }

  std::vector<StackedCameraImage> stacked(images.size());
  for (const auto& members : indices) {
    const auto& first = images[members.front()];
    auto image_stack = at::empty({static_cast<int64_t>(members.size()), first.size(0), first.size(1), first.size(2)},
                                   first.options().device(at::kCUDA));
    for (int64_t image_index = 0; image_index < static_cast<int64_t>(members.size()); ++image_index) {
      const auto camera_index = members[image_index];
      auto view = image_stack.select(0, image_index);
      view.copy_(images[camera_index], true);
      stacked[camera_index] = {image_stack, std::move(view), image_index};
    }
  }
  return stacked;
}

at::Tensor downscaleImageStack(const at::Tensor& image_stack, int64_t height, int64_t width)
{
  const auto& divisor = byteImageDivisor(image_stack.device());
  auto output = at::empty({image_stack.size(0), image_stack.size(1), height, width}, image_stack.options());
  constexpr int64_t chunk_size = 4;
  for (int64_t start = 0; start < image_stack.size(0); start += chunk_size) {
    const auto stop = std::min(start + chunk_size, image_stack.size(0));
    auto normalized = byteImageToNormalized(image_stack.slice(0, start, stop), divisor);
    auto low = at::_upsample_bilinear2d_aa(normalized, {height, width}, false);
    output.slice(0, start, stop).copy_(quantizeImageBytesInPlace(low));
  }
  return output;
}

std::vector<std::vector<StackedCameraImage>> downscaleCameraImages(
    const std::vector<ImageStackIndex>& cameras, const std::vector<double>& scales)
{
  struct ImageStack {
    at::Tensor images;
    std::vector<int64_t> camera_indices;
  };
  std::unordered_map<c10::TensorImpl*, size_t> groups;
  std::vector<ImageStack> image_stacks;
  int64_t camera_index = 0;
  for (const auto& [image_stack, image_index] : cameras) {
    const auto [group, fresh] = groups.try_emplace(image_stack.unsafeGetTensorImpl(), image_stacks.size());
    if (fresh)
      image_stacks.push_back({image_stack, std::vector<int64_t>(image_stack.size(0))});
    image_stacks[group->second].camera_indices[image_index] = camera_index++;
  }
  std::vector<std::vector<StackedCameraImage>> images_per_scale;
  images_per_scale.reserve(scales.size());
  py::gil_scoped_release release;
  for (auto scale : scales) {
    const auto low_size = [scale](int64_t size) {
      return static_cast<int64_t>(std::max(1.0, std::nearbyint(size / scale)));
    };
    auto& stacked = images_per_scale.emplace_back(cameras.size());
    for (const auto& [images, indices] : image_stacks) {
      auto low = downscaleImageStack(images, low_size(images.size(2)), low_size(images.size(3)));
      for (int64_t image_index = 0; image_index < static_cast<int64_t>(indices.size()); ++image_index)
        stacked[indices[image_index]] = {low, low.select(0, image_index), image_index};
    }
  }
  return images_per_scale;
}

void bindScene(py::module_& raster)
{
  py::class_<Camera>(raster, "Camera")
    .def(py::init([](int64_t uid, int height, int width, const at::Tensor& view, const at::Tensor& center,
                     at::Tensor rotation, float tx, float ty, at::Tensor image_stack, int64_t image_index,
                     at::Tensor target) {
      return Camera{uid, height, width, view.contiguous(), center.contiguous(), std::move(rotation),
                    tx, ty, ImageStackIndex{std::move(image_stack), image_index}, std::move(target)};
    }))
    .def_readonly("uid", &Camera::uid)
    .def_readonly("world_view_transform", &Camera::world_view_transform)
    .def_readonly("camera_center", &Camera::camera_center)
    .def_readonly("view_rotation", &Camera::view_rotation)
    .def_readonly("tanfovx", &Camera::tanfovx)
    .def_readonly("tanfovy", &Camera::tanfovy)
    .def_property_readonly("image_stack", [](const Camera& camera) { return camera.image_stack_index.first; })
    .def_property_readonly("image_index", [](const Camera& camera) { return camera.image_stack_index.second; })
    .def_readonly("original_image", &Camera::target);
  py::class_<GaussianParameters>(raster, "GaussianParameters")
    .def_readonly("xyz", &GaussianParameters::xyz)
    .def_readonly("opacity", &GaussianParameters::opacity)
    .def_readonly("scaling", &GaussianParameters::scaling)
    .def_readonly("rotation", &GaussianParameters::rotation)
    .def_readonly("dc", &GaussianParameters::dc);
}

void bindCameraUpload(py::module_& camera_upload)
{
  camera_upload.def("upload_camera_transforms", &uploadCameraTransforms);
  camera_upload.def("upload_camera_images", &uploadCameraImages, py::call_guard<py::gil_scoped_release>());
  camera_upload.def("downscale_camera_images", &downscaleCameraImages);
}

}
