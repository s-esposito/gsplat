#include "scene.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include "rasterizer/rasterizer.h"
#include "common/formats.h"

namespace instantgs {
void bindScene(py::module_& m);
void bindRenderState(py::module_& raster);
void bindTrainingState(py::module_& raster);
void bindCameraUpload(py::module_& camera_upload);
void bindMetricImages(py::module_& image_ops, py::module_& device);
void bindModelParameters(py::module_& gaussian_model);
void bindTrainingStorage(py::module_& gaussian_model);
void bindRenderer(py::module_& m);  // gsplat: ../renderer
}

using namespace instantgs;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.add_object("SH_REST_VALUES", py::cast(kShRestValues));

  bindScene(m);
  auto camera_upload = m.def_submodule("camera_upload");
  auto image_ops = m.def_submodule("image_ops");
  auto device = m.def_submodule("device");
  auto gaussian_model = m.def_submodule("gaussian_model");
  bindModelParameters(gaussian_model);
  bindTrainingStorage(gaussian_model);
  device.def("reset_rasterizer_state", &CudaRasterizer::resetRasterizerState);
  bindCameraUpload(camera_upload);
  bindMetricImages(image_ops, device);
  bindRenderState(m);
  bindTrainingState(m);
  bindRenderer(m);
}
