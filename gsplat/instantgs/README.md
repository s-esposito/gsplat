# InstantGS

The training engine of [InstantGS](https://github.com/jonggul2/InstantGS) (Jongyoon Kim and Jungdam Won, Apache 2.0,
see `LICENSE`), at revision e2a14b9.

- `csrc/`: its `instantgs/` folder, without its Python package file, image loader and early CUDA context. The only change
  is in `interface/ext.cpp`: two lines that add our renderer to the module.
- `schedule.py`: its `arguments/schedule.py`, unmodified.
- `__init__.py`: ours. `Trainer` runs its training step by step on given Gaussians, cameras and images, `train()` all of
  it.
- `render.py` and `renderer/`: ours. `Renderer` draws a batch of views with its rasterizer and returns gradients of the
  Gaussians for any loss, and on request the screen-space ones for density control. `renderer/gradients.cu` replaces
  the kernel that joins the end of the backward pass with Adam. Unlike it, its gradients include how the pixel filter
  reduces the opacity of small Gaussians, as gsplat's do.
- `loss.py` and `renderer/l1_ssim.cu`: ours. The usual L1 + SSIM loss (11x11 window) and its gradient in one pass.

It is built only on request, and needs a GPU of compute capability 8.0 or newer:

    BUILD_INSTANTGS=1 pip install --no-build-isolation -e .
