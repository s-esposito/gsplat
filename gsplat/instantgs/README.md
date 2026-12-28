# InstantGS

The training engine of [InstantGS](https://github.com/jonggul2/InstantGS) (Jongyoon Kim and Jungdam Won, Apache 2.0,
see `LICENSE`), at revision e2a14b9.

- `csrc/`: its `instantgs/` folder, unmodified, without its Python package file, image loader and early CUDA context.
- `schedule.py`: its `arguments/schedule.py`, unmodified.
- `__init__.py`: ours. `train()` runs its whole training loop on given Gaussians, cameras and images.

It is built only on request, and needs a GPU of compute capability 8.0 or newer:

    BUILD_INSTANTGS=1 pip install --no-build-isolation -e .
