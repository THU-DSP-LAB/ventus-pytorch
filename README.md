# ventus-pytorch

`ventus-pytorch` is a Ventus-enabled PyTorch fork for running small-model inference on the Ventus software stack. This repository includes the PyTorch-side integration, Ventus kernel assets, and a minimal QEMU runtime image for reproducible execution.

## Release Artifacts

Do not commit the runtime image into git. Publish it through GitHub Releases instead.

Recommended release assets:

- `ventus-runtime/ventus-runtime.qcow2`
- `ventus-runtime/Makefile`

Users should download the runtime image from GitHub Releases, and place it at:

```bash
ventus-runtime/ventus-runtime.qcow2
```

so that `make qemu` can find it directly.

The qcow2 image is prepared as a minimal runtime VM. On boot it:

- logs in automatically on the serial console as `root`
- enters `/opt/ventus`
- sources `./env.sh`

## Runtime Requirements

For stable execution, allocate at least:

- `10` CPU cores
- `8G` memory

`rtlsim` was built from a Verilator configuration using `8` threads, so undersized CPU allocation is not recommended.

The provided `Makefile` defaults are higher than the minimum.

## Run The VM

From `ventus-runtime/`:

```bash
make qemu
```

Or specify resources explicitly:

```bash
make qemu VM_CPUS=10 VM_MEMORY=8G
```

After boot, the shell is already in `/opt/ventus` with `env.sh` loaded.

## Run GPT-2

Inside the VM:

```bash
export VENTUS_BACKEND=spike
python models/gpt2/run_generate.py
```

This runs the GPT-2 inference path against the packaged runtime environment.

For a minimal text-generation example:

```bash
python models/gpt2/run_generate.py
```

Example result:

```text
PROMPT Hello, my name is
TEXT Hello, my name is John.
```

Reference runtime:

- `spike`: about `2m24s`
- `rtlsim`: about `6h42m`
