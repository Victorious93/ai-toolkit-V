# CLAUDE.md — ai-toolkit-V

ai-toolkit-V is the Victorious Fleet fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit), a training toolkit for fine-tuning diffusion models (LoRA and full fine-tunes for SDXL, FLUX, Wan and others), with a web UI in `ui/` and an installer and checker in `manager/`.

## What the fork changes

Making it work on an **AMD RX 6800 XT (16 GB, gfx1030) with ROCm**. The living guide is [docs/ROCM_RX6800XT.md](docs/ROCM_RX6800XT.md); update it in the same PR as any ROCm change.

- PR #1: ROCm smoke-test kit, `scripts/rocm/setup_rocm_6800xt.sh` and `scripts/rocm/smoke_test.py`, plus a 20-step SDXL config.
- PR #2: `bitsandbytes` optional on ROCm (`manager/env.py`, `manager/spec.py`, `toolkit/optimizer.py`).
- PR #3: 16 GB example configs in `config/examples/rocm_16gb_*.yaml` (SDXL, FLUX.1-dev, Wan 2.1 1.3B).
- PR #4: AMD GPUs shown in `manager` detect and doctor and in the UI GPU monitor (`ui/src/server/rocmGpu.ts`).

## Rules for this fork

- Keep the CUDA path working exactly as upstream has it. ROCm changes must be conditional, never a new default for everyone.
- The ROCm torch pins must match `manager/spec.py` (index `rocm7.1`). Do not let a later pip step replace the ROCm torch with a CPU or CUDA wheel.
- In 16 GB configs use optimizer `adamw8` (the toolkit's own), not `adamw8bit`, which needs bitsandbytes.
- Never commit `.venv-rocm`, model weights, datasets or training output.
- Sync upstream with a plain merge of `ostris:main`, in its own commit or PR.

## Build and test

`.github/workflows/ci.yml` runs on every push and pull request to `main`. It is CPU-only and installs no PyTorch, CUDA or ROCm wheels:

- **Python checks**: `python -m py_compile` on `manager/`, `scripts/rocm/*.py` and `toolkit/optimizer.py`, `bash -n` on the ROCm setup script, YAML validation of `config/examples/rocm_16gb_*.yaml`, and `python -m unittest discover -s tests -v`. The tests in `tests/test_rocm_helpers.py` cover the bitsandbytes filtering, the ROCm optimizer fallback, the rocm-smi / rocminfo parsers and the `adamw8` setting in the 16 GB configs, using mocks and canned tool output.
- **UI build**: in `ui/`, `npm ci`, `npx prisma generate`, `npm run build` and `npx tsc --noEmit -p tsconfig.json`.

Before a PR, run the same commands locally. Passing CI does not mean anything ran on an AMD GPU.

## Where it stands

- Merged up to PR #4 on 2026-12-13; last upstream merge the same day.
- **None of it has run on an AMD GPU.** Everything was written on machines without one; the driver, the smoke test and every 16 GB config still need a first run on the RX 6800 XT.

*Victorious Framework*
