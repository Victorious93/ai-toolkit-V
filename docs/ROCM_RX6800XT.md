# ROCm smoke test for AMD RX 6800 XT (gfx1030, 16 GB)

This is a first-run kit for Linux + an AMD Radeon RX 6800 XT (16 GB, gfx1030, RDNA2). It checks that the toolkit's pinned ROCm PyTorch build can see the GPU, then offers a tiny SDXL LoRA config so a short training job can be attempted.

It is not a quality training recipe, and it does not replace the in-repo AI Toolkit Manager. Official example configs in this repo are written for 24 GB and up, usually on NVIDIA CUDA. The manager already has an experimental `rocm7.1` path, but it still installs `bitsandbytes` as a hard requirement and does not set the consumer-card workaround below.

These steps were prepared on a machine **without** an AMD GPU. Driver, ROCm, and training results can only be confirmed on your PC.

## Prerequisites

- A 64-bit Linux install (Ubuntu 22.04 or 24.04 is the usual choice for ROCm).
- An AMD RX 6800 XT with current ROCm-capable AMDGPU / ROCm drivers installed from AMD's documentation for your distribution. This kit does not install the kernel driver or the ROCm system packages.
- Your user in the `render` and `video` groups, then a fresh login (or reboot) so the groups apply:

      sudo usermod -aG render,video "$USER"

- `git` and Python 3.10 or newer. **Python 3.12 is recommended** (this is what the manager uses). The `rocm7.1` index has wheels for CPython 3.10 through 3.15, including 3.12.
- A working network connection to install wheels and, later, to download `stabilityai/stable-diffusion-xl-base-1.0` from Hugging Face if you run the SDXL config.
- Disk space for the venv, PyTorch, and (if you train) the SDXL weights.

Confirm the driver stack before you install Python packages:

    rocminfo | grep -E 'Marketing Name|Name: +gfx|Device Type'
    rocm-smi

You want to see the 6800 XT and an architecture of `gfx1030`. If `rocminfo` or `rocm-smi` fails, fix the driver and group membership first.

## Exact versions this kit installs

These pins match `manager/spec.py` and were checked on the PyTorch wheel index:

- Index: `https://download.pytorch.org/whl/rocm7.1`
- `torch==2.13.0+rocm7.1`
- `torchvision==0.28.0+rocm7.1`
- `torchaudio==2.11.0+rocm7.1`

The setup script then installs the repo `requirements.txt` / `requirements_base.txt` stack **without** making `bitsandbytes` a hard failure, and it constrains pip so later packages cannot silently replace the ROCm torch build with a CPU or CUDA wheel.

## Run steps

From a clone of this repository (this branch, or a tree that includes these files):

    cd /path/to/ai-toolkit-V
    chmod +x scripts/rocm/setup_rocm_6800xt.sh
    ./scripts/rocm/setup_rocm_6800xt.sh

    source .venv-rocm/bin/activate
    python scripts/rocm/smoke_test.py

The setup script exports `HSA_OVERRIDE_GFX_VERSION=10.3.0` and also appends that export to `.venv-rocm/bin/activate`, so later activated shells keep the override.

If the smoke test prints `gpu_ok=OK`, you can try the tiny SDXL LoRA job. First point `folder_path` in `config/examples/rocm_16gb_smoke_test_sdxl_lora.yaml` at a small folder of images with matching `.txt` captions (for example `cat.jpg` and `cat.txt`). A handful of images is enough for 20 steps.

    python run.py config/examples/rocm_16gb_smoke_test_sdxl_lora.yaml

That job uses 20 steps, 512-pixel resolution, batch size 1, gradient checkpointing, `low_vram: true`, `fp16`, and optimizer `adamw8` (the toolkit's own 8-bit AdamW, **not** `adamw8bit`, which needs bitsandbytes). Sampling is disabled. It will still download SDXL on the first run.

The venv lives at `.venv-rocm` and is gitignored. Do not commit it.

## 16 GB example configs (untested on AMD)

These are starting points for a 16 GB card such as the RX 6800 XT. **None of them has been run on an AMD GPU yet.** They use optimizer `adamw8` (the toolkit's own 8-bit AdamW), so they do not need bitsandbytes. Edit `folder_path` before running.

| Config | Model | Notes |
| --- | --- | --- |
| [`config/examples/rocm_16gb_smoke_test_sdxl_lora.yaml`](../config/examples/rocm_16gb_smoke_test_sdxl_lora.yaml) | SDXL | 20-step wiring check, 512 px, sampling disabled |
| [`config/examples/rocm_16gb_sdxl_lora.yaml`](../config/examples/rocm_16gb_sdxl_lora.yaml) | SDXL | 1500 steps, 1024 px, fp16, `low_vram`, gradient checkpointing |
| [`config/examples/rocm_16gb_flux_lora.yaml`](../config/examples/rocm_16gb_flux_lora.yaml) | FLUX.1-dev | `quantize` + `low_vram` + gradient checkpointing, 512/768 px |
| [`config/examples/rocm_16gb_wan21_1_3b_lora.yaml`](../config/examples/rocm_16gb_wan21_1_3b_lora.yaml) | Wan 2.1 T2V 1.3B | `quantize` + `quantize_te` + `low_vram`, 480 px, 17 sample frames |

Run one like this:

    python run.py config/examples/rocm_16gb_sdxl_lora.yaml

Start with SDXL. If a run runs out of VRAM, lower the resolution or the sample size first, and include the error text when you report back.

## Expected output

A successful smoke test should look roughly like this (names and numbers will differ):

    AI Toolkit ROCm smoke test (RX 6800 XT / gfx1030)
    HSA_OVERRIDE_GFX_VERSION=10.3.0

    ============================================================
     PyTorch / HIP
    ============================================================
    torch=2.13.0+rocm7.1
    hip=7.1.x...
    torch.cuda.is_available()=True
    device_name=...6800 XT... or similar
    vram_gib=16.00   (often slightly under 16)

    ============================================================
     Matmul
    ============================================================
    fp32  OK  mean=...
    fp16  OK  mean=...
    bf16  OK  mean=...    # or FAIL; that is common on RDNA2

    ============================================================
     Optional imports
    ============================================================
    optimum.quanto  OK    # or FAIL
    bitsandbytes    OK    # or FAIL (often FAIL on ROCm)

    --- PASTE BACK START ---
    ...
    gpu_ok=OK
    --- PASTE BACK END ---

The process exits `0` only when `torch.cuda.is_available()` is true and both the fp32 and fp16 matmuls succeed. A bf16 failure or a bitsandbytes / quanto import failure does not fail the script by itself.

The SDXL run, if it gets that far, should complete 20 steps and write under `output/rocm_16gb_smoke_test_sdxl_lora/` without starting sample images.

## Troubleshooting

### HSA override

The setup script sets `HSA_OVERRIDE_GFX_VERSION=10.3.0`. The RX 6800 XT is gfx1030, the same ISA as the officially listed Radeon PRO W6800, but AMD's ROCm **consumer** GPU list does not include the 6800 XT. The override is a common workaround so the runtime accepts the device and uses gfx1030 kernels. If the GPU is already detected as gfx1030, leaving the variable set is usually harmless. If you have problems, try the smoke test once with it set and once after `unset HSA_OVERRIDE_GFX_VERSION`, and include both results when you report back.

### gfx1030 is not officially listed for consumer cards

ROCm documentation for recent releases lists gfx1030 workstation cards (PRO W6800 / V620) more clearly than the consumer RX 6800 XT. Official support, kernel coverage, and performance can lag what NVIDIA users see. A missing kernel or an architecture mismatch often shows up as `torch.cuda.is_available() == False`, a HIP error during the first matmul, or a crash inside a custom kernel later in training.

### bitsandbytes

`bitsandbytes` is a hard dependency in `requirements_base.txt`. Official wheels are aimed at NVIDIA CUDA. The setup script installs everything else first, then tries `bitsandbytes` and continues if that step fails. Official toolkit examples use `optimizer: adamw8bit`, which imports bitsandbytes. The smoke-test SDXL config uses `adamw8` instead (implemented in `toolkit/optimizers/adam8bit.py`). If you copy a 24 GB example, change `adamw8bit` to `adamw8` or `adamw`.

### flash-attn and NATTEN

The manager and the NVIDIA Docker image install prebuilt **CUDA** flash-attn and NATTEN wheels. There are no ROCm prebuilt wheels in this repo's manager spec. The ROCm notes in `manager/spec.py` already say those wheels are unavailable. This kit does not install them. Training should fall back to PyTorch native attention. Some models or configs that expect flash-attn may be slower or may error.

### The UI GPU monitor only talks to nvidia-smi

`ui/src/app/api/gpu/route.ts` uses `nvidia-smi` (and a Mac `system_profiler` fallback). On a 6800 XT the UI will likely report that nvidia-smi is missing even when ROCm training works. Use `rocm-smi` in a terminal, or the smoke test, to read VRAM and utilization. `manager doctor` also only runs `torch.cuda.is_available()` on the CUDA backend path; on ROCm it currently prints "AMD ROCm (experimental)" without that check.

The AMD GPU visibility change on this fork adds an AMD `rocm-smi` fallback for the UI GPU monitor and makes `manager detect` / `manager doctor` report the AMD GPU name, VRAM, and gfx arch, with a ROCm `torch.cuda.is_available()` check in doctor. See the pull requests on Victorious93/ai-toolkit-V.

### fp16 vs bf16

RDNA2 often has weak or missing bfloat16 support. The smoke test tries fp32, fp16, and bf16 and reports each result. The SDXL example uses `fp16`. If fp16 matmul fails, stop and send the paste-back block before trying to train.

### The manager vs this script

`python -m manager install` on a machine with ROCm (and no NVIDIA card) should pick backend `rocm7.1` and the same torch pins. It will still try to install `bitsandbytes` as a required package and will not set `HSA_OVERRIDE_GFX_VERSION`. Prefer this script for the first 6800 XT bring-up. You can try the manager later once the smoke test passes.

### Torch got replaced by a CPU build

If `torch.__version__` has no `+rocm7.1` tag, or `torch.cuda.is_available()` is False after a successful-looking install, a later pip command probably overwrote the ROCm wheel. Delete `.venv-rocm` and rerun the setup script. The script writes a constraints file to prevent that.

### Hugging Face or dataset errors when training

The YAML still has a placeholder dataset path (`/path/to/images/folder`). Replace it. The first SDXL run needs a Hugging Face download (and possibly a token if the repo requires one). That is separate from the GPU smoke test.

## What to paste back

Please send the entire block between `--- PASTE BACK START ---` and `--- PASTE BACK END ---` from `python scripts/rocm/smoke_test.py`, plus:

- The output of `rocminfo | grep -E 'Marketing Name|Name: +gfx|Device Type'`
- `rocm-smi` (or a note if the command is missing)
- Your distribution and Python version (`cat /etc/os-release | head -n 5` and `python --version`)
- Whether you used `HSA_OVERRIDE_GFX_VERSION=10.3.0`
- If you ran the SDXL config: did it start, did it finish 20 steps, and the exact error text if it failed

Do not send access tokens, Hugging Face keys, or any other secrets.
