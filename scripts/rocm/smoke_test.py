#!/usr/bin/env python3
"""ROCm GPU smoke test for an AMD RX 6800 XT (gfx1030, 16 GB) on Linux.

Run this inside the venv created by setup_rocm_6800xt.sh, on a machine that
actually has the AMD GPU. Exit code 0 means the GPU accepted a small matmul.
Import checks for optimum.quanto and bitsandbytes are reported but do not
fail the process by themselves.

This script does not train a model and does not download weights.
"""

from __future__ import annotations

import os
import sys
import traceback


def _line(title: str) -> None:
    print("")
    print("=" * 60)
    print(f" {title}")
    print("=" * 60)


def _try_import(modname: str) -> str:
    try:
        __import__(modname)
        return "OK"
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return f"FAIL ({type(exc).__name__}: {exc})"


def _matmul(device, dtype, label: str, size: int = 1024) -> tuple[bool, str]:
    import torch

    try:
        a = torch.randn(size, size, device=device, dtype=dtype)
        b = torch.randn(size, size, device=device, dtype=dtype)
        c = a @ b
        torch.cuda.synchronize()
        checksum = float(c.float().mean().cpu())
        return True, f"OK  mean={checksum:.6f}"
    except Exception as exc:  # noqa: BLE001
        return False, f"FAIL ({type(exc).__name__}: {exc})"


def main() -> int:
    print("AI Toolkit ROCm smoke test (RX 6800 XT / gfx1030)")
    print(f"HSA_OVERRIDE_GFX_VERSION={os.environ.get('HSA_OVERRIDE_GFX_VERSION', '<unset>')}")

    _line("PyTorch / HIP")
    try:
        import torch
    except Exception:
        print("FAIL: could not import torch")
        traceback.print_exc()
        print("\n--- PASTE BACK START ---")
        print("torch_import=FAIL")
        print("gpu_ok=FAIL")
        print("--- PASTE BACK END ---")
        return 1

    hip = getattr(torch.version, "hip", None)
    print(f"torch={torch.__version__}")
    print(f"hip={hip}")
    print(f"torch.version.cuda={getattr(torch.version, 'cuda', None)}")
    available = bool(torch.cuda.is_available())
    print(f"torch.cuda.is_available()={available}")

    device_name = None
    vram_gib = None
    gpu_ok = False
    fp32_msg = "SKIP"
    fp16_msg = "SKIP"
    bf16_msg = "SKIP"

    if not available:
        print("FAIL: no ROCm/HIP GPU visible to PyTorch (torch.cuda.is_available() is False).")
        print("Check the driver, that this user is in the render and video groups,")
        print("and that HSA_OVERRIDE_GFX_VERSION=10.3.0 is set. See docs/ROCM_RX6800XT.md.")
    else:
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        device_name = torch.cuda.get_device_name(0)
        vram_gib = props.total_memory / (1024 ** 3)
        print(f"device_name={device_name}")
        print(f"vram_bytes={props.total_memory}")
        print(f"vram_gib={vram_gib:.2f}")
        if hasattr(props, "gcnArchName"):
            print(f"gcnArchName={props.gcnArchName}")

        _line("Matmul")
        fp32_ok, fp32_msg = _matmul(device, torch.float32, "fp32")
        print(f"fp32  {fp32_msg}")
        fp16_ok, fp16_msg = _matmul(device, torch.float16, "fp16")
        print(f"fp16  {fp16_msg}")
        bf16_ok, bf16_msg = _matmul(device, torch.bfloat16, "bf16")
        print(f"bf16  {bf16_msg}")
        if not bf16_ok:
            print("NOTE: bf16 often fails or is slow on RDNA2 (gfx1030). Use fp16 for training.")
        # GPU is usable if the default-precision matmul worked. fp16 is expected
        # to work on this card; treat a fp32+fp16 failure as a GPU failure.
        gpu_ok = fp32_ok and fp16_ok
        if not gpu_ok:
            print("FAIL: GPU matmul did not succeed for fp32 and fp16.")

    _line("Optional imports")
    quanto_status = _try_import("optimum.quanto")
    bnb_status = _try_import("bitsandbytes")
    print(f"optimum.quanto  {quanto_status}")
    print(f"bitsandbytes    {bnb_status}")
    if bnb_status != "OK":
        print("NOTE: bitsandbytes is optional on ROCm. Use optimizer adamw8 or adamw, not adamw8bit.")

    print("")
    print("--- PASTE BACK START ---")
    print(f"torch={torch.__version__}")
    print(f"hip={hip}")
    print(f"hsa_override={os.environ.get('HSA_OVERRIDE_GFX_VERSION', '<unset>')}")
    print(f"cuda_available={available}")
    print(f"device_name={device_name}")
    print(f"vram_gib={None if vram_gib is None else round(vram_gib, 2)}")
    print(f"fp32={fp32_msg}")
    print(f"fp16={fp16_msg}")
    print(f"bf16={bf16_msg}")
    print(f"optimum.quanto={quanto_status}")
    print(f"bitsandbytes={bnb_status}")
    print(f"gpu_ok={'OK' if gpu_ok else 'FAIL'}")
    print("--- PASTE BACK END ---")

    return 0 if gpu_ok else 1


if __name__ == "__main__":
    sys.exit(main())
