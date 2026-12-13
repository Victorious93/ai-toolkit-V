"""Hardware / platform detection. Stdlib only, safe to run anywhere."""

import os
import platform
import re
import subprocess

from .util import which, IS_WINDOWS, IS_MAC, IS_LINUX


def _run_quiet(cmd):
    try:
        out = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15
        )
        if out.returncode != 0:
            return None
        return out.stdout.decode("utf-8", errors="replace")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def detect_nvidia():
    """Returns dict with gpus + driver info, or None if no working nvidia-smi."""
    smi = which("nvidia-smi")
    if not smi:
        return None
    fields = "name,memory.total,driver_version,compute_cap"
    csv = _run_quiet([smi, "--query-gpu=" + fields, "--format=csv,noheader"])
    if not csv:
        # older drivers don't know the compute_cap field
        csv = _run_quiet(
            [
                smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ]
        )
    if not csv:
        return None
    gpus = []
    driver = None
    for line in csv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpu = {"name": parts[0], "memory": parts[1]}
            if len(parts) >= 4:
                gpu["compute_cap"] = parts[3]
            gpus.append(gpu)
            driver = parts[2]
    if not gpus:
        return None
    # Max CUDA version the driver supports only appears in the banner output.
    # Windows/WDDM labels it "CUDA UMD Version:" on recent drivers, Linux just
    # "CUDA Version:" — without the optional word we silently fall through to
    # the "driver present but version unknown, assume current" path and can
    # hand an old driver cu130 wheels it cannot run.
    banner = _run_quiet([smi]) or ""
    m = re.search(r"CUDA(?:\s+[A-Z]+)?\s+Version:\s*([0-9]+\.[0-9]+)", banner)
    cuda_version = m.group(1) if m else None
    return {"gpus": gpus, "driver": driver, "cuda_version": cuda_version}


def _rocm_tool(name):
    """Find a ROCm tool on PATH or in the default /opt/rocm locations."""
    found = which(name)
    if found:
        return found
    for candidate in (
        os.path.join("/opt/rocm/bin", name),
        os.path.join("/opt/rocm/libexec/rocm_smi", name),
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _card_index(key):
    m = re.search(r"(\d+)$", key)
    return int(m.group(1)) if m else 0


def _pick(card, *needles):
    """First value whose key contains all needles (case-insensitive)."""
    for key, value in card.items():
        low = key.lower()
        if all(n in low for n in needles):
            return value
    return None


def _parse_rocm_smi_json(text):
    """Parse `rocm-smi --showproductname --showmeminfo vram --json`.

    Returns a list of {index, name, memory, memory_bytes, gfx}. Key names
    differ slightly between rocm-smi versions, so keys are matched loosely.
    """
    import json

    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    gpus = []
    for key in sorted(data, key=_card_index):
        card = data[key]
        if not key.lower().startswith("card") or not isinstance(card, dict):
            continue
        name = (
            _pick(card, "card series")
            or _pick(card, "card model")
            or _pick(card, "device name")
            or "AMD GPU"
        )
        gfx = _pick(card, "gfx version") or _pick(card, "gfx")
        total = _pick(card, "vram total memory")
        mem_bytes = None
        try:
            mem_bytes = int(str(total).strip()) if total is not None else None
        except ValueError:
            mem_bytes = None
        gpu = {
            "index": _card_index(key),
            "name": str(name).strip(),
            "memory": ("%d MiB" % (mem_bytes // (1024 * 1024))) if mem_bytes else None,
            "memory_bytes": mem_bytes,
            "gfx": str(gfx).strip() if gfx else None,
        }
        gpus.append(gpu)
    return gpus


def _parse_rocminfo(text):
    """Parse GPU agents from rocminfo: returns [{name, gfx}]."""
    gpus = []
    for block in re.split(r"\*{3,}\s*\n\s*Agent\s+\d+", text):
        name_m = re.search(r"^\s*Name:\s*(\S+)", block, re.MULTILINE)
        type_m = re.search(r"^\s*Device Type:\s*(\S+)", block, re.MULTILINE)
        if not name_m or not type_m or type_m.group(1).upper() != "GPU":
            continue
        marketing = re.search(r"^\s*Marketing Name:\s*(.+)$", block, re.MULTILINE)
        gfx = name_m.group(1).strip()
        # gfx names can carry feature suffixes like gfx1030:sramecc-
        gfx = gfx.split(":")[0]
        gpus.append(
            {
                "name": marketing.group(1).strip() if marketing else gfx,
                "gfx": gfx if gfx.startswith("gfx") else None,
            }
        )
    return gpus


def detect_rocm():
    """Returns dict if an AMD ROCm stack is present, else None.

    Each GPU entry carries name, memory (MiB string, like nvidia-smi),
    memory_bytes and gfx (e.g. gfx1030) when the tools report them.
    """
    if not IS_LINUX:
        return None
    smi = _rocm_tool("rocm-smi")
    rocminfo = _rocm_tool("rocminfo")
    if not smi and not rocminfo and not os.path.isdir("/opt/rocm"):
        return None

    gpus = []
    if smi:
        out = _run_quiet([smi, "--showproductname", "--showmeminfo", "vram", "--json"])
        if out:
            gpus = _parse_rocm_smi_json(out)
        if not gpus:
            # older rocm-smi without --json: names only
            out = _run_quiet([smi, "--showproductname"])
            if out:
                for i, m in enumerate(re.finditer(r"Card [Ss]eries:\s*(.+)", out)):
                    gpus.append(
                        {
                            "index": i,
                            "name": m.group(1).strip(),
                            "memory": None,
                            "memory_bytes": None,
                            "gfx": None,
                        }
                    )

    if rocminfo and (not gpus or any(g.get("gfx") is None for g in gpus)):
        agents = _parse_rocminfo(_run_quiet([rocminfo]) or "")
        if not gpus:
            for i, a in enumerate(agents):
                gpus.append(
                    {
                        "index": i,
                        "name": a["name"],
                        "memory": None,
                        "memory_bytes": None,
                        "gfx": a["gfx"],
                    }
                )
        else:
            for g, a in zip(gpus, agents):
                if g.get("gfx") is None:
                    g["gfx"] = a["gfx"]
    return {"gpus": gpus}


def detect():
    """Full platform detection. Returns a plain dict (json-serializable)."""
    system = platform.system()  # Linux / Darwin / Windows
    arch = platform.machine().lower()  # x86_64 / amd64 / arm64 / aarch64
    if arch == "amd64":
        arch = "x86_64"
    if arch == "arm64" and not IS_MAC:
        arch = "aarch64"

    result = {
        "os": {"Linux": "linux", "Darwin": "mac", "Windows": "windows"}.get(
            system, system.lower()
        ),
        "arch": arch,
        "python": platform.python_version(),
        "nvidia": None,
        "rocm": None,
        "backend": "cpu",
    }

    nvidia = detect_nvidia()
    if nvidia:
        result["nvidia"] = nvidia
        result["backend"] = "cuda"
    else:
        rocm = detect_rocm()
        if rocm:
            result["rocm"] = rocm
            result["backend"] = "rocm"

    if IS_MAC:
        result["backend"] = "mps" if arch == "arm64" else "cpu"
    return result
