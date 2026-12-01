#!/usr/bin/env bash
# ROCm smoke-test environment for an AMD RX 6800 XT (gfx1030, 16 GB) on Linux.
# This is a dedicated setup path for Don's card. It does not replace the
# in-repo AI Toolkit Manager, and it is not a GPU runtime test by itself.
#
# Pins match manager/spec.py: torch 2.13.0 / torchvision 0.28.0 /
# torchaudio 2.11.0 from https://download.pytorch.org/whl/rocm7.1
# (those exact versions were confirmed on that index).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv-rocm"
REQ_BASE="${REPO_ROOT}/requirements_base.txt"
REQ_TOP="${REPO_ROOT}/requirements.txt"
TORCH_INDEX="https://download.pytorch.org/whl/rocm7.1"
TORCH_VER="2.13.0"
VISION_VER="0.28.0"
AUDIO_VER="2.11.0"

# Consumer RX 6800 XT is gfx1030 — the same ISA as the officially listed
# Radeon PRO W6800 — but AMD's ROCm consumer GPU list does not include the
# 6800 XT. Setting HSA_OVERRIDE_GFX_VERSION=10.3.0 is a common workaround
# so the ROCm runtime accepts the device and uses gfx1030 kernels. Leave it
# set even if rocminfo already reports gfx1030; it is usually harmless.
export HSA_OVERRIDE_GFX_VERSION=10.3.0

step() {
    echo ""
    echo "============================================================"
    echo " $1"
    echo "============================================================"
}

step "1/6  Repo root and Python"
echo "Repo: ${REPO_ROOT}"
echo "Venv: ${VENV_DIR}"
echo "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION}"

if [[ ! -f "${REQ_BASE}" || ! -f "${REQ_TOP}" ]]; then
    echo "ERROR: Cannot find requirements files under ${REPO_ROOT}" >&2
    exit 1
fi

pick_python() {
    local cmd
    for cmd in python3.12 python3 python; do
        if command -v "${cmd}" >/dev/null 2>&1; then
            if "${cmd}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
                echo "${cmd}"
                return 0
            fi
        fi
    done
    return 1
}

PYTHON="$(pick_python || true)"
if [[ -z "${PYTHON}" ]]; then
    echo "ERROR: Need Python >= 3.10 (3.12 recommended; rocm7.1 wheels exist for cp310-cp315)." >&2
    exit 1
fi

PY_VER="$("${PYTHON}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Using ${PYTHON} (Python ${PY_VER})"
if [[ "${PY_VER}" != "3.12" ]]; then
    echo "NOTE: The AI Toolkit Manager recommends Python 3.12. Wheels for this"
    echo "Python may exist on the rocm7.1 index, but 3.12 is the best match for this repo."
fi

step "2/6  Create virtualenv at .venv-rocm"
if [[ ! -d "${VENV_DIR}" ]]; then
    "${PYTHON}" -m venv "${VENV_DIR}"
    echo "Created ${VENV_DIR}"
else
    echo "Reusing existing ${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
echo "Venv Python: $(python -c 'import sys; print(sys.executable, sys.version.split()[0])')"

# Persist the override for anyone who later sources .venv-rocm/bin/activate.
ACTIVATE="${VENV_DIR}/bin/activate"
if ! grep -q 'HSA_OVERRIDE_GFX_VERSION' "${ACTIVATE}"; then
    {
        echo ""
        echo "# RX 6800 XT (consumer gfx1030) ROCm workaround — see docs/ROCM_RX6800XT.md"
        echo "export HSA_OVERRIDE_GFX_VERSION=10.3.0"
    } >> "${ACTIVATE}"
    echo "Appended HSA_OVERRIDE_GFX_VERSION=10.3.0 to venv activate script"
fi

step "3/6  Upgrade pip and install ROCm PyTorch pins"
python -m pip install --upgrade pip
echo "Installing torch==${TORCH_VER} torchvision==${VISION_VER} torchaudio==${AUDIO_VER} from ${TORCH_INDEX}"
python -m pip install --no-cache-dir \
    "torch==${TORCH_VER}" \
    "torchvision==${VISION_VER}" \
    "torchaudio==${AUDIO_VER}" \
    --index-url "${TORCH_INDEX}"

# Pin the trio so later requirements cannot silently replace the ROCm build
# with a CPU/CUDA wheel from PyPI (same issue the manager guards against).
CONSTRAINTS="$(mktemp)"
FILTERED_REQ="$(mktemp)"
cleanup() { rm -f "${CONSTRAINTS}" "${FILTERED_REQ}"; }
trap cleanup EXIT
cat > "${CONSTRAINTS}" << CONSTRAINTS_EOF
torch==${TORCH_VER}+rocm7.1
torchvision==${VISION_VER}+rocm7.1
torchaudio==${AUDIO_VER}+rocm7.1
CONSTRAINTS_EOF
echo "Torch constraints:"
cat "${CONSTRAINTS}"
python -c 'import torch; print("Installed torch", torch.__version__, "hip", getattr(torch.version, "hip", None))'

step "4/6  Install repo requirements without a hard bitsandbytes failure"
# requirements.txt is "-r requirements_base.txt" plus scipy==1.12.0.
# bitsandbytes is a hard line in requirements_base.txt and often breaks or is
# useless on ROCm, so drop it here and try it as an optional step next.
python -c "
from pathlib import Path
base = Path(r'''${REQ_BASE}''').read_text().splitlines()
out = []
for line in base:
    stripped = line.strip()
    if stripped.startswith('bitsandbytes') and not stripped.startswith('#'):
        continue
    out.append(line)
for line in Path(r'''${REQ_TOP}''').read_text().splitlines():
    stripped = line.strip()
    if not stripped or stripped.startswith('#') or stripped.startswith('-r '):
        continue
    out.append(line)
Path(r'''${FILTERED_REQ}''').write_text('\n'.join(out) + '\n')
print('Wrote filtered requirements (%d lines), bitsandbytes removed' % len(out))
"

python -m pip install --no-cache-dir -r "${FILTERED_REQ}" -c "${CONSTRAINTS}"
echo "Requirements install finished (bitsandbytes excluded)."

step "5/6  Optional bitsandbytes (allowed to fail)"
set +e
python -m pip install --no-cache-dir bitsandbytes -c "${CONSTRAINTS}"
BNB_STATUS=$?
set -e
if [[ "${BNB_STATUS}" -eq 0 ]]; then
    echo "bitsandbytes installed. The official wheel is still often CUDA-oriented;"
    echo "import it in the smoke test before relying on adamw8bit."
else
    echo "bitsandbytes install failed (exit ${BNB_STATUS}). That is expected on many ROCm setups."
    echo "Use optimizer adamw8 or adamw, not adamw8bit."
fi

step "6/6  Next steps"
echo "Environment is ready at ${VENV_DIR}"
echo ""
echo "  source ${VENV_DIR}/bin/activate"
echo "  python ${SCRIPT_DIR}/smoke_test.py"
echo ""
echo "If the smoke test passes, you can try the tiny SDXL LoRA config"
echo "(edit the placeholder dataset path first):"
echo "  python run.py config/examples/rocm_16gb_smoke_test_sdxl_lora.yaml"
echo ""
echo "Full instructions: ${REPO_ROOT}/docs/ROCM_RX6800XT.md"
