"""CPU-only unit tests for the fork's ROCm helpers.

These tests never need a GPU, ROCm, PyTorch or bitsandbytes. torch and the
toolkit's Adam8bit are replaced with small stand-ins, and the rocm-smi /
rocminfo parsers are fed canned text. Run from the repo root:

    python -m unittest discover -s tests -v
"""

import glob
import importlib
import os
import sys
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from manager import detect, env, spec  # noqa: E402


def _detection(backend, **extra):
    d = {
        "os": "linux",
        "arch": "x86_64",
        "python": "3.12.0",
        "nvidia": None,
        "rocm": None,
        "backend": backend,
    }
    d.update(extra)
    return d


class BitsandbytesFilteringTest(unittest.TestCase):
    def test_rocm_spec_skips_bitsandbytes(self):
        s = spec.build_spec(_detection("rocm"))
        self.assertEqual(s.backend, "rocm7.1")
        self.assertIn("bitsandbytes", s.skip_requirements)
        self.assertIn("bitsandbytes", s.optional_packages)
        self.assertTrue(s.torch_index.endswith("rocm7.1"))

    def test_cuda_spec_does_not_skip_anything(self):
        s = spec.build_spec(
            _detection("cuda", nvidia={"driver": "580.0", "cuda_version": "13.0", "gpus": []})
        )
        self.assertEqual(s.skip_requirements, [])
        self.assertEqual(env._requirements_install_path(s), s.requirements_path())

    def test_cpu_spec_does_not_skip_anything(self):
        s = spec.build_spec(_detection("cpu"), allow_cpu=True)
        self.assertEqual(s.skip_requirements, [])

    def test_requirement_name_parsing(self):
        cases = {
            "bitsandbytes": "bitsandbytes",
            "BitsAndBytes==0.45.0": "bitsandbytes",
            "bitsandbytes>=0.43 ; python_version >= '3.9'": "bitsandbytes",
            "some_pkg[extra]==1.0": "some-pkg",
            "# bitsandbytes": None,
            "-r requirements_base.txt": None,
            "": None,
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(env._requirement_name(line), expected)

    def test_rocm_filtered_requirements_drop_bitsandbytes(self):
        s = spec.build_spec(_detection("rocm"))
        text = env.filtered_requirements_text(s)
        lines = text.splitlines()
        active = [l for l in lines if l.strip() and not l.strip().startswith("#")]
        names = {env._requirement_name(l) for l in active}
        self.assertNotIn("bitsandbytes", names)
        self.assertTrue(
            any(l.startswith("# skipped on rocm7.1: bitsandbytes") for l in lines),
            "expected a comment marking the skipped bitsandbytes line",
        )
        # -r includes are flattened, so the included file's other packages stay.
        self.assertFalse(any(l.strip().startswith("-r ") for l in lines))
        self.assertIn("scipy", names)

    def test_filtered_copy_is_written_for_rocm(self):
        s = spec.build_spec(_detection("rocm"))
        path = env._requirements_install_path(s)
        try:
            self.assertNotEqual(path, s.requirements_path())
            with open(path) as f:
                body = f.read()
            self.assertIn("# skipped on rocm7.1: bitsandbytes", body)
        finally:
            os.remove(path)


ROCM_SMI_JSON = """{
  "card0": {
    "Card series": "AMD Radeon RX 6800 XT",
    "Card model": "0x73bf",
    "GFX Version": "gfx1030",
    "VRAM Total Memory (B)": "17163091968",
    "VRAM Total Used Memory (B)": "1000000000"
  }
}"""

ROCMINFO = """
ROCk module version 6.x is loaded
=====================
HSA System Attributes
=====================
Runtime Version:         1.x
*******
Agent 1
*******
  Name:                    AMD Ryzen 5 5500
  Marketing Name:          AMD Ryzen 5 5500
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1030
  Marketing Name:          AMD Radeon RX 6800 XT
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1030:sramecc-:xnack-
  Marketing Name:          AMD Radeon RX 6800 XT
  Device Type:             GPU
"""


class RocmParserTest(unittest.TestCase):
    def test_parse_rocm_smi_json(self):
        gpus = detect._parse_rocm_smi_json(ROCM_SMI_JSON)
        self.assertEqual(len(gpus), 1)
        g = gpus[0]
        self.assertEqual(g["index"], 0)
        self.assertEqual(g["name"], "AMD Radeon RX 6800 XT")
        self.assertEqual(g["gfx"], "gfx1030")
        self.assertEqual(g["memory_bytes"], 17163091968)
        self.assertEqual(g["memory"], "16368 MiB")

    def test_parse_rocm_smi_orders_cards_numerically(self):
        text = '{"card10": {"Card series": "B"}, "card2": {"Card series": "A"}, "system": {"x": 1}}'
        gpus = detect._parse_rocm_smi_json(text)
        self.assertEqual([g["index"] for g in gpus], [2, 10])
        self.assertEqual([g["name"] for g in gpus], ["A", "B"])

    def test_parse_rocm_smi_bad_input(self):
        self.assertEqual(detect._parse_rocm_smi_json("not json"), [])
        self.assertEqual(detect._parse_rocm_smi_json("[1, 2]"), [])
        gpus = detect._parse_rocm_smi_json('{"card0": {"Card series": "X", "VRAM Total Memory (B)": "N/A"}}')
        self.assertIsNone(gpus[0]["memory"])

    def test_parse_rocminfo_keeps_only_gpus(self):
        gpus = detect._parse_rocminfo(ROCMINFO)
        self.assertEqual(len(gpus), 2)
        for g in gpus:
            self.assertEqual(g["name"], "AMD Radeon RX 6800 XT")
            self.assertEqual(g["gfx"], "gfx1030")

    def test_parse_rocminfo_empty(self):
        self.assertEqual(detect._parse_rocminfo(""), [])


class _FakeAdam8bit:
    def __init__(self, params, lr=None, eps=None, decouple=False, **kwargs):
        self.params = params
        self.lr = lr
        self.decouple = decouple
        self.kwargs = kwargs


def _load_optimizer(hip):
    """Import toolkit.optimizer against a fake torch whose version.hip is hip."""
    # toolkit/__init__.py imports huggingface_hub, which CI does not install.
    if "huggingface_hub" not in sys.modules:
        try:
            importlib.import_module("huggingface_hub")
        except ImportError:
            hub = types.ModuleType("huggingface_hub")
            hub_utils = types.ModuleType("huggingface_hub.utils")
            hub_tqdm = types.ModuleType("huggingface_hub.utils.tqdm")
            hub_tqdm.is_tqdm_disabled = True
            hub.utils = hub_utils
            hub_utils.tqdm = hub_tqdm
            sys.modules["huggingface_hub"] = hub
            sys.modules["huggingface_hub.utils"] = hub_utils
            sys.modules["huggingface_hub.utils.tqdm"] = hub_tqdm
    torch = types.ModuleType("torch")
    torch.version = types.SimpleNamespace(hip=hip)
    sys.modules["torch"] = torch
    adam = types.ModuleType("toolkit.optimizers.adam8bit")
    adam.Adam8bit = _FakeAdam8bit
    sys.modules["toolkit.optimizers.adam8bit"] = adam
    sys.modules.pop("toolkit.optimizer", None)
    return importlib.import_module("toolkit.optimizer")


class OptimizerFallbackTest(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: sys.modules.get(k)
            for k in ("torch", "bitsandbytes", "toolkit.optimizer", "toolkit.optimizers.adam8bit")
        }
        # Make sure bitsandbytes cannot be imported, whatever is installed.
        sys.modules["bitsandbytes"] = None

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_is_rocm_build(self):
        self.assertTrue(_load_optimizer("7.1.0")._is_rocm_build())
        self.assertFalse(_load_optimizer(None)._is_rocm_build())

    def test_rocm_adamw8bit_falls_back_to_adamw8(self):
        opt = _load_optimizer("7.1.0")
        result = opt.get_optimizer(["p"], optimizer_type="adamw8bit", learning_rate=1e-4)
        self.assertIsInstance(result, _FakeAdam8bit)
        self.assertTrue(result.decouple)
        self.assertEqual(result.lr, 1e-4)

    def test_rocm_adam8bit_falls_back_to_adam8(self):
        opt = _load_optimizer("7.1.0")
        result = opt.get_optimizer(["p"], optimizer_type="adam8bit", learning_rate=1e-4)
        self.assertIsInstance(result, _FakeAdam8bit)
        self.assertFalse(result.decouple)

    def test_rocm_other_8bit_optimizer_raises_import_error(self):
        opt = _load_optimizer("7.1.0")
        with self.assertRaises(ImportError):
            opt.get_optimizer(["p"], optimizer_type="lion8bit")

    def test_cuda_adamw8bit_still_raises_when_bitsandbytes_missing(self):
        opt = _load_optimizer(None)
        with self.assertRaises(ImportError):
            opt.get_optimizer(["p"], optimizer_type="adamw8bit")

    def test_bitsandbytes_used_when_available(self):
        calls = []

        class AdamW8bit:
            def __init__(self, params, lr=None, eps=None, **kwargs):
                calls.append(("AdamW8bit", lr))

        bnb = types.ModuleType("bitsandbytes")
        bnb.optim = types.SimpleNamespace(AdamW8bit=AdamW8bit)
        sys.modules["bitsandbytes"] = bnb
        opt = _load_optimizer("7.1.0")
        result = opt.get_optimizer(["p"], optimizer_type="adamw8bit", learning_rate=2e-4)
        self.assertIsInstance(result, AdamW8bit)
        self.assertEqual(calls, [("AdamW8bit", 2e-4)])

    def test_adamw8_does_not_touch_bitsandbytes(self):
        opt = _load_optimizer(None)
        result = opt.get_optimizer(["p"], optimizer_type="adamw8")
        self.assertIsInstance(result, _FakeAdam8bit)
        self.assertTrue(result.decouple)


class RocmConfigTest(unittest.TestCase):
    def test_rocm_16gb_configs_use_adamw8(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed")
        files = sorted(glob.glob(os.path.join(REPO_ROOT, "config", "examples", "rocm_16gb_*.yaml")))
        self.assertGreaterEqual(len(files), 4)
        for path in files:
            with self.subTest(config=os.path.basename(path)):
                with open(path) as f:
                    cfg = yaml.safe_load(f)
                for process in cfg["config"]["process"]:
                    self.assertEqual(process["train"]["optimizer"], "adamw8")


if __name__ == "__main__":
    unittest.main()
