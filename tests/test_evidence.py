from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = REPO_ROOT / "evidence"
GENERATOR_PATH = REPO_ROOT / "tools" / "generate_figures.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("packed_moe_generate_figures", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load evidence generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = _load_generator()


class EvidenceTests(unittest.TestCase):
    def test_observations_validate_and_recalculate(self) -> None:
        metrics = generator.validate_evidence()
        self.assertEqual(metrics["qwen3_max_speedup"], 38.0)
        self.assertAlmostEqual(metrics["diffusiongemma_max_ab_speedup"], 43.40114046292044)
        self.assertEqual(metrics["qwen3_max_scratch_mib_saved"], 3842.0)
        self.assertEqual(metrics["qwen3_oracle_packed_lower_percent"], 4.96)
        self.assertEqual(metrics["diffusiongemma_campaign_tokens"], 7_999_488.0)

    def test_generated_artifacts_are_current(self) -> None:
        result = subprocess.run(
            [sys.executable, str(GENERATOR_PATH), "--check"],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_figures_are_accessible_svg(self) -> None:
        expected = {
            "memory-footprint.svg": "PackedMoE model tensor footprints",
            "qwen3-speedup.svg": "Qwen3 same-W4 packed backward speedup",
            "oracle-accuracy.svg": "PackedMoE strict FP32 oracle comparison",
        }
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        for filename, title in expected.items():
            root = ET.parse(EVIDENCE_ROOT / "figures" / filename).getroot()
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            self.assertEqual(root.attrib.get("role"), "img")
            self.assertEqual(root.find("svg:title", namespace).text, title)
            description = root.find("svg:desc", namespace)
            self.assertIsNotNone(description)
            self.assertGreater(len(description.text or ""), 40)

    def test_public_manifest_has_pinned_provenance(self) -> None:
        manifest = json.loads((EVIDENCE_ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["models"]), 3)
        self.assertTrue(all(len(model["revision"]) == 40 for model in manifest["models"]))
        self.assertGreaterEqual(len(manifest["source_receipts"]), 9)
        self.assertTrue(all(len(receipt["sha256"]) == 64 for receipt in manifest["source_receipts"]))

    def test_sha256_inventory(self) -> None:
        lines = (EVIDENCE_ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 11)
        for line in lines:
            digest, relative = line.split("  ", 1)
            path = EVIDENCE_ROOT / relative
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_evidence_has_no_machine_or_private_paths(self) -> None:
        forbidden = (
            "/" + "home" + "/",
            "think" + "-" + "tank",
            "tail" + "scale",
            "private" + "_" + "eval",
            "private" + "-" + "eval",
        )
        for path in EVIDENCE_ROOT.rglob("*"):
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8").lower()
            for needle in forbidden:
                self.assertNotIn(needle, text, f"{needle!r} leaked in {path}")


if __name__ == "__main__":
    unittest.main()
