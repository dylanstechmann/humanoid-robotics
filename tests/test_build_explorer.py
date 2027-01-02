"""Unit tests for scripts/build_explorer.py and deterministic docs/explorer/ artifacts."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_explorer  # noqa: E402


class BuildExplorerTests(unittest.TestCase):
    def test_committed_artifacts_match_deterministic_generator_byte_for_byte(self) -> None:
        run_a = build_explorer.build_all_artifacts(REPO_ROOT)
        run_b = build_explorer.build_all_artifacts(REPO_ROOT)
        self.assertEqual(run_a, run_b)

        out_dir = REPO_ROOT / "docs/explorer"
        for rel, expected in sorted(run_a.items()):
            path = out_dir / rel
            self.assertTrue(path.is_file(), f"missing committed artifact: docs/explorer/{rel}")
            self.assertFalse(path.is_symlink(), f"artifact must not be a symlink: {rel}")
            self.assertEqual(path.read_bytes(), expected, f"committed artifact drifted: {rel}")

        rc = build_explorer.main(["--root", str(REPO_ROOT), "--check"])
        self.assertEqual(rc, 0)

    def test_data_fidelity_zero_fabrication_and_sha256_provenance(self) -> None:
        data_bytes = (REPO_ROOT / "docs/explorer/explorer_data.json").read_bytes()
        data_text = data_bytes.decode("ascii")
        self.assertTrue(data_text.isascii())
        data = json.loads(data_text)

        self.assertEqual(data["schema"], build_explorer.SCHEMA_ID)
        bounds = data["boundaries"]
        self.assertIs(bounds["simulation_only"], True)
        self.assertIs(bounds["physical_operation_authorized"], False)
        self.assertIs(bounds["manufacturing_release"], False)
        self.assertIs(bounds["protective_functions_qualified"], False)
        self.assertIs(bounds["gates_unresolved"], True)
        self.assertEqual(len(bounds["unresolved_gate_ids"]), 15)

        # Verify exact parity with source JSON files
        archetypes_src = json.loads((REPO_ROOT / "robots/anthro-01/archetypes.json").read_text(encoding="utf-8"))
        self.assertEqual(data["fleet"]["anthro_01"]["archetypes"], archetypes_src)

        pocket_prof_src = json.loads((REPO_ROOT / "robots/pocket-pal/profile.json").read_text(encoding="utf-8"))
        self.assertEqual(data["fleet"]["pocket_pal"]["profile"], pocket_prof_src)

        pocket_ev_src = json.loads((REPO_ROOT / "robots/pocket-pal/subsystem-evidence.json").read_text(encoding="utf-8"))
        self.assertEqual(data["fleet"]["pocket_pal"]["subsystem_evidence"], pocket_ev_src)

        clips_src = json.loads((REPO_ROOT / "robots/anthro-01/showcase/motion-clips.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["motion_clips"]["clips"]), len(clips_src["clips"]))
        self.assertEqual(len(data["motion_clips"]["clips"]), 17)

        # All 14 policies + 14 parity fixtures (= 28 JSONs) accounted for
        self.assertEqual(len(data["policies"]), 14)
        smoke_rows = [p for p in data["policies"] if p["is_smoke_untrained"]]
        self.assertEqual(len(smoke_rows), 1)
        self.assertEqual(smoke_rows[0]["quality"], "smoke_untrained")

        # Off-world sweep parity against M36/M37/M38
        m36 = json.loads((REPO_ROOT / "experiments/offworld_manip_sweep_m36.json").read_text(encoding="utf-8"))
        m37 = json.loads((REPO_ROOT / "experiments/offworld_manip_sweep_m37.json").read_text(encoding="utf-8"))
        m38 = json.loads((REPO_ROOT / "experiments/offworld_manip_sweep_m38.json").read_text(encoding="utf-8"))
        runs = {(r["milestone"], r["slot"]): r for r in data["sweeps"]["offworld_runs"]}
        self.assertEqual(
            runs[("M36", "modular_plastic_assembly_mars")]["sweep_passed"],
            m36["slots"]["modular_plastic_assembly_mars"]["sweep_passed"],
        )
        self.assertEqual(
            runs[("M37", "modular_plastic_assembly_moon")]["sweep_passed"],
            m37["slots"]["modular_plastic_assembly_moon"]["sweep_passed"],
        )
        self.assertIs(runs[("M37", "modular_plastic_assembly_moon")]["gate1_passed"], False)
        self.assertEqual(
            runs[("M38", "sapling_planting_mars")]["sweep_passed"],
            m38["slots"]["sapling_planting_mars"]["sweep_passed"],
        )
        self.assertIs(runs[("M38", "sapling_planting_mars")]["gate1_passed"], True)

        # Verify every recorded SHA-256 matches actual file bytes on disk
        prov_files = data["provenance"]["files"]
        self.assertGreaterEqual(len(prov_files), 40)
        for entry in prov_files:
            src_path = REPO_ROOT / entry["path"]
            self.assertTrue(src_path.is_file(), entry["path"])
            raw = src_path.read_bytes()
            self.assertEqual(entry["size_bytes"], len(raw), entry["path"])
            self.assertEqual(entry["sha256"], hashlib.sha256(raw).hexdigest(), entry["path"])

    def test_html_security_csp_ascii_zero_cdn_and_embedded_json(self) -> None:
        html_bytes = (REPO_ROOT / "docs/explorer/index.html").read_bytes()
        html_text = html_bytes.decode("ascii")
        self.assertTrue(html_text.isascii())

        # Zero host-specific path leaks
        self.assertIsNone(
            re.search(r"/home/|/workspace/|/Users/|[A-Za-z]:\\Users\\|file://", html_text, re.I)
        )
        # Zero external script/stylesheet/CDN references
        self.assertIsNone(
            re.search(r"<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=|@import\s+url|//cdn\.", html_text, re.I)
        )
        # Verify CSP SHA-256 matches exact inline executable <script> body
        csp_m = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html_text)
        self.assertIsNotNone(csp_m)
        assert csp_m is not None
        csp = csp_m.group(1)
        for directive in ("default-src 'none'", "base-uri 'none'", "form-action 'none'"):
            self.assertIn(directive, csp)
        script_m = re.search(r"<script>(.*?)</script>", html_text, re.S)
        self.assertIsNotNone(script_m)
        assert script_m is not None
        expected_sha = base64.b64encode(
            hashlib.sha256(script_m.group(1).encode("ascii")).digest()
        ).decode("ascii")
        self.assertIn(f"script-src 'sha256-{expected_sha}'", csp)

        # Embedded JSON parses cleanly and matches standalone explorer_data.json
        data_m = re.search(
            r'<script id="explorer-data" type="application/json">\n(.*?)\n  </script>',
            html_text,
            re.S,
        )
        self.assertIsNotNone(data_m)
        assert data_m is not None
        embedded_obj = json.loads(data_m.group(1))
        standalone_obj = json.loads((REPO_ROOT / "docs/explorer/explorer_data.json").read_text(encoding="ascii"))
        self.assertEqual(embedded_obj, standalone_obj)

        # Editorial light/dark tokens + WAI-ARIA tablist + Motor Lab link present
        for token in (
            "#f6f4ee",
            "#0b0e14",
            'role="tablist"',
            'role="tab"',
            'role="tabpanel"',
            "https://dylanstechmann.github.io/living-settlement-sim/",
            "prefers-reduced-motion",
            "SIMULATION ONLY",
            "BG-001..015 UNRESOLVED",
        ):
            self.assertIn(token, html_text)

    def test_check_fails_closed_on_drift_and_out_dir_generation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hr-explorer-test-") as tmp:
            out_dir = Path(tmp) / "explorer"
            rc_build = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir)])
            self.assertEqual(rc_build, 0)
            rc_ok = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir), "--check"])
            self.assertEqual(rc_ok, 0)

            # Corrupt explorer_data.json and ensure --check fails closed with exit 1
            (out_dir / "explorer_data.json").write_text("{}\n", encoding="ascii")
            rc_drift = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir), "--check"])
            self.assertEqual(rc_drift, 1)

    def test_inline_js_syntax_and_mujoco_golden_fk_parity(self) -> None:
        if shutil.which("node") is None:
            self.skipTest("node is not installed")
        html_text = (REPO_ROOT / "docs/explorer/index.html").read_text(encoding="ascii")
        script_m = re.search(r"<script>(.*?)</script>", html_text, re.S)
        self.assertIsNotNone(script_m)
        assert script_m is not None
        js_code = script_m.group(1)

        with tempfile.TemporaryDirectory(prefix="hr-js-fk-") as tmp:
            js_path = Path(tmp) / "explorer.js"
            js_path.write_text(js_code, encoding="ascii")
            chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, chk.stderr)

            # Execute JS FK against every golden_fk sample in rig-manifest.json
            data_path = REPO_ROOT / "docs/explorer/explorer_data.json"
            harness = r"""
const fs = require("fs");
const data = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const rig = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const jsSrc = fs.readFileSync(process.argv[4], "utf8");
const fakeEl = () => {
  const node = {
    textContent: "", value: "", hidden: false, open: false, style: {}, children: [],
    setAttribute() {}, getAttribute() { return ""; },
    appendChild(c) { node.children.push(c); return c; },
    removeChild(c) { node.children = node.children.filter((x) => x !== c); },
    addEventListener() {}, getBoundingClientRect() { return { width: 640, height: 400 }; },
    getContext() { return null; },
    get firstChild() { return node.children[0] || null; },
  };
  return node;
};
const dataNode = Object.assign(fakeEl(), { textContent: JSON.stringify(data) });
global.window = {
  matchMedia: () => ({ matches: true }),
  requestAnimationFrame: () => {},
  addEventListener: () => {},
  devicePixelRatio: 1,
};
global.document = {
  documentElement: { setAttribute() {}, getAttribute() { return "light"; } },
  getElementById: (id) => (id === "explorer-data" ? dataNode : fakeEl()),
  querySelectorAll: () => [],
  createElement: fakeEl,
  createElementNS: fakeEl,
};
global.localStorage = { getItem: () => null, setItem: () => {} };
eval(jsSrc);
let maxErr = 0;
for (const sample of rig.golden_fk) {
  const fk = global.window.__HUMANOID_EXPLORER__.computeFK(sample.qpos);
  for (let i = 0; i < sample.body_xpos.length; i++) {
    for (let c = 0; c < 3; c++) {
      const err = Math.abs(fk.xpos[i][c] - sample.body_xpos[i][c]);
      if (err > maxErr) maxErr = err;
    }
  }
}
console.log(JSON.stringify({ samples: rig.golden_fk.length, maxErr }));
"""
            h_path = Path(tmp) / "fk_parity.js"
            h_path.write_text(harness, encoding="ascii")
            proc = subprocess.run(
                ["node", str(h_path), str(data_path), str(REPO_ROOT / "robots/anthro-01/model/rig-manifest.json"), str(js_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(proc.stdout)
            self.assertGreaterEqual(res["samples"], 9)
            self.assertLess(res["maxErr"], 1e-4, f"JS FK diverged from MuJoCo golden_fk: {res}")


if __name__ == "__main__":
    unittest.main()
