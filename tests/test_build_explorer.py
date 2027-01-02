"""Unit tests for scripts/build_explorer.py and deterministic docs/explorer/ artifacts."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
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


def _extract_embedded_data(html_text: str) -> dict:
    data_m = re.search(
        r'<script id="explorer-data" type="application/json">\n(.*?)\n  </script>',
        html_text,
        re.S,
    )
    if data_m is None:
        raise AssertionError("Missing embedded #explorer-data JSON script tag")
    return json.loads(data_m.group(1))


class BuildExplorerTests(unittest.TestCase):
    def test_committed_artifacts_match_deterministic_generator_byte_for_byte(self) -> None:
        run_a = build_explorer.build_all_artifacts(REPO_ROOT)
        run_b = build_explorer.build_all_artifacts(REPO_ROOT)
        self.assertEqual(run_a, run_b)
        self.assertEqual(sorted(run_a.keys()), [".nojekyll", "index.html"])

        out_dir = REPO_ROOT / "docs/explorer"
        for rel, expected in sorted(run_a.items()):
            path = out_dir / rel
            self.assertTrue(path.is_file(), f"missing committed artifact: docs/explorer/{rel}")
            self.assertFalse(path.is_symlink(), f"artifact must not be a symlink: {rel}")
            self.assertEqual(path.read_bytes(), expected, f"committed artifact drifted: {rel}")

        # Dead standalone JSON and procedural ICO files must remain absent
        self.assertFalse((out_dir / "explorer_data.json").exists())
        self.assertFalse((out_dir / "favicon.ico").exists())

        rc = build_explorer.main(["--root", str(REPO_ROOT), "--check"])
        self.assertEqual(rc, 0)

    def test_data_fidelity_zero_fabrication_and_sha256_provenance(self) -> None:
        html_text = (REPO_ROOT / "docs/explorer/index.html").read_text(encoding="ascii")
        self.assertTrue(html_text.isascii())
        data = _extract_embedded_data(html_text)

        self.assertEqual(data["schema"], build_explorer.SCHEMA_ID)
        # Unused top-level wrapper keys must not inflate embedded JSON payload
        for dead_key in ("benchmark_harnesses", "boundaries", "links"):
            self.assertNotIn(dead_key, data)

        # Real source-file safety boundaries remain intact across both robots
        for robot_key in ("anthro_01", "pocket_pal"):
            bounds = data["fleet"][robot_key]["subsystem_evidence"]["boundaries"]
            self.assertIs(bounds["simulation_only"], True)
            self.assertIs(bounds["physical_operation_authorized"], False)
            self.assertIs(bounds["manufacturing_release"], False)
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

    def test_safe_embedded_json_uses_valid_rfc8259_unicode_escapes(self) -> None:
        tricky = {"comment": "<!-- break -->", "closing": "</script>&>"}
        encoded = build_explorer._safe_embedded_json(tricky)
        for forbidden in ("<", ">", "&", "<!--", "</", "<\\!"):
            self.assertNotIn(forbidden, encoded)
        self.assertIn("\\u003c", encoded)
        self.assertIn("\\u003e", encoded)
        self.assertIn("\\u0026", encoded)
        self.assertEqual(json.loads(encoded), tricky)

    def test_html_security_csp_ascii_zero_cdn_and_a11y_landmarks(self) -> None:
        html_bytes = (REPO_ROOT / "docs/explorer/index.html").read_bytes()
        html_text = html_bytes.decode("ascii")
        self.assertTrue(html_text.isascii())

        # Zero host-specific path leaks
        self.assertIsNone(
            re.search(r"/home/|/workspace/|/Users/|[A-Za-z]:\\Users\\|file://", html_text, re.I)
        )
        # Zero external script/stylesheet/CDN references (allow only inline SVG data: favicon)
        self.assertIsNone(
            re.search(
                r"<script\b[^>]*\bsrc=|<link\b[^>]*\bhref=(?![\"']data:image/svg\+xml,)|<link\b[^>]*\brel=[\"']stylesheet|@import\s+url|//cdn\.",
                html_text,
                re.I,
            )
        )
        self.assertIn('<link rel="icon" href="data:image/svg+xml,', html_text)

        # Verify CSP SHA-256 matches exact inline <style> and executable <script> bodies
        csp_m = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html_text)
        self.assertIsNotNone(csp_m)
        assert csp_m is not None
        csp = csp_m.group(1)
        for directive in ("default-src 'none'", "img-src 'self' data:", "base-uri 'none'", "form-action 'none'"):
            self.assertIn(directive, csp)
        self.assertNotIn("'unsafe-inline'", csp)

        style_m = re.search(r"<style>(.*?)</style>", html_text, re.S)
        self.assertIsNotNone(style_m)
        assert style_m is not None
        expected_style_sha = base64.b64encode(
            hashlib.sha256(style_m.group(1).encode("ascii")).digest()
        ).decode("ascii")
        self.assertIn(f"style-src 'sha256-{expected_style_sha}'", csp)

        script_m = re.search(r"<script>(.*?)</script>", html_text, re.S)
        self.assertIsNotNone(script_m)
        assert script_m is not None
        expected_sha = base64.b64encode(
            hashlib.sha256(script_m.group(1).encode("ascii")).digest()
        ).decode("ascii")
        self.assertIn(f"script-src 'sha256-{expected_sha}'", csp)

        # Embedded JSON parses cleanly and matches build_explorer_data
        embedded_obj = _extract_embedded_data(html_text)
        self.assertEqual(embedded_obj, build_explorer.build_explorer_data(REPO_ROOT))

        # Landmark/a11y invariants: no role="tablist" on <nav>, no aria-pressed on play/theme
        self.assertIsNone(re.search(r"<nav\b[^>]*role=[\"']tablist[\"']", html_text))
        self.assertIsNone(re.search(r"id=[\"']btn-play[\"'][^>]*aria-pressed=", html_text))
        self.assertIsNone(re.search(r"id=[\"']theme-toggle[\"'][^>]*aria-pressed=", html_text))

        # Editorial light/dark tokens, WAI-ARIA tablist, canvas a11y, hub & repo links
        for token in (
            "#f6f4ee",
            "#0b0e14",
            '<div class="tablist" role="tablist"',
            'role="tab"',
            'role="tabpanel"',
            '<canvas id="motion-canvas" role="img"',
            'aria-valuetext="',
            'tabindex="0" role="region"',
            "https://dylanstechmann.github.io/living-settlement-sim/",
            "https://dylanstechmann.github.io/dylanstechmann/",
            "https://github.com/dylanstechmann/humanoid-robotics",
            "prefers-reduced-motion",
            "SIMULATION ONLY",
            "BG-001..015 UNRESOLVED",
        ):
            self.assertIn(token, html_text)

    def test_check_fails_closed_on_drift_and_prints_rebuild_command(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hr-explorer-test-") as tmp:
            out_dir = Path(tmp) / "explorer"
            rc_build = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir)])
            self.assertEqual(rc_build, 0)
            rc_ok = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir), "--check"])
            self.assertEqual(rc_ok, 0)

            # Corrupt index.html and ensure --check fails closed and prints rebuild command
            (out_dir / "index.html").write_text("<html>drifted</html>\n", encoding="ascii")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_drift = build_explorer.main(["--root", str(REPO_ROOT), "--out-dir", str(out_dir), "--check"])
            self.assertEqual(rc_drift, 1)
            self.assertIn("python3 -B scripts/build_explorer.py", err_buf.getvalue())

    def test_inline_js_syntax_csv_safety_and_mujoco_golden_fk_parity(self) -> None:
        if shutil.which("node") is None:
            require_node = (
                os.environ.get("CI", "").lower() in ("1", "true", "yes")
                or os.environ.get("REQUIRE_NODE_PARITY", "").lower() in ("1", "true", "yes")
            )
            if require_node:
                self.fail("node is required for JS syntax and FK parity tests when CI=true or REQUIRE_NODE_PARITY=1")
            self.skipTest("node is not installed")

        html_text = (REPO_ROOT / "docs/explorer/index.html").read_text(encoding="ascii")
        embedded_data = _extract_embedded_data(html_text)
        script_m = re.search(r"<script>(.*?)</script>", html_text, re.S)
        self.assertIsNotNone(script_m)
        assert script_m is not None
        js_code = script_m.group(1)

        with tempfile.TemporaryDirectory(prefix="hr-js-fk-") as tmp:
            js_path = Path(tmp) / "explorer.js"
            js_path.write_text(js_code, encoding="ascii")
            chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, chk.stderr)

            data_path = Path(tmp) / "embedded_data.json"
            data_path.write_text(json.dumps(embedded_data), encoding="ascii")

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
  requestAnimationFrame: () => 1,
  cancelAnimationFrame: () => {},
  addEventListener: () => {},
  devicePixelRatio: 1,
};
global.document = {
  hidden: false,
  documentElement: { setAttribute() {}, getAttribute() { return "light"; } },
  getElementById: (id) => (id === "explorer-data" ? dataNode : fakeEl()),
  querySelectorAll: () => [],
  createElement: fakeEl,
  createElementNS: fakeEl,
  addEventListener: () => {},
};
global.localStorage = { getItem: () => null, setItem: () => {} };
eval(jsSrc);
const api = global.window.__HUMANOID_EXPLORER__;

// 1. Verify MuJoCo golden_fk position + quaternion parity with strict NaN/length checks
let maxPosErr = 0;
let maxQuatErr = 0;
for (const sample of rig.golden_fk) {
  const fk = api.computeFK(sample.qpos);
  if (!Array.isArray(fk.xpos) || fk.xpos.length !== sample.body_xpos.length) {
    throw new Error(`xpos length mismatch for ${sample.name}: ${fk.xpos && fk.xpos.length} vs ${sample.body_xpos.length}`);
  }
  if (!Array.isArray(fk.xquat) || fk.xquat.length !== sample.body_xquat.length) {
    throw new Error(`xquat length mismatch for ${sample.name}: ${fk.xquat && fk.xquat.length} vs ${sample.body_xquat.length}`);
  }
  for (let i = 0; i < sample.body_xpos.length; i++) {
    for (let c = 0; c < 3; c++) {
      const got = fk.xpos[i][c];
      const ref = sample.body_xpos[i][c];
      const err = Math.abs(got - ref);
      if (!Number.isFinite(got) || !Number.isFinite(ref) || !Number.isFinite(err)) {
        throw new Error(`Non-finite FK position error at ${sample.name} body=${i} axis=${c}`);
      }
      if (err > maxPosErr) maxPosErr = err;
    }
    const qa = fk.xquat[i];
    const qb = sample.body_xquat[i];
    let dot = 0;
    for (let c = 0; c < 4; c++) {
      if (!Number.isFinite(qa[c]) || !Number.isFinite(qb[c])) {
        throw new Error(`Non-finite FK quaternion at ${sample.name} body=${i} comp=${c}`);
      }
      dot += qa[c] * qb[c];
    }
    const qErr = 1 - Math.abs(dot);
    if (!Number.isFinite(qErr)) {
      throw new Error(`Non-finite FK quaternion error at ${sample.name} body=${i}`);
    }
    if (qErr > maxQuatErr) maxQuatErr = qErr;
  }
}

// 2. Verify CSV formula-injection neutralization and RFC 4180 quoting
const csvChecks = [
  ["=SUM(A1:A2)", "'=SUM(A1:A2)"],
  ["+1+1", "'+1+1"],
  ["-2+3", "'-2+3"],
  ["@cmd", "'@cmd"],
  ["\tindented", "'\tindented"],
  ["\rleading", "\"'\rleading\""],
  ["a,b", "\"a,b\""],
  ["a\"b", "\"a\"\"b\""],
  ["line1\nline2", "\"line1\nline2\""],
  ["safe_value", "safe_value"],
];
for (const [inp, expected] of csvChecks) {
  const got = api.csvEscape(inp);
  if (got !== expected) {
    throw new Error(`csvEscape mismatch for ${JSON.stringify(inp)}: got ${JSON.stringify(got)}, expected ${JSON.stringify(expected)}`);
  }
}

console.log(JSON.stringify({ samples: rig.golden_fk.length, maxPosErr, maxQuatErr }));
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
            self.assertLess(res["maxPosErr"], 1e-6, f"JS FK position diverged from MuJoCo golden_fk: {res}")
            self.assertLess(res["maxQuatErr"], 1e-7, f"JS FK orientation diverged from MuJoCo golden_fk: {res}")


if __name__ == "__main__":
    unittest.main()
