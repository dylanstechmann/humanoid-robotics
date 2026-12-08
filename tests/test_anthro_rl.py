"""Unit tests for the Anthro-01 RL scaffold, reference gait, and smoke policy.

Stdlib tests execute under ``PYTHONPATH=src python3 -m unittest discover -s tests``
with zero third-party dependencies. Gymnasium + MuJoCo 4.1.0 + NumPy tests run
automatically whenever those packages are importable.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoid_robotics.strict_json import load_strict
from rl.export_policy import (
    ACTION_DIM,
    OBS_DIM,
    OBS_LAYOUT,
    PARITY_FIXTURE_SCHEMA,
    POLICY_SCHEMA,
    infer_policy_numpy,
    infer_policy_stdlib,
    main as export_policy_main,
    validate_policy_dict,
)
from rl.reference_gait import (
    CLIP_NAMES,
    HAND_POSTURE_NAMES,
    build_standing_qpos,
    export_reference_clips,
    load_rig_manifest,
    sample_reference_qpos,
)

try:
    import gymnasium  # type: ignore[import-not-found]
    from gymnasium.utils.env_checker import check_env  # type: ignore[import-not-found]
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    from rl.anthro_env import (
        AnthroEnv,
        DEFAULT_IMITATION_GROUP_WEIGHTS,
        UNIFORM_IMITATION_GROUP_WEIGHTS,
        parse_imitation_weights_spec,
    )

    HAS_RL_DEPS = True
except ImportError:
    gymnasium = None
    check_env = None
    mujoco = None
    np = None
    AnthroEnv = None
    DEFAULT_IMITATION_GROUP_WEIGHTS = {}
    UNIFORM_IMITATION_GROUP_WEIGHTS = {}
    parse_imitation_weights_spec = None
    HAS_RL_DEPS = False

ANTHRO_DIR = REPO_ROOT / "robots" / "anthro-01"
MODEL_DIR = ANTHRO_DIR / "model"
POLICIES_DIR = ANTHRO_DIR / "policies"
BUILD_MANIFEST_PATH = MODEL_DIR / "build-manifest.json"
SMOKE_POLICY_PATH = POLICIES_DIR / "smoke_untrained.json"
SMOKE_FIXTURE_PATH = POLICIES_DIR / "smoke_untrained_parity_fixture.json"

MAX_SMOKE_POLICY_BYTES = 1024 * 1024  # 1.0 MiB budget
FORBIDDEN_PATH_RE = re.compile(
    "|".join(
        (
            "/work" + "space/",
            "/ho" + "me/",
            "/Us" + "ers/",
            r"[A-Za-z]:\\",
        )
    )
)


class _TestJsonError(ValueError):
    pass


class AnthroRLStdlibTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rig = load_rig_manifest()
        cls.build_manifest, _ = load_strict(
            BUILD_MANIFEST_PATH, "build-manifest", _TestJsonError
        )
        cls.smoke_policy, _ = load_strict(
            SMOKE_POLICY_PATH, "smoke_untrained", _TestJsonError
        )
        cls.smoke_fixture, _ = load_strict(
            SMOKE_FIXTURE_PATH, "smoke_untrained_parity_fixture", _TestJsonError
        )

    def _physics_xml_sha256(self) -> str:
        for entry in self.build_manifest["files"]:
            if entry["path"] == "anthro01_physics.xml":
                return str(entry["sha256"])
        raise AssertionError("anthro01_physics.xml missing from build-manifest.json")

    def test_smoke_policy_schema_metadata_and_byte_lengths(self) -> None:
        policy = self.smoke_policy
        validate_policy_dict(policy)

        self.assertEqual(policy["schema"], POLICY_SCHEMA)
        self.assertEqual(policy["robot_id"], "anthro-01")
        self.assertEqual(policy["task"], "stand_balance")
        self.assertEqual(policy["quality"], "smoke_untrained")
        self.assertEqual(policy["training_steps"], 2000)
        self.assertEqual(policy["obs_dim"], OBS_DIM)
        self.assertEqual(policy["action_dim"], ACTION_DIM)
        self.assertEqual(policy["action_squash"], "clip_0_1")
        self.assertEqual(policy["physics_xml_sha256"], self._physics_xml_sha256())
        self.assertEqual(policy["obs_layout"], OBS_LAYOUT)

        self.assertIn("UNTRAINED", policy["disclaimer"].upper())
        self.assertIn("simulation", policy["disclaimer"].lower())
        self.assertLessEqual(
            SMOKE_POLICY_PATH.stat().st_size,
            MAX_SMOKE_POLICY_BYTES,
            "smoke_untrained.json exceeded 1 MiB compactness budget",
        )

        # Verify base64 decoded byte lengths directly.
        self.assertGreaterEqual(len(policy["layers"]), 2)
        for layer in policy["layers"]:
            in_dim = int(layer["in_dim"])
            out_dim = int(layer["out_dim"])
            w_bytes = base64.b64decode(layer["weight_f32_b64"].encode("ascii"), validate=True)
            b_bytes = base64.b64decode(layer["bias_f32_b64"].encode("ascii"), validate=True)
            self.assertEqual(len(w_bytes), out_dim * in_dim * 4, layer["name"])
            self.assertEqual(len(b_bytes), out_dim * 4, layer["name"])

    def test_smoke_parity_fixture_and_stdlib_inference_determinism(self) -> None:
        fixture = self.smoke_fixture
        policy = self.smoke_policy

        self.assertEqual(fixture["schema"], PARITY_FIXTURE_SCHEMA)
        self.assertEqual(fixture["robot_id"], "anthro-01")
        self.assertEqual(fixture["policy_file"], "smoke_untrained.json")
        self.assertEqual(fixture["physics_xml_sha256"], self._physics_xml_sha256())
        self.assertEqual(fixture["obs_dim"], OBS_DIM)
        self.assertEqual(fixture["action_dim"], ACTION_DIM)
        self.assertEqual(len(fixture["cases"]), 3)

        case_names = [c["name"] for c in fixture["cases"]]
        self.assertEqual(case_names, ["zeros", "seeded_normal", "extreme_clipped"])

        max_err = 0.0
        for case in fixture["cases"]:
            obs = case["obs"]
            expected = case["expected_action"]
            self.assertEqual(len(obs), OBS_DIM)
            self.assertEqual(len(expected), ACTION_DIM)

            out_a = infer_policy_stdlib(policy, obs)
            out_b = infer_policy_stdlib(policy, obs)
            self.assertEqual(out_a, out_b, f"Non-deterministic inference on {case['name']}")
            self.assertEqual(len(out_a), ACTION_DIM)

            for idx, (actual_v, exp_v) in enumerate(zip(out_a, expected)):
                self.assertTrue(math.isfinite(actual_v))
                self.assertTrue(
                    0.0 <= actual_v <= 1.0,
                    f"Action out of [0, 1] on {case['name']}[{idx}]: {actual_v}",
                )
                max_err = max(max_err, abs(actual_v - float(exp_v)))

        self.assertLess(
            max_err,
            1e-6,
            f"Pure-stdlib inference deviated from parity fixture by {max_err:.3e}",
        )

    def test_reference_gait_limits_couplings_symmetry_and_export(self) -> None:
        rig = self.rig
        golden_standing = [
            s for s in rig["golden_fk"] if s["name"] == "standing"
        ][0]["qpos"]
        built_standing = build_standing_qpos(rig)
        stand_diff = max(abs(a - b) for a, b in zip(golden_standing, built_standing))
        self.assertLess(stand_diff, 1e-12)

        for clip in CLIP_NAMES:
            for hp in (None, *HAND_POSTURE_NAMES):
                phases = [0.0] if clip == "stand_neutral" else [k / 16.0 for k in range(16)]
                for phase in phases:
                    qpos = sample_reference_qpos(rig, clip, phase, hand_posture=hp)
                    self.assertEqual(len(qpos), 129)
                    self.assertTrue(all(math.isfinite(v) for v in qpos))

                    # Root quaternion must be unit length.
                    qnorm = math.sqrt(sum(qpos[i] * qpos[i] for i in range(3, 7)))
                    self.assertAlmostEqual(qnorm, 1.0, places=6)

                    # Every limited joint (independent and coupled) stays in bounds.
                    for j in rig["joints"]:
                        if j["type"] == "free" or not j["limited"]:
                            continue
                        val = qpos[int(j["qposadr"])]
                        lo, hi = float(j["range"][0]), float(j["range"][1])
                        self.assertTrue(
                            lo - 1e-9 <= val <= hi + 1e-9,
                            f"{clip}/{hp}@{phase} {j['name']}={val} not in [{lo}, {hi}]",
                        )

                    # All 51 active polynomial couplings hold to floating-point precision.
                    for eq in rig["equality_couplings"]:
                        if not eq["active"]:
                            continue
                        c0, c1, c2, c3, c4 = eq["polycoef"]
                        y0 = float(eq["driven_qpos0"])
                        if eq["driver_qposadr"] is None:
                            expected_y = y0 + c0
                        else:
                            dx = qpos[int(eq["driver_qposadr"])] - float(eq["driver_qpos0"])
                            expected_y = y0 + c0 + dx * (c1 + dx * (c2 + dx * (c3 + dx * c4)))
                        actual_y = qpos[int(eq["driven_qposadr"])]
                        self.assertAlmostEqual(
                            actual_y,
                            expected_y,
                            places=10,
                            msg=f"{clip}@{phase} coupling {eq['driven_joint']}",
                        )

        # Verify bilateral half-cycle opposite-phase symmetry during walk.
        jadr = {j["name"]: int(j["qposadr"]) for j in rig["joints"]}
        for k in range(8):
            p = k / 8.0
            q_a = sample_reference_qpos(rig, "walk", p, hand_posture="open")
            q_b = sample_reference_qpos(rig, "walk", (p + 0.5) % 1.0, hand_posture="open")
            for base in (
                "hip_flexion",
                "knee_angle",
                "ankle_angle",
                "shoulder_elv",
                "elv_angle",
                "elbow_flexion",
            ):
                self.assertAlmostEqual(
                    q_a[jadr[f"{base}_r"]],
                    q_b[jadr[f"{base}_l"]],
                    places=10,
                    msg=f"Walk symmetry failed for {base} at phase {p}",
                )

        # Verify CLI export helper emits valid ASCII JSON with all clips/postures.
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "clips.json"
            payload = export_reference_clips(rig, out_path, samples_per_clip=8)
            raw_text = out_path.read_text(encoding="utf-8")
            self.assertTrue(raw_text.isascii())
            parsed = json.loads(raw_text)
            self.assertEqual(parsed["schema"], "humanoid-robotics/anthro-reference-clips/1")
            self.assertEqual(set(parsed["clips"].keys()), set(CLIP_NAMES))
            self.assertEqual(set(parsed["hand_postures"].keys()), set(HAND_POSTURE_NAMES))
            self.assertEqual(len(payload["clips"]["walk"]["qpos_frames"]), 8)

    def test_export_policy_cli_validates_smoke_policy(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = export_policy_main(["--policy-json", str(SMOKE_POLICY_PATH)])
        self.assertEqual(rc, 0)
        self.assertIn("Validated", buf.getvalue())
        self.assertIn("smoke_untrained", buf.getvalue())

    def test_zero_host_paths_and_pure_ascii(self) -> None:
        paths = [
            REPO_ROOT / "rl" / "__init__.py",
            REPO_ROOT / "rl" / "reference_gait.py",
            REPO_ROOT / "rl" / "anthro_env.py",
            REPO_ROOT / "rl" / "train_ppo.py",
            REPO_ROOT / "rl" / "export_policy.py",
            REPO_ROOT / "rl" / "train_rtx3080.ps1",
            REPO_ROOT / "rl" / "README.md",
            SMOKE_POLICY_PATH,
            SMOKE_FIXTURE_PATH,
            Path(__file__).resolve(),
        ]
        for path in paths:
            self.assertTrue(path.is_file(), f"Missing expected file: {path.name}")
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.isascii(), f"Non-ASCII character in {path.name}")
            match = FORBIDDEN_PATH_RE.search(raw)
            self.assertIsNone(match, f"Forbidden host path in {path.name}: {match}")

    def test_rtx3080_powershell_launcher_cli_contract(self) -> None:
        def _extract_argparse_flags(py_path: Path) -> set[str]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            flags: set[str] = set()
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.startswith("--"):
                                flags.add(arg.value)
            return flags

        ps1_path = REPO_ROOT / "rl" / "train_rtx3080.ps1"
        ps1_text = ps1_path.read_text(encoding="utf-8")

        train_script_flags = _extract_argparse_flags(REPO_ROOT / "rl" / "train_ppo.py")
        export_script_flags = _extract_argparse_flags(REPO_ROOT / "rl" / "export_policy.py")
        eval_script_flags = _extract_argparse_flags(REPO_ROOT / "rl" / "batch_rollout.py")

        ps_train_flags = set(re.findall(r'\$TrainPayload\.Add\("(--[a-z0-9-]+)"\)', ps1_text))
        ps_export_flags = set(re.findall(r'\$ExportPayload\.Add\("(--[a-z0-9-]+)"\)', ps1_text))
        ps_eval_flags = set(re.findall(r'\$EvalPayload\.Add\("(--[a-z0-9-]+)"\)', ps1_text))

        self.assertGreaterEqual(len(ps_train_flags), 12)
        self.assertGreaterEqual(len(ps_export_flags), 6)
        self.assertGreaterEqual(len(ps_eval_flags), 7)
        self.assertEqual(
            ps_train_flags - train_script_flags,
            set(),
            f"Unknown rl/train_ppo.py flags in train_rtx3080.ps1: {ps_train_flags - train_script_flags}",
        )
        self.assertEqual(
            ps_export_flags - export_script_flags,
            set(),
            f"Unknown rl/export_policy.py flags in train_rtx3080.ps1: {ps_export_flags - export_script_flags}",
        )
        self.assertEqual(
            ps_eval_flags - eval_script_flags,
            set(),
            f"Unknown rl/batch_rollout.py flags in train_rtx3080.ps1: {ps_eval_flags - eval_script_flags}",
        )
        for expected_flag in (
            "--learning-rate",
            "--frame-skip",
            "--max-episode-steps",
            "--imitation-weights",
            "--resume-model",
            "--resume-vecnorm",
        ):
            self.assertIn(expected_flag, ps_train_flags)
            self.assertIn(expected_flag, train_script_flags)

        # Required parameters, safety framing, quality guard, and PS 5.1 safety rules.
        for token in (
            "Set-StrictMode -Version Latest",
            '$ErrorActionPreference = "Stop"',
            "[string]$Task",
            "[int]$TotalTimesteps",
            "[int]$NEnvs",
            "[int]$Seed",
            "[string]$Device",
            "[string]$RunDir",
            "[string]$ExportOut",
            "[string]$Quality",
            "[double]$LearningRate",
            "[int]$FrameSkip",
            "[int]$MaxEpisodeSteps",
            "[string]$ImitationWeights",
            "[string]$ResumeModel",
            "[string]$ResumeVecNorm",
            "[switch]$RunBatchEval",
            "[switch]$DryRun",
            "[switch]$SkipParityCheck",
            "trained_rtx3080",
            "smoke_short_run",
            "simulation_only: true",
            "https://download.pytorch.org/whl/cu124",
            "unsafe-first-match",
            "-CommandType Application",
            "Select-Object -First 1",
            "Running on CPU (-Device cpu).",
            "Load Policy JSON...",
            "auto-short-run",
            'Join-Path $EffectiveRunDir "smoke_${Task}.json"',
        ):
            self.assertIn(token, ps1_text, f"Missing expected token in train_rtx3080.ps1: {token}")
        self.assertNotIn("unsafe-best-match", ps1_text)

        # Verify short-run (< 500000 steps) default ExportOut routes into $EffectiveRunDir.
        self.assertRegex(
            ps1_text,
            r'if\s*\(\[string\]::IsNullOrWhiteSpace\(\$ExportOut\)\)\s*\{[^}]*if\s*\(\$TotalTimesteps\s+-ge\s+500000\)\s*\{[^}]*trained_\$\{Task\}\.json[^}]*\}\s*else\s*\{[^}]*Join-Path\s+\$EffectiveRunDir\s+"smoke_\$\{Task\}\.json"',
        )

        # Verify $Seed rejects negative values (NumPy requires seed >= 0).
        self.assertRegex(
            ps1_text,
            r"\[ValidateRange\(0,\s*2147483647\)\]\s*\[int\]\$Seed\s*=",
        )

        # Verify all native runner executions are isolated under $ErrorActionPreference = "Continue"
        # (and PS 7.3+ $PSNativeCommandUseErrorActionPreference = $false) inside Invoke-Native* helpers.
        self.assertNotIn(
            "& $Runner.Executable",
            ps1_text,
            "Direct & $Runner.Executable call bypasses Invoke-NativeCommand / Invoke-NativeCapture isolation",
        )
        for helper_name in ("Invoke-NativeCommand", "Invoke-NativeCapture"):
            fn_match = re.search(
                rf"function\s+{helper_name}\s*\{{(.*?)\n\}}",
                ps1_text,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(fn_match, f"Missing native isolation helper {helper_name}")
            assert fn_match is not None
            fn_body = fn_match.group(1)
            self.assertIn('$ErrorActionPreference = "Continue"', fn_body)
            self.assertIn("PSNativeCommandUseErrorActionPreference", fn_body)
            self.assertIn("finally", fn_body)
            self.assertIn("$ErrorActionPreference = $prevErrorAction", fn_body)
            self.assertIn("& $Executable @Arguments", fn_body)
            if helper_name == "Invoke-NativeCapture":
                self.assertIn("[System.Management.Automation.ErrorRecord]", fn_body)
                self.assertIn("2>&1", fn_body)

        # Verify Build-UvPrefix --with dependency bounds match rl/train_ppo.py PEP 723 metadata.
        train_ppo_text = (REPO_ROOT / "rl" / "train_ppo.py").read_text(encoding="utf-8")
        pep723_block = re.search(
            r"# /// script\n(.*?)# ///",
            train_ppo_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(pep723_block, "Missing PEP 723 header in rl/train_ppo.py")
        assert pep723_block is not None
        pep723_deps = re.findall(r'#\s+"([^"]+)"', pep723_block.group(1))
        uv_with_match = re.search(
            r"foreach\s*\(\s*\$dep\s+in\s+@\(([^)]+)\)\s*\)",
            ps1_text,
        )
        self.assertIsNotNone(uv_with_match, "Missing --with dependency list in Build-UvPrefix")
        assert uv_with_match is not None
        ps_uv_deps = re.findall(r'"([^"]+)"', uv_with_match.group(1))
        self.assertEqual(ps_uv_deps, pep723_deps)

        # Strip PowerShell block comments, line comments, and string literals so
        # syntax guards inspect executable code without string false positives.
        code_only = re.sub(
            r"<#.*?#>",
            lambda m: "\n" * m.group(0).count("\n"),
            ps1_text,
            flags=re.DOTALL,
        )
        ps_str_or_comment_re = re.compile(
            r"""'(?:''|[^'])*'|"(?:`.|""|[^"])*"|#[^\n]*"""
        )
        code_lines: list[tuple[int, str]] = []
        for line_no, raw_line in enumerate(code_only.splitlines(), start=1):
            stripped_code = ps_str_or_comment_re.sub(" STR ", raw_line)
            code_lines.append((line_no, stripped_code))

        # Guard against PowerShell 7-only operators (??, ??=, &&, ||) and 3+ arg Join-Path.
        ps7_op_re = re.compile(r"\?\?=?|&&|\|\|")
        join_path_call_re = re.compile(r"\bJoin-Path\b([^);\r\n|]*)")
        for line_no, stripped_code in code_lines:
            op_match = ps7_op_re.search(stripped_code)
            if op_match is not None:
                self.fail(f"PS 7-only operator {op_match.group(0)!r} on line {line_no}")
            self.assertNotIn(
                "-AdditionalChildPath",
                stripped_code,
                f"PS 6+-only Join-Path -AdditionalChildPath on line {line_no}",
            )
            for jp_match in join_path_call_re.finditer(stripped_code):
                arg_tokens = jp_match.group(1).split()
                positional_args = [tok for tok in arg_tokens if not tok.startswith("-")]
                self.assertLessEqual(
                    len(positional_args),
                    2,
                    f"PS 7-only 3+ arg Join-Path on line {line_no}: {jp_match.group(0)!r}",
                )

        # Validate embedded single-line Python probes compile cleanly and avoid PS double-quote expansion.
        for var_name in ("PreflightCode", "ParityCode"):
            m = re.search(rf'^\${var_name}\s*=\s*"([^"\r\n]+)"\s*$', ps1_text, flags=re.MULTILINE)
            self.assertIsNotNone(m, f"Could not find single-line ${var_name} in train_rtx3080.ps1")
            assert m is not None
            py_src = m.group(1)
            self.assertNotIn('"', py_src)
            self.assertNotIn("$", py_src)
            self.assertNotIn("`", py_src)
            compile(py_src, f"train_rtx3080.ps1:{var_name}", "exec")


@unittest.skipUnless(HAS_RL_DEPS, "mujoco, gymnasium, and numpy are required")
class AnthroRLMuJoCoEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.smoke_policy, _ = load_strict(
            SMOKE_POLICY_PATH, "smoke_untrained", _TestJsonError
        )
        cls.smoke_fixture, _ = load_strict(
            SMOKE_FIXTURE_PATH, "smoke_untrained_parity_fixture", _TestJsonError
        )

    def test_check_env_stand_balance(self) -> None:
        env = AnthroEnv(task="stand_balance")
        try:
            check_env(env, skip_render_check=True)
            obs, _ = env.reset(seed=42)
            self.assertEqual(obs.shape, (OBS_DIM,))
            self.assertEqual(obs.dtype, np.float32)
            _, reward, _, _, info = env.step(np.full(ACTION_DIM, 0.05, dtype=np.float32))
            self.assertTrue(math.isfinite(reward))
            self.assertEqual(info["r_imitation"], 0.0)
            self.assertIn("reward_terms", info)
            for key in ("r_upright", "r_com_support", "r_imitation", "r_effort"):
                self.assertIn(key, info["reward_terms"])
        finally:
            env.close()

    def test_check_env_track_reference_gait(self) -> None:
        env = AnthroEnv(task="track_reference_gait")
        try:
            check_env(env, skip_render_check=True)
            obs, _ = env.reset(seed=42)
            self.assertEqual(obs.shape, (OBS_DIM,))
            self.assertEqual(obs.dtype, np.float32)
            _, reward, _, _, info = env.step(np.full(ACTION_DIM, 0.05, dtype=np.float32))
            self.assertTrue(math.isfinite(reward))
            self.assertGreater(info["r_imitation"], 0.0)
            self.assertIn("reward_terms", info)
        finally:
            env.close()

    def test_obs_layout_indices_match_compiled_model(self) -> None:
        env = AnthroEnv(task="stand_balance")
        try:
            com_entry = [e for e in OBS_LAYOUT if e["name"] == "com_state"][0]
            self.assertEqual(env.model.body(com_entry["body_name"]).id, com_entry["body_id"])

            feet_entry = [e for e in OBS_LAYOUT if e["name"] == "feet_state"][0]
            for bname, expected_id in feet_entry["body_ids"].items():
                self.assertEqual(env.model.body(bname).id, expected_id)
            for sname, expected_adr in feet_entry["sensor_indices"].items():
                self.assertEqual(int(env.model.sensor(sname).adr[0]), expected_adr)
        finally:
            env.close()

    def test_pelvis_weld_stand_holds_pelvis_height(self) -> None:
        env = AnthroEnv(task="stand_balance", pelvis_weld_stand=True)
        try:
            env.reset(seed=42)
            for _ in range(20):
                _, reward, terminated, _, info = env.step(
                    np.full(ACTION_DIM, 0.05, dtype=np.float32)
                )
                self.assertTrue(math.isfinite(reward))
                self.assertFalse(terminated)
            self.assertAlmostEqual(info["reward_terms"]["pelvis_z"], 0.9455, delta=0.01)
        finally:
            env.close()

    def test_walk_reference_gait_kinematic_signs_and_floor_clearance(self) -> None:
        rig = load_rig_manifest()
        env = AnthroEnv(task="stand_balance")
        try:
            model = env.model
            data = env.data

            # Baseline standing reference positions (robot faces -Y, left=+X, up=+Z).
            data.qpos[:] = build_standing_qpos(rig)
            mujoco.mj_fwdPosition(model, data)
            standing_pelvis_x = float(data.body("pelvis").xpos[0])
            standing_head_y = float(data.body("head").xpos[1])

            # Phase 0.0: right leg ahead (-Y), contralateral left shoulder ahead (-Y).
            data.qpos[:] = sample_reference_qpos(rig, "walk", 0.0, hand_posture="open")
            mujoco.mj_fwdPosition(model, data)
            self.assertLess(
                float(data.body("calcn_r").xpos[1]),
                float(data.body("calcn_l").xpos[1]),
                "Walk phase=0.0 must advance right foot ahead of left (-Y)",
            )
            self.assertLess(
                float(data.body("humerus_l").xpos[1]),
                float(data.body("humerus_r").xpos[1]),
                "Walk phase=0.0 must counter-rotate left shoulder ahead of right (-Y)",
            )
            self.assertLess(
                float(data.body("head").xpos[1]),
                standing_head_y,
                "Walk posture must incline slightly forward toward -Y",
            )

            # Phase 0.25: right mid-stance shifts pelvis toward right foot (-X).
            data.qpos[:] = sample_reference_qpos(rig, "walk", 0.25, hand_posture="open")
            mujoco.mj_fwdPosition(model, data)
            self.assertLess(
                float(data.body("pelvis").xpos[0]),
                standing_pelvis_x,
                "Walk phase=0.25 must shift pelvis over right stance foot (-X)",
            )

            # Floor clearance across 16 evenly spaced walk phases: no foot/toe below z=0.
            for idx in range(16):
                phase = idx / 16.0
                data.qpos[:] = sample_reference_qpos(rig, "walk", phase, hand_posture="open")
                mujoco.mj_fwdPosition(model, data)
                min_z = min(
                    float(data.body(bname).xpos[2])
                    for bname in ("calcn_r", "calcn_l", "toes_r", "toes_l")
                )
                self.assertGreaterEqual(
                    min_z,
                    0.0,
                    f"Walk phase={phase:.4f} dipped foot/toe below floor (z={min_z:.4f})",
                )

            # Work reach also inclines slightly forward (-Y) with non-negative foot/toe z.
            for idx in range(8):
                phase = idx / 8.0
                data.qpos[:] = sample_reference_qpos(
                    rig, "work_reach", phase, hand_posture="power_grasp"
                )
                mujoco.mj_fwdPosition(model, data)
                self.assertLess(float(data.body("head").xpos[1]), standing_head_y)
                min_z = min(
                    float(data.body(bname).xpos[2])
                    for bname in ("calcn_r", "calcn_l", "toes_r", "toes_l")
                )
                self.assertGreaterEqual(min_z, 0.0)
        finally:
            env.close()

    def test_numpy_inference_parity_and_env_rollout(self) -> None:
        policy = self.smoke_policy
        fixture = self.smoke_fixture

        max_stdlib_err = 0.0
        max_fixture_err = 0.0
        for case in fixture["cases"]:
            obs = case["obs"]
            stdlib_act = np.asarray(infer_policy_stdlib(policy, obs), dtype=np.float64)
            numpy_act = infer_policy_numpy(policy, obs)
            fixture_act = np.asarray(case["expected_action"], dtype=np.float64)

            self.assertEqual(numpy_act.shape, (ACTION_DIM,))
            self.assertEqual(numpy_act.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(numpy_act)))
            self.assertTrue(np.all((numpy_act >= 0.0) & (numpy_act <= 1.0)))

            max_stdlib_err = max(
                max_stdlib_err, float(np.max(np.abs(numpy_act.astype(np.float64) - stdlib_act)))
            )
            max_fixture_err = max(
                max_fixture_err, float(np.max(np.abs(numpy_act.astype(np.float64) - fixture_act)))
            )

        self.assertLess(max_stdlib_err, 1e-6)
        self.assertLess(max_fixture_err, 1e-6)

        # Roll out smoke policy actions inside both AnthroEnv tasks.
        for task in ("stand_balance", "track_reference_gait"):
            env = AnthroEnv(task=task)
            try:
                obs, _ = env.reset(seed=42)
                for _ in range(10):
                    action = infer_policy_numpy(policy, obs)
                    self.assertTrue(env.action_space.contains(action))
                    obs, reward, terminated, truncated, _ = env.step(action)
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertTrue(np.all(np.isfinite(obs)))
                    self.assertTrue(math.isfinite(reward))
                    if terminated or truncated:
                        break
            finally:
                env.close()

    def test_track_reference_gait_configurable_joint_group_imitation_weights(self) -> None:
        self.assertEqual(
            parse_imitation_weights_spec("default"), DEFAULT_IMITATION_GROUP_WEIGHTS
        )
        self.assertEqual(
            parse_imitation_weights_spec("uniform"), UNIFORM_IMITATION_GROUP_WEIGHTS
        )
        custom = parse_imitation_weights_spec("legs=5.0,hands=0.0")
        self.assertEqual(custom["legs"], 5.0)
        self.assertEqual(custom["hands"], 0.0)
        with self.assertRaises(ValueError):
            parse_imitation_weights_spec("unknown_group=1.0")
        with self.assertRaises(ValueError):
            parse_imitation_weights_spec("legs=-1.0")
        with self.assertRaises(ValueError):
            parse_imitation_weights_spec("legs=0,trunk=0,arms=0,hands=0")

        env_default = AnthroEnv(task="track_reference_gait", reset_noise_scale=0.0)
        env_uniform = AnthroEnv(
            task="track_reference_gait",
            reset_noise_scale=0.0,
            imitation_group_weights=UNIFORM_IMITATION_GROUP_WEIGHTS,
        )
        try:
            # Verify anatomical partition covers all 122 internal DOFs exactly.
            self.assertEqual(len(env_default.joint_group_indices["legs"]), 28)
            self.assertEqual(len(env_default.joint_group_indices["trunk"]), 18)
            self.assertEqual(len(env_default.joint_group_indices["arms"]), 32)
            self.assertEqual(len(env_default.joint_group_indices["hands"]), 44)
            self.assertEqual(
                sum(len(v) for v in env_default.joint_group_indices.values()), 122
            )
            self.assertAlmostEqual(float(np.sum(env_default._imitation_weights)), 1.0, places=12)
            self.assertEqual(env_default.observation_space.shape, (OBS_DIM,))
            self.assertEqual(env_default.action_space.shape, (ACTION_DIM,))

            env_default.reset(seed=42, options={"phase": 0.0})
            env_uniform.reset(seed=42, options={"phase": 0.0})
            target_qpos = env_default._reference_qpos(0.0)
            action = np.full(ACTION_DIM, 0.05, dtype=np.float64)

            # Perturb all 44 hand DOFs by +0.5 rad vs all 28 leg DOFs by +0.5 rad.
            hand_qpos = target_qpos.copy()
            for idx in env_default.joint_group_indices["hands"]:
                hand_qpos[7 + idx] += 0.5
            env_default.data.qpos[:] = hand_qpos
            mujoco.mj_fwdPosition(env_default.model, env_default.data)
            _, hand_terms_default = env_default._compute_reward(action, target_qpos)

            env_uniform.data.qpos[:] = hand_qpos
            mujoco.mj_fwdPosition(env_uniform.model, env_uniform.data)
            _, hand_terms_uniform = env_uniform._compute_reward(action, target_qpos)

            leg_qpos = target_qpos.copy()
            for idx in env_default.joint_group_indices["legs"]:
                leg_qpos[7 + idx] += 0.5
            env_default.data.qpos[:] = leg_qpos
            mujoco.mj_fwdPosition(env_default.model, env_default.data)
            _, leg_terms_default = env_default._compute_reward(action, target_qpos)

            # Under default weights, leg errors penalize imitation far more than hand errors,
            # and hand errors hurt far less than under uniform weights.
            self.assertGreater(
                hand_terms_default["r_imitation"], leg_terms_default["r_imitation"]
            )
            self.assertGreater(
                hand_terms_default["r_imitation"], hand_terms_uniform["r_imitation"]
            )
            # Uniform group weights match unweighted np.mean(err^2) exactly.
            expected_uniform_mse = float(np.mean((hand_qpos[7:] - target_qpos[7:]) ** 2))
            self.assertAlmostEqual(
                hand_terms_uniform["imitation_weighted_mse"],
                expected_uniform_mse,
                places=12,
            )
        finally:
            env_default.close()
            env_uniform.close()


if __name__ == "__main__":
    unittest.main()
