# Antigravity Workflow Playbook for `humanoid-robotics`

This playbook maps Antigravity's built-in IDE slash commands and installed local plugin skills onto the two halves of `humanoid-robotics`:

1. **Portfolio & contract layer** (`src/humanoid_robotics/`, `15` stdlib CLI commands, `interfaces/` `55/55` SHA-256 pins, `experiments/settlement_runs/`, `docs/architecture.md`, `docs/roadmap.md`, `robots/pocket-pal/`, `robots/anthro-01/subsystem-evidence.json`, `robots/pocket-pal/subsystem-evidence.json`).
2. **Anthro-01 MuJoCo 4.1.0 endoskeleton, benchmarks, & RL layer** (`robots/anthro-01/`, `robots/anthro-01/coverings.json`, `robots/anthro-01/archetypes.json`, `tools/anthro/build_anthro_model.py`, `tools/anthro/workbench_reach_qp.py`, `benchmarks/`, `rl/`, Windows RTX 3080 launcher `rl/train_rtx3080.ps1`, `.github/workflows/ci.yml`).

Consistent with `../AGENTS.md` and `AGENTS.md`, `humanoid-robotics` is a personal hobby and learning project. Development is AI-assisted; agent-run checks, renders, and smoke runs are tracked separately from owner-reviewed milestones (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `BG-001..015` UNRESOLVED).

---

## 1. Mental Model: Built-In Slash Commands vs. Plugin Skills

Typing `/` in the Antigravity IDE merges **three distinct layers** into one autocomplete menu:

| Layer | Examples | Auto-triggers? | How to use |
| :--- | :--- | :--- | :--- |
| **1. Built-in IDE Slash Commands** | `/plan`, `/grill-me`, `/boost`, `/teamwork`, `/goal`, `/compact`, `/learn`, `/browser`, `/schedule` | **Never** (user-only shortcuts) | Build daily habits here. The agent can suggest them, never invoke them for you. |
| **2. Explicit-Only Plugin Skills** (`egm` plugin, `disable-model-invocation: true`) | `egm-review`, `egm-review-loop`, `egm-drift-report`, `egm-brainstorm`, `egm-draft`, `egm-resolve`, `egm-bootstrap` | **Never** | Invoke explicitly via `/` whenever you want adversarial spec review or doc-vs-code drift checks. |
| **3. Auto-Triggered Domain & Process Skills** (`robotics`, `superpowers`, `review-team`) | `mujoco-python`, `mujoco-audit`, `mujoco-studio-sidecar`, `mujoco-showcase-shot`, `review-team`, `systematic-debugging`, `test-driven-development`, `verification-before-completion` | **Yes** (loaded on demand when relevant) | Invoke explicitly via `/` when you want to guarantee a specific workflow (for example, running `review-team` before tagging a checkpoint). |

---

## 2. Tier 1: Core 7-Command Daily & Milestone Loop

```text
1. /grill-me (open design choices)
   -> 2. /plan (every multi-file feature)
      -> 3. /boost or /teamwork (deep reasoning or parallel build)
         -> 4. MuJoCo / robotics skill checks (Anthro-01 & assets)
            -> 5. review-team (code & test diff)
               -> 6. egm-drift-report (docs vs code sync)
                  -> 7. /learn + /compact (close out session)
```

| Command / Skill | Type | When to use in `humanoid-robotics` | Why it earns habit status |
| :--- | :--- | :--- | :--- |
| `/grill-me` | Built-in | Before `/plan` when design trade-offs are open (RL reward shaping, covering modes, new MJCF assets). | Forces an upfront requirements interview so the agent does not guess architectural trade-offs. |
| `/plan` | Built-in | Start of any multi-file feature, contract update, RL change, or mesh-builder tweak. | Prevents premature edits and protects invariants (`dependencies = []`, `simulation_only: true`, byte determinism). |
| `/boost` | Built-in | Hard technical problems: 416-muscle PPO stability, 51 polynomial joint couplings, Python/NumPy/WASM inference parity. | Allocates deeper multi-perspective analysis and stricter verification. |
| `/teamwork` | Built-in | Independent parallel milestones (disjoint file sets across docs, tools, RL scripts, and tests). | Dispatches isolated subagents in parallel instead of crowding one context window. |
| `review-team` | Installed skill | Before creating a `checkpoint/<wave>-<YYYY-MM-DD>` tag or merging a branch. | Spawns specialized reviewers (correctness, architecture, testing, compatibility, simplicity, docs, security). |
| `egm-drift-report` | Explicit `egm` skill | After adding CLI commands, changing `rl/` flags, updating `OBS_LAYOUT`, or editing `robots/anthro-01/`. | Catches stale counts and doc-to-code drift across `README.md`, `rl/README.md`, and `docs/*.md`. |
| `/learn` & `/compact` | Built-in | `/learn` after fixing a recurring trap (PowerShell 5.1 syntax, `mujoco==4.1.0` `uv` override); `/compact` when context grows long. | Keeps long sessions sharp and turns fixes into durable workflow habits. |

### Situational Built-In Commands

- `/goal`: Useful for bounded "grind until green" tasks (for example, mesh decimation/topology checks until `build_anthro_model.py check` and `tests.test_anthro_model` pass).
- `/browser`: Useful when inspecting downstream Motor Lab browser playback or client-side `Load Policy JSON...` checks.
- `/schedule`: Useful for recurring maintenance checks or timed reminders.

---

## 3. Tier 2: MuJoCo & Robotics Skills for `humanoid-robotics`

### Verified Environment Split

- **Headless Linux dev container:** Has Python 3.12, `uv`, and headless Blender (`blender -b`), with no NVIDIA GPU (`nvidia-smi` absent), no X11 `DISPLAY`, no Vulkan ICD, and no `ffmpeg` binary on `PATH`.
- **MuJoCo `4.1.0` invocation:** System Python has no `mujoco`. Run MuJoCo scripts via `uv run --no-project` with PEP 723 metadata or `--with mujoco==4.1.0`. When `myo-sim==0.2.5` is present, `[tool.uv] override-dependencies = ["mujoco==4.1.0"]` is required because `myo-sim` declares `mujoco<4`.
- **Headless rendering (`MUJOCO_GL=osmesa`):** `libOSMesa.so.8` is available. Set `MUJOCO_GL=osmesa` before calling `mujoco.Renderer` or `mujoco-showcase-shot` (`render_showcase_shot.py` falls back from Filament/Vulkan to classic `mujoco.Renderer` + PyAV `av` + `Pillow` when `_create_filament_context` is unavailable; avoid `--before_xml` if `ffmpeg` CLI is absent).
- **Studio Web sidecar (`studiod`):** `mujoco.studio` and `mujoco_studio_wasm` ship inside `mujoco==4.1.0` and run headless verification via `--headless_test_steps`.
- **MJWarp vs. CUDA vs. MJX:** `mujoco_warp` + `warp-lang` run on `cpu` device in the Linux container (`mjw.put_model` / `mjw.step`), while CUDA training/parity runs on Windows RTX 3080 (`rl/train_rtx3080.ps1`). `mujoco.mjx` is not bundled in `mujoco==4.1.0`.

### A. Applicable Today (Anthro-01 & Pocket Pal)

| Skill | What it does | Best use in `humanoid-robotics` |
| :--- | :--- | :--- |
| `mujoco-studio-sidecar` + `mujoco-studio` + `mujoco-gui` | Streams an interactive 3D MuJoCo Studio Web viewer into Antigravity's Aux Pane via `studiod` with decoupled `SimPlugin` / `ViewerPlugin` Dear ImGui panels. | Inspecting `robots/anthro-01/model/anthro01_physics.xml`, scrubbing `rl/reference_gait.py` clips (`stand_neutral`, `idle_breathing`, `walk`, `work_reach`) and `hand_postures`, inspecting `424` tendons and foot touch sensors, or replaying policies. |
| `mujoco-audit` | Runs 7-point static/PBR/mesh checks (`--static_only`) and 10-scenario physics stability/contact checks (`audit_scenarios.py`). | Read-only triage on `anthro01_physics.xml` and full 10-scenario verification on non-MyoSim MJCF props (start read-only on canonical `anthro01_physics.xml` so `build_anthro_model.py check` is never silently broken). |
| `mujoco-showcase-shot` | PEP 723 turntable `.mp4` + `*_keyframes.png` renderer cycling visual, overlay, and collision geoms across joint sweeps. | Visual QA of bone meshes, covering modes, and MJCF props written to `<artifact_dir>` (with `MUJOCO_GL=osmesa` fallback in headless containers). |
| `mujoco-python` | `MjModel`/`MjData`, `mj_step`/`mj_forward`, touch sensors, `mju_` math, `mujoco.batch.Batch`, and `mujoco.rollout`. | Modifying `rl/anthro_env.py`, reading `r_foot`/`r_toes`/`l_foot`/`l_toes` touch sensors, or running multi-threaded CPU batch rollouts. |
| `mujoco-spec-editing` | Procedural MJCF authoring/editing with `mujoco.MjSpec` (bodies, geoms, joints, tendons, collision bitmasks, sub-model attachment). | Composing Anthro-01 visual scenes, adding non-colliding `group="2"` coverings, or attaching calibration props without mutating `robots/anthro-01/model/*`. |
| `mujoco-rendering` | Offscreen `mujoco.Renderer` RGB, metric depth, and segmentation masks (`MUJOCO_GL=osmesa`). | Automated headless snapshots of standing/gait/reach poses and visual regression checks saved to `<artifact_dir>` or temp dirs. |
| `blender-creation` | Headless `blender -b` (`bpy`/`bmesh`) authoring of calibrated PBR-textured MJCF assets with convex collision hulls. | Creating non-MyoSim MJCF props (calibration totes, lab fixtures, Pocket Pal chassis parts, or Anthro-01 visual shell coverings). |

### B. Next Horizon (Scaling Beyond CPU `SubprocVecEnv`)

| Skill | What it does | When to use |
| :--- | :--- | :--- |
| `mujoco-accelerated` | GPU/TPU batch physics via MJWarp (`mujoco_warp` on CUDA) or MJX. | Benchmarking parallel `anthro01_physics.xml` rollouts on RTX 3080 CUDA (verify Hill-type muscle, spatial tendon, and `51` `mjEQ_JOINT` coupling support in `mujoco_warp`). |
| `mujoco-parity` | Stage-by-stage float64 CPU vs. float32 MJWarp parity (`mj_forward`/`mjw.forward`, `mj_step`/`mjw.step`, overflow and normalized error bounds). | Mandatory companion whenever comparing `mujoco==4.1.0` CPU physics against `mujoco_warp` float32 execution. |
| `mujoco-playground-rl` | End-to-end `Impl.WARP` + RSL-RL training and TensorBoard diagnostics. | Only if migrating away from `rl/train_ppo.py` (SB3) + `rl/train_rtx3080.ps1`. |

---

## 4. Tier 3: Review Decision Matrix

Three complementary review systems are installed and serve different targets:

| Option | Source | Target | Use when |
| :--- | :--- | :--- | :--- |
| `review-team` | Local agent skill | Code, tests, scripts, diffs | Pre-checkpoint or pre-merge diff review across `src/humanoid_robotics/`, `rl/`, `tools/`, and `tests/`. |
| `egm-drift-report` | `egm` *(user-only)* | Docs vs. code sync | After adding CLI commands, changing `rl/` flags or `OBS_LAYOUT`, or editing `robots/anthro-01/`. |
| `egm-review` / `egm-review-loop` | `egm` *(user-only)* | Specs, roadmaps, major docs | Auditing design docs (`docs/roadmap.md`, `docs/architecture.md`, `docs/anthro-01-model-audit.md`) before implementation. |
| `requesting-code-review` | `superpowers` | Single task / small PR | Fast mid-milestone check between tasks when a full `review-team` fleet is unnecessary. |
| `receiving-code-review` | `superpowers` | Review feedback triage | Verifying reviewer findings technically before applying fixes. |
| `verification-before-completion` | `superpowers` | Final completion claims | Enforcing fresh test/check execution and exact command evidence before reporting done. |

---

## 5. Tier 4: Skills to Filter Out for This Repo

These installed skills target other hardware or platforms and are normally noise inside `humanoid-robotics`:

- **Physical manipulator / tabletop arm skills (defer until Stage 2+ physical hardware):** `so101-bringup`, `i2rt-yam-bringup`, `i2rt-yam-ik`, `fr3-duo-control`, `mujoco-playground`, `sim2real-gauntlet`, `sim2real-iteration`, `pick-and-place`, `motion-planning`, `rgb-object-localization`, `visual-servoing`, `workspace-calibration`, `iteration`, `share-example`.
- **Unrelated platform plugins:** `android-cli-plugin` (`android-cli`, `compose-preview`, `android-device-hub`), `unity` (`using-unity`), `google-cloud-developer` (`gcloud`, `finding-google-skills` -- only needed if moving RL training to cloud GPUs), `gemini-api` (`gemini-api-dev`, `gemini-live-api-dev`, etc.), and `chrome-devtools-plugin` / `modern-web-guidance` (relevant to downstream web UIs, not `humanoid-robotics`).

---

## 6. Workstream Recipes

### A. Anthro-01 Model & Asset Changes
1. `/plan` the change, review the baseline findings in [the Anthro-01 model audit](docs/anthro-01-model-audit.md), and verify whether canonical `robots/anthro-01/model/*` should stay untouched or be rebuilt.
2. Use `mujoco-spec-editing` via `tools/anthro/compose_anthro_scene.py` for composed visual/prop scenes (all 5 coverings, `workbench_table`, aligned `calibration_tote`, `calibration_vial`, opt-in `dynamic_props`, and `pelvis_weld_stand`), `tools/anthro/workbench_reach_qp.py` for coupling-aware IK and 71-DOF FISTA 416-muscle QP reach checks, or `blender-creation` via `tools/anthro/build_anthro_workbench_asset.py` and `tools/anthro/build_workbench_and_prop_assets.py` for non-MyoSim props.
3. If `tools/anthro/build_anthro_model.py` changed:
   - `uv run --no-project tools/anthro/build_anthro_model.py emit`
   - `uv run --no-project tools/anthro/build_anthro_model.py check`
4. Run read-only `mujoco-audit` / `MUJOCO_GL=osmesa` `mujoco-showcase-shot` or `mujoco-rendering` via `tools/anthro/render_anthro_visuals.py` (outputs to `<artifact_dir>`), or inspect interactively in MuJoCo Studio per [the Studio README](tools/anthro/studio/README.md).
5. Run `uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m unittest tests.test_anthro_model -v` and `review-team`.

### B. Anthro-01 RL & RTX 3080 Training Changes
1. `/grill-me` / `/boost` for reward shaping, observation layout, or cross-runtime parity changes.
2. Keep `rl/export_policy.py` importable with stdlib only and keep `rl/train_rtx3080.ps1` synced with `rl/train_ppo.py` and `rl/export_policy.py` (PowerShell 5.1 safe).
3. Verify locally:
   - `PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_anthro*.py' -v`
   - `uv run --no-project --with mujoco==4.1.0 --with gymnasium --with numpy python3 -B -m unittest tests.test_anthro_rl -v`
   - Multi-threaded CPU batch evaluation via `rl/batch_rollout.py` and float64-vs-float32 `mujoco_warp` parity checks via `rl/parity_mjwarp.py`.
4. On Windows RTX 3080: run `.\rl\train_rtx3080.ps1 -DryRun` before launching CUDA runs (`-TotalTimesteps < 500000` auto-labels `smoke_short_run`; pass `-ExportOut rl/runs/<name>.json` so tracked policies are not overwritten).
5. Run `review-team` and `egm-drift-report` before tagging.

### C. Portfolio, Settlement, & Contract Waves
1. `/plan` and `/teamwork` across disjoint deliverables while keeping `src/humanoid_robotics/` stdlib-only (`dependencies = []`) and pinned `interfaces/*.json` / `examples/**` invariants intact.
2. Verify all core checks from `<repo_root>`:
   - `PYTHONPATH=src python3 -B -m unittest discover -s tests`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/portfolio-links.json --workspace ..`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/wave2-portfolio-links.json --workspace ..`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/wave4-portfolio-links.json --workspace ..`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-anthro-specs robots/anthro-01/profile.json`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-settlement-run experiments/settlement_runs/`
   - `PYTHONPATH=src python3 -B -m humanoid_robotics audit-subsystem-evidence robots/anthro-01/subsystem-evidence.json robots/pocket-pal/subsystem-evidence.json`
3. Run `egm-drift-report` and `review-team`, remove any stray `MUJOCO_LOG.TXT`, and confirm `git status -sb` is clean before checkpointing.
