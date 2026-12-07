# Repository Rules: humanoid-robotics

These repo-scoped rules are additive to the parent workspace `AGENTS.md` (`../AGENTS.md`) and govern all automated and manual edits inside `humanoid-robotics`.

## 1. Framing, Safety, and Honesty Boundaries

- Present `humanoid-robotics` as a personal hobby and learning project. Keep AI-assisted development visible, credit upstream sources (`MyoHub/myo_sim` `myo-sim==0.2.5`, Apache-2.0; MuJoCo `4.1.0`, Apache-2.0), and distinguish agent-run checks from owner-reviewed work.
- Preserve non-negotiable safety and readiness flags across all profiles, contracts, registries, policies, and docs:
  - `simulation_only: true`
  - `physical_operation_authorized: false`
  - `manufacturing_release: false`
  - `BG-001..015` remain `UNRESOLVED`
- Keep policy `quality` labels strictly honest:
  - `robots/anthro-01/policies/smoke_untrained.json` stays `"quality": "smoke_untrained"` (an untrained 2,000-step CPU pipeline verification check only; it does not stand or walk).
  - Short training runs (`< 500000` steps in `rl/train_rtx3080.ps1`) auto-label `"smoke_short_run"`, write checkpoints under `rl/runs/<run_dir>`, and default `-ExportOut` into `<RunDir>/smoke_<Task>.json` (or pass `-ExportOut rl/runs/<name>.json` for a custom path) so tracked `robots/anthro-01/policies/` files are never overwritten by smoke runs.

## 2. Architecture and Immutability Invariants

- **Stdlib-only core (`src/humanoid_robotics/`):** `pyproject.toml` declares `dependencies = []`. Never add third-party imports under `src/humanoid_robotics/` or `rl/export_policy.py` at module import time (keep `OBS_DIM=1515`, `ACTION_DIM=416`, `OBS_LAYOUT`, and stdlib inference intact).
- **Pinned interfaces, specs, & intake contracts:** Do not alter SHA-256 pinned manifests (`interfaces/portfolio-links.json`, `interfaces/wave2-portfolio-links.json`, `interfaces/wave4-portfolio-links.json`) or `examples/**` without an explicit wave update. Keep M8/M9 Anthro-01 specs (`robots/anthro-01/coverings.json`, `robots/anthro-01/archetypes.json`), settlement run intake (`experiments/settlement_runs/schema.contribution-v1.json`), and reproducible benchmarks (`benchmarks/run_all.py`) consistent with `.github/workflows/ci.yml`.
- **Canonical Anthro-01 determinism:** Never hand-edit files under `robots/anthro-01/model/*` (`anthro01_physics.xml`, `rig-manifest.json`, `build-manifest.json`, `meshes/*.obj`). Regenerate only via `uv run --no-project tools/anthro/build_anthro_model.py emit` and verify byte-for-byte determinism with `check`.

## 3. Tooling, Environment Split, and Runtime Conventions

- **Isolated MuJoCo `4.1.0` execution:** Do not rely on system Python having `mujoco` installed. Run MuJoCo and RL scripts via `uv run --no-project` (using each script's PEP 723 header or `--with mujoco==4.1.0`). When `myo-sim==0.2.5` is included, `mujoco==4.1.0` must be pinned via `[tool.uv] override-dependencies = ["mujoco==4.1.0"]` because `myo-sim` declares `mujoco<4`.
- **Headless Linux rendering:** In containers without X11/Vulkan (`DISPLAY` unset), set `MUJOCO_GL=osmesa` before invoking `mujoco.Renderer` or showcase renders (`libOSMesa.so.8` software rendering).
- **GPU vs. CPU split:** Local Linux dev containers run CPU MuJoCo checks (`mujoco.batch`, `mujoco.rollout`, and `mujoco_warp` on `cpu` device; `mujoco.mjx` is not bundled in `mujoco==4.1.0`). CUDA PPO training runs on Windows RTX 3080 via `rl/train_rtx3080.ps1`. Keep `rl/train_rtx3080.ps1` flags, PEP 723 dependencies, and PowerShell 5.1 compatibility synchronized with `rl/train_ppo.py` and `rl/export_policy.py`.

## 4. Text and Working-Tree Hygiene

- **Pure ASCII and zero host paths:** New or modified docs, scripts, manifests, XML/OBJ assets, and tests must satisfy `raw.isascii() == True` and contain zero host-specific absolute paths (no root workspace, home, user, or Windows drive-letter paths). Use repo-relative paths or placeholders (`<repo_root>`, `<workspace_root>`, `<skill_dir>`, `<artifact_dir>`).
- **No binary render clutter:** Keep `.mp4`/`.png` verification renders in `<artifact_dir>` or temporary directories outside git. `MUJOCO_LOG.TXT` is gitignored; delete any stray `MUJOCO_LOG.TXT` before finishing.
- **Documentation sync:** Preserve existing CLI counts (`"fifteen"` in `README.md`), SHA-256 pin totals (`55/55` across the three manifests), Stage 2 subsystem evidence ledgers (`audit-subsystem-evidence`), and Anthro-01 spec / intake checks. See `docs/antigravity-workflow-playbook.md` for slash-command and skill workflows.

## 5. Mandatory Pre-Completion Verification

Run from `<repo_root>` before claiming completion on any change:

```sh
# 1. Core stdlib unit suite (expect 0 regressions)
PYTHONPATH=src python3 -B -m unittest discover -s tests

# 2. Portfolio link audits (expect exit 0, mismatched: [])
PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/portfolio-links.json --workspace ..
PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/wave2-portfolio-links.json --workspace ..
PYTHONPATH=src python3 -B -m humanoid_robotics audit-links interfaces/wave4-portfolio-links.json --workspace ..

# 3. Canonical Anthro-01 byte-for-byte determinism & spec/intake/Stage-2 audits
uv run --no-project tools/anthro/build_anthro_model.py check
PYTHONPATH=src python3 -B -m humanoid_robotics audit-anthro-specs robots/anthro-01/profile.json
PYTHONPATH=src python3 -B -m humanoid_robotics audit-settlement-run experiments/settlement_runs/
PYTHONPATH=src python3 -B -m humanoid_robotics audit-subsystem-evidence robots/anthro-01/subsystem-evidence.json robots/pocket-pal/subsystem-evidence.json

# 4. Anthro-01 MuJoCo 4.1.0 model, benchmark, & RL suites (when touching robots/anthro-01/, tools/anthro/, benchmarks/, or rl/)
uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m unittest tests.test_anthro_model tests.test_benchmarks -v
uv run --no-project --with mujoco==4.1.0 --with gymnasium --with numpy python3 -B -m unittest tests.test_anthro_rl -v

# 5. Working tree hygiene
git status -sb
```
