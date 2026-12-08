# Anthro-01 Reinforcement Learning Scaffold

This personal hobby and learning scaffold provides a Gymnasium environment,
normative kinematic gait generator, Stable-Baselines3 PPO trainer, and
deterministic JSON MLP policy exporter for the **Anthro-01** anatomical
musculoskeletal digital concept (`416` Hill-type muscles, `123` joints, `51`
polynomial joint couplings, compiled from `myo-sim==0.2.5` `myofullbody` under
MuJoCo `4.1.0`).

Development is AI-assisted; agent-run smoke runs, physics checks, and generated
artifacts are tracked separately from policies personally trained or reviewed
by the owner. Anthro-01 remains strictly simulation-only
(`physical_operation_authorized: false`, `manufacturing_release: false`).

> **Honest status of checked-in smoke policy:**
> `robots/anthro-01/policies/smoke_untrained.json` is an **untrained 2,000-step
> CPU pipeline smoke check** (`"quality": "smoke_untrained"`). It does **NOT**
> stand or walk stably. It exists exclusively to verify end-to-end PPO training,
> `VecNormalize` export, JSON weight serialization, and cross-runtime inference
> parity (Python stdlib, NumPy/PyTorch, and downstream browser WASM workers).

## Module overview

The core `humanoid_robotics` package stays stdlib-only (`dependencies = []` in
`pyproject.toml`). Pure-stdlib modules in `rl/` run with plain `python3`, while
simulation and training scripts declare isolated PEP 723 dependencies executed
via `uv run --no-project`:

| File | Dependencies | Role |
| :--- | :--- | :--- |
| `rl/reference_gait.py` | Pure stdlib | Deterministic normative motion curves (`stand_neutral`, `idle_breathing`, `walk`, `work_reach`) and hand postures (`open`, `power_grasp`, `pinch`, `point`) respecting all joint limits and all 51 equality couplings. |
| `rl/anthro_env.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`) | `AnthroEnv(gymnasium.Env)` on `robots/anthro-01/model/anthro01_physics.xml` supporting `stand_balance`, `track_reference_gait` with configurable joint-group imitation MSE weights (`imitation_group_weights`), optional `pelvis_weld_stand=True`, and optional `render_mode="rgb_array"`. |
| `rl/batch_rollout.py` | PEP 723 (`mujoco==4.1.0`, `numpy`) | Multi-threaded float64 CPU policy evaluation via `mujoco.batch.Batch` (`evaluate_policy_batch`) and open-loop stateless rollouts via `mujoco.rollout.rollout` (`run_stateless_rollout`), with `--pelvis-weld-stand` and `--terminate-on-collapse` parity options. |
| `rl/parity_mjwarp.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `numpy`) | Stage-by-stage Level 1 (`mj_forward` vs `mjw.forward`) and Level 2 (`mj_step` vs `mjw.step`) float64-vs-float32 physics parity harness with overflow checks and normalized bounds. |
| `rl/benchmark_mjwarp_scaling.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `numpy`) | MJWarp `nworld` throughput and scaling benchmark (`humanoid-robotics/anthro-mjwarp-scaling/1`) for CPU smoke checks and RTX 3080 `--device cuda` / `--use-cuda-graph` sweeps. |
| `rl/train_ppo.py` | PEP 723 (+ `stable-baselines3`, `torch`) | Multi-env PPO trainer (`DummyVecEnv` / `SubprocVecEnv`, `VecNormalize`, periodic checkpointing, `--resume-model` / `--resume-vecnorm` continuation, `--imitation-weights`, JSON policy + 3-case parity fixture export). |
| `rl/export_policy.py` | Pure stdlib (+ lazy `numpy`/`torch`) | Schema validator, `humanoid-robotics/anthro-policy/1` JSON exporter, pure-Python `infer_policy_stdlib`, NumPy `infer_policy_numpy`, and parity fixture builder. |
| `rl/train_rtx3080.ps1` | PowerShell 5.1 / 7+ | Windows one-command launcher tailored for an RTX 3080 Laptop GPU (16 GB VRAM / 8-core CPU / 64 GB RAM): runs CUDA preflight, launches `rl/train_ppo.py` (with resume and hyperparameter controls), exports via `rl/export_policy.py`, verifies PyTorch/NumPy/stdlib parity, and optionally runs `rl/batch_rollout.py` evaluation (`-RunBatchEval`). |

## Smoke check and local test commands

```sh
# 1. Pure stdlib test suite (validates checked-in smoke policy, parity fixture, and reference gait)
PYTHONPATH=src python3 -m unittest discover -s tests

# 2. Full RL/MuJoCo test suite including gymnasium check_env on both tasks
uv run --no-project --with mujoco==4.1.0 --with gymnasium --with numpy \
  python3 -m unittest tests.test_anthro_rl -v

# 3. Export deterministic normative reference clips for kinematic playback
python3 rl/reference_gait.py --export-json rl/runs/anthro_reference_clips.json

# 4. Reproduce the 2,000-step CPU smoke artifact
uv run --no-project rl/train_ppo.py \
  --task stand_balance --timesteps 2000 --n-envs 1 --device cpu \
  --seed 42 --net-arch 64,64 \
  --export-policy robots/anthro-01/policies/smoke_untrained.json \
  --export-parity-fixture robots/anthro-01/policies/smoke_untrained_parity_fixture.json \
  --quality-label smoke_untrained

# 5. Multi-threaded CPU batch evaluation and stateless rollout check (with optional --pelvis-weld-stand / --terminate-on-collapse)
uv run --no-project rl/batch_rollout.py \
  --policy robots/anthro-01/policies/smoke_untrained.json \
  --task stand_balance --n-envs 4 --steps 100 --nthread 2 --terminate-on-collapse --stateless-check

# 6. MuJoCo C (float64) vs MJWarp (float32) Level 1 & Level 2 parity check
uv run --no-project rl/parity_mjwarp.py --device auto --steps 10

# 7. MJWarp nworld throughput scaling benchmark (CPU smoke; use --device cuda --use-cuda-graph on RTX 3080)
uv run --no-project rl/benchmark_mjwarp_scaling.py --device cpu --nworlds 1,2 --warmup-steps 1 --steps 2 --json
```

## Joint-group imitation reward shaping (`track_reference_gait`)

`rl/anthro_env.py` partitions the `122` internal DOFs into four anatomical
groups (`legs`: 28, `trunk`: 18, `arms`: 32, `hands`: 44) so the `44` bilateral
finger/hand DOFs do not dominate whole-body locomotion imitation MSE. The
default group weights are `legs=4.0,trunk=2.0,arms=1.0,hands=0.1` (override via
`AnthroEnv(..., imitation_group_weights=...)`, `rl/train_ppo.py --imitation-weights`,
or `rl/train_rtx3080.ps1 -ImitationWeights`; pass `uniform` for legacy unweighted
MSE). Observation dimensions (`OBS_DIM=1515`), `ACTION_DIM=416`, and
`OBS_LAYOUT` are unchanged.

## Multi-threaded CPU batch evaluation and MJWarp parity

### `rl/batch_rollout.py` (`mujoco.batch` & `mujoco.rollout`)

`rl/batch_rollout.py` evaluates `humanoid-robotics/anthro-policy/1` JSON policies
across `n_envs` parallel float64 CPU `MjData` instances via `mujoco.batch.Batch`
(`evaluate_policy_batch`) and provides an open-loop `mujoco.rollout.rollout`
helper (`run_stateless_rollout`). It uses the exact `1515`-dimensional
observation layout shared with `AnthroEnv` and supports `--pelvis-weld-stand`
(matching `AnthroEnv(pelvis_weld_stand=True)` for upper-body bench checks) and
`--terminate-on-collapse` (freezing collapsed environments once pelvis `z < 0.45 m`
for `AnthroEnv` early-termination parity). Reports include `mean_com_z`,
`min_com_z`, `collapsed_envs`, `episode_lengths`, `mean_episode_length`,
bilateral foot touch duty cycles (`r_foot_duty_cycle`, `l_foot_duty_cycle`),
`steps_per_sec`, `all_finite`, honest policy `quality`, and
`simulation_only: true`.

### `rl/benchmark_mjwarp_scaling.py` (MJWarp `nworld` throughput benchmark)

`rl/benchmark_mjwarp_scaling.py` measures batched `mjw.step` throughput across a
sweep of `--nworlds` counts (`humanoid-robotics/anthro-mjwarp-scaling/1`),
checking overflow flags (`overflow_bits == 0`) and finite state outputs at every
point. On headless CPU containers, run a quick smoke check with
`--device cpu --nworlds 1,2 --warmup-steps 1 --steps 2`; on the Windows RTX 3080
host, sweep GPU throughput with:

```sh
uv run --no-project rl/benchmark_mjwarp_scaling.py \
  --device cuda --use-cuda-graph --nworlds 1,4,16,64,128 --warmup-steps 5 --steps 50
```

### `rl/parity_mjwarp.py` (`mujoco_warp` Level 1 & Level 2 parity)

`rl/parity_mjwarp.py` compares float64 CPU MuJoCo (`4.1.0`) against float32
`mujoco_warp` (`mjw.forward` and `mjw.step`) on
`robots/anthro-01/model/anthro01_physics.xml` (`416` Hill-type muscles, `424`
tendons, `51` polynomial equality couplings):

- **Overflow & buffer sizing:** `capacities(mjds)` sizes `nconmax >= max(64, 2 * max(d.ncon))`
  and `njmax >= max(512, 2 * max(d.nefc))`; `check_overflow(d)` inspects
  `nacon`, `nefc`, and `OverflowType` (excluding solver iteration caps).
- **Level 1 (`run_level1_forward_parity`):** Compares `mj_forward` vs
  `mjw.forward` using actuation conditioning and float32 CRB/actuator rounding
  bounds (`|mujoco - warp| / (atol + rtol * |mujoco| + extra_atol) <= 1.0`) across
  `xpos`, `xquat`, `ten_length`, `qfrc_passive`, `qfrc_actuator`, `qacc`, and
  foot touch sensors (`sensordata[318:322]`).
- **Level 2 (`run_level2_step_parity`):** Synchronizes full
  `mjSTATE_INTEGRATION` state via `mj_getState` -> `mjw.set_state` and compares
  batched 1-step `mj_step` vs `mjw.step` alongside a float32-perturbed CPU
  shadow baseline.

**Honest CPU / CUDA parity notes:**

- In headless Linux containers without an NVIDIA GPU/driver, `--device auto`
  selects Warp's `"cpu"` device (`warp-lang 1.20.0`, `mujoco-warp==4.1.0`);
  passing `--device cuda` raises a clear error until run on an NVIDIA GPU host.
  `mujoco.mjx` is not bundled in `mujoco==4.1.0`.
- On `anthro01_physics.xml` (CPU Warp `cpu` device), all required Level 1 fields
  (`xpos`, `xquat`, `ten_length`, `qfrc_passive`, `qfrc_actuator`, `qacc`,
  `sensordata_touch`) and Level 2 single-step transitions pass within normalized
  tolerance (`<= 1.0`). Sparse mass matrix `M` exhibits small (`~1.9e-5` max
  abs) differences on near-zero lumbar/root cross-coupling entries against the
  strict `atol=1e-8` threshold due to float32 `cdof`/`cinert` rounding, without
  exceeding tolerances on downstream `qacc_smooth` or `qacc`.

### Offscreen rendering in `AnthroEnv`

`AnthroEnv` defaults to `render_mode=None` and never mutates
`os.environ["MUJOCO_GL"]` on import. Passing `render_mode="rgb_array"`
lazily allocates a `mujoco.Renderer` inside `render()` (released in `close()`);
on headless Linux hosts, set `MUJOCO_GL=osmesa` (CPU) or `MUJOCO_GL=egl` (GPU)
before importing `mujoco` or launching Python.

## Workstation GPU training (RTX 3080 Laptop 16 GB VRAM / 64 GB RAM / 8-core i9)

Full musculoskeletal standing and gait training across 416 muscles typically
needs millions of simulation steps. The workflows below use 8 parallel CPU
MuJoCo workers (`SubprocVecEnv`) feeding PPO policy updates on CUDA, saving
checkpoints under gitignored `rl/checkpoints/` and `rl/runs/`. All trained
policies remain strictly simulation-only (`simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`) and
never authorize physical robot control.

### Windows one-command launcher (`rl/train_rtx3080.ps1`)

On Windows (PowerShell 5.1 or PowerShell 7+), `rl/train_rtx3080.ps1` runs
dependency and CUDA preflight checks, trains with `rl/train_ppo.py`, exports
a Motor-Lab-ready `humanoid-robotics/anthro-policy/1` JSON policy with
`rl/export_policy.py`, and verifies PyTorch, NumPy, and pure-stdlib/JS-schema
parity automatically.

It auto-detects `.venv\Scripts\python.exe`, `uv`, or `python` in that order.
For repeated CUDA runs on Windows, creating a persistent `.venv` once with the
PyTorch CUDA 12.4 wheel avoids re-resolving GPU dependencies (default PyPI on
Windows installs CPU-only `torch`):

```powershell
# Optional one-time Windows CUDA setup from the repository root
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe mujoco==4.1.0 gymnasium stable-baselines3 numpy
```

Copy-paste PowerShell launch examples (run from the repository root):

```powershell
# 1. Dry-run preview (prints resolved paths, preflight check, and exact commands without training)
.\rl\train_rtx3080.ps1 -DryRun

# 2. Standing balance on RTX 3080 (2,000,000 steps, 8 envs, CUDA -> robots/anthro-01/policies/trained_stand_balance.json)
.\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000000 -NEnvs 8

# 3. Reference gait tracking on RTX 3080 (5,000,000 steps, 8 envs, CUDA -> robots/anthro-01/policies/trained_track_reference_gait.json)
.\rl\train_rtx3080.ps1 -Task track_reference_gait -TotalTimesteps 5000000 -NEnvs 8

# 4. Resume a saved checkpoint with custom learning rate, weighted imitation, and post-export closed-loop batch evaluation
.\rl\train_rtx3080.ps1 -Task track_reference_gait -TotalTimesteps 2000000 -NEnvs 8 `
  -ResumeModel rl/runs/prev_run/final.zip -LearningRate 0.0001 `
  -ImitationWeights "legs=4.0,trunk=2.0,arms=1.0,hands=0.1" -RunBatchEval

# 5. Short CPU verification run (auto-labeled quality="smoke_short_run" because TotalTimesteps < 500000;
#    defaults to <RunDir>/smoke_<Task>.json or explicit -ExportOut rl/runs/... so throwaway runs never dirty tracked policies)
.\rl\train_rtx3080.ps1 -Task stand_balance -TotalTimesteps 2000 -NEnvs 1 -Device cpu -ExportOut rl/runs/smoke_local.json
```

Key launcher behaviors and options:

- **Honest auto-labeling (`-Quality`):** Omitting `-Quality` automatically sets
  `"trained_rtx3080"` when `-TotalTimesteps >= 500000` and `"smoke_short_run"`
  when `-TotalTimesteps < 500000`, so short verification runs are never
  mislabeled as full GPU policies.
- **Default paths:** Checkpoints and final SB3 artifacts save to gitignored
  `rl/runs/rtx3080_<Task>_<timestamp>` (override with `-RunDir`); policy JSON
  exports to `robots/anthro-01/policies/trained_<Task>.json` for full runs
  (`>= 500000` steps) or `<RunDir>/smoke_<Task>.json` for short runs (override
  with `-ExportOut`), paired with `*_parity_fixture.json`.
- **Automatic parity & optional closed-loop evaluation:** Unless
  `-SkipParityCheck` is passed, the launcher exports a 3-case parity fixture and
  verifies schema `humanoid-robotics/anthro-policy/1`, `1515 -> 416` dimensions,
  `physics_xml_sha256`, finite tensors, and `< 1e-5` agreement across PyTorch,
  NumPy, and pure-stdlib/JS-schema inference. Pass `-RunBatchEval` (with
  optional `-EvalEnvs`, `-EvalSteps`, `-EvalTerminateOnCollapse`) to run Step 4/4
  closed-loop float64 evaluation via `rl/batch_rollout.py`.
- **Hyperparameters & checkpoint resume:** `-Seed` (default `42`), `-Device`
  (`cuda` / `auto` / `cpu`), `-NetArch` (default `"256,256"`), `-NSteps`,
  `-BatchSize` (default `512`), `-LearningRate` (default `0.0003`),
  `-FrameSkip` (default `5`), `-MaxEpisodeSteps` (default `500`),
  `-ImitationWeights`, `-ResumeModel` (auto-loads sibling `.vecnorm.pkl` or
  `CheckpointCallback` `_vecnormalize_<N>_steps.pkl` unless `-ResumeVecNorm` is
  passed), `-CheckpointFreq` (default `100000`), and `-PelvisWeldStand`.

### Direct cross-platform CLI: standing balance (`stand_balance`)

```sh
uv run --no-project rl/train_ppo.py \
  --task stand_balance \
  --timesteps 2000000 \
  --n-envs 8 \
  --device cuda \
  --seed 42 \
  --net-arch 256,256 \
  --n-steps 1024 \
  --batch-size 512 \
  --checkpoint-dir rl/checkpoints/stand_balance \
  --checkpoint-freq 100000 \
  --save-model rl/runs/stand_balance/final.zip \
  --export-policy robots/anthro-01/policies/stand_balance_candidate.json \
  --export-parity-fixture robots/anthro-01/policies/stand_balance_candidate_parity_fixture.json \
  --quality-label trained_candidate
```

### Direct cross-platform CLI: reference gait tracking (`track_reference_gait`)

```sh
uv run --no-project rl/train_ppo.py \
  --task track_reference_gait \
  --timesteps 5000000 \
  --n-envs 8 \
  --device cuda \
  --seed 42 \
  --net-arch 256,256 \
  --n-steps 1024 \
  --batch-size 512 \
  --checkpoint-dir rl/checkpoints/track_reference_gait \
  --checkpoint-freq 200000 \
  --save-model rl/runs/track_reference_gait/final.zip \
  --export-policy robots/anthro-01/policies/walk_gait_candidate.json \
  --export-parity-fixture robots/anthro-01/policies/walk_gait_candidate_parity_fixture.json \
  --quality-label trained_candidate
```

### Rapid upper-body / bench test (`--pelvis-weld-stand`)

```sh
uv run --no-project rl/train_ppo.py \
  --task stand_balance --pelvis-weld-stand \
  --timesteps 200000 --n-envs 8 --device cuda --seed 42 --net-arch 128,128 \
  --save-model rl/runs/stand_weld/final.zip
```

### Resuming training from a saved checkpoint (`--resume-model` / `--resume-vecnorm`)

Continue any saved SB3 PPO run while preserving cumulative `num_timesteps`
(`reset_num_timesteps=False`) and `VecNormalize` observation/reward statistics
(if `--resume-vecnorm` is omitted, `rl/train_ppo.py` automatically loads a
sibling `<model_stem>.vecnorm.pkl` or SB3 `CheckpointCallback`
`<prefix>_vecnormalize_<N>_steps.pkl` when present):

```sh
uv run --no-project rl/train_ppo.py \
  --task track_reference_gait \
  --resume-model rl/runs/track_reference_gait/final.zip \
  --timesteps 2000000 --n-envs 8 --device cuda --learning-rate 1e-4 \
  --imitation-weights legs=4.0,trunk=2.0,arms=1.0,hands=0.1 \
  --save-model rl/runs/track_reference_gait_stage2/final.zip \
  --export-policy robots/anthro-01/policies/walk_gait_candidate.json \
  --quality-label trained_candidate
```

### Re-exporting a saved checkpoint offline

Any saved SB3 `.zip` checkpoint and paired `.vecnorm.pkl` file can be exported
to JSON and a 3-case parity fixture without re-running training:

```sh
uv run --no-project --with mujoco==4.1.0 --with gymnasium --with stable-baselines3 --with numpy --with torch \
  python3 rl/export_policy.py \
  --sb3-model rl/runs/stand_balance/final.zip \
  --vecnorm rl/runs/stand_balance/final.vecnorm.pkl \
  --policy-json robots/anthro-01/policies/stand_balance_candidate.json \
  --export-parity-fixture robots/anthro-01/policies/stand_balance_candidate_parity_fixture.json \
  --task stand_balance \
  --quality-label trained_candidate
```

### Loading exported policies into Living Settlement Sim Motor Lab & Local Settlement Hub

Once `rl/train_rtx3080.ps1` (or `rl/export_policy.py`) writes an exported
`humanoid-robotics/anthro-policy/1` JSON file (for example
`robots/anthro-01/policies/trained_stand_balance.json`), you can test it in
two ways:

1. **Direct Motor Lab load (zero cloud upload):** Open Living Settlement Sim's
   **Motor Lab**, click **`"Load Policy JSON..."`**, and select your local
   `.json` file. Motor Lab validates the schema
   (`humanoid-robotics/anthro-policy/1`), `1515 -> 416` dimensions,
   `physics_xml_sha256`, and finite float32 weights entirely client-side in
   your browser with zero cloud upload.
2. **Local Settlement Hub or sibling repo sync:** Copy the exported `.json`
   (and optional `*_parity_fixture.json`) into your Local Settlement Hub policy
   directory, or (after validating with `python3 -m unittest tests.test_anthro_rl -v`)
   sync the model and policy artifacts into the sibling `living-settlement-sim`
   repository via its `tools/sync_humanoid_model.py` helper (targeting
   `project/data/anthro/`), verify the `physics_xml_sha256` field matches the
   synced `anthro01_physics.xml`, and run the settlement browser-worker parity
   tests.

## Observation layout (`obs_dim = 1515`)

`AnthroEnv` and downstream JS WASM workers construct the exact same 1,515-float
observation vector documented in every exported policy's `obs_layout` array:

| Slice name | Offset | Length | Source in MuJoCo `MjData` | Notes |
| :--- | ---: | ---: | :--- | :--- |
| `qpos_no_root_xy` | `0` | `127` | `data.qpos[2:129]` | Root height `z`, scalar-first root quaternion `(w,x,y,z)`, and 122 internal joint coordinates (omits root `x, y`). |
| `qvel` | `127` | `128` | `data.qvel[0:128]` | All 128 generalized velocities. |
| `actuator_length` | `255` | `416` | `data.actuator_length[0:416]` | Musculotendon lengths for all 416 actuators. |
| `actuator_velocity` | `671` | `416` | `data.actuator_velocity[0:416]` | Musculotendon lengthening velocities for all 416 actuators. |
| `act` | `1087` | `416` | `data.act[0:416]` | Hill-type muscle activation states for all 416 actuators. |
| `com_state` | `1503` | `4` | `[subtree_com[1][2], subtree_linvel[1][0..2]]` | Body 1 (`Full Body`). Call `mj_subtreeVel(model, data)` first (or compute the identical mass-weighted average (sum divided by `model.body_subtreemass[1]`) of `cvel_lin + cross(cvel_ang, xipos - subtree_com[1])` over bodies `1..103`). |
| `feet_state` | `1507` | `6` | `[calcn_r.z, calcn_l.z, toes_r.z, toes_l.z, r_contact, l_contact]` | Body IDs: `calcn_r=95`, `calcn_l=101`, `toes_r=96`, `toes_l=102`. Contact flags use declarative touch sensors: `1.0` if `(sensordata[318] + sensordata[319]) > 1.0` (`r_foot` + `r_toes`) and `(sensordata[320] + sensordata[321]) > 1.0` (`l_foot` + `l_toes`), else `0.0`. |
| `phase_sincos` | `1513` | `2` | `[sin(2*pi*phase), cos(2*pi*phase)]` | Periodic gait phase in `[0, 1)`; fixed at `phase=0.0` (`[0.0, 1.0]`) for `stand_balance`. |

## Policy JSON schema (`humanoid-robotics/anthro-policy/1`)

Each exported JSON policy is self-contained pure ASCII and executes
deterministically with zero ML framework dependencies:

- `schema`: `"humanoid-robotics/anthro-policy/1"`
- `robot_id`: `"anthro-01"`
- `physics_xml_sha256`: SHA-256 hex digest of `robots/anthro-01/model/anthro01_physics.xml`
- `task`: `"stand_balance"` or `"track_reference_gait"`
- `quality`: quality tag (`"smoke_untrained"`, `"trained_candidate"`, etc.)
- `training_steps`: integer total environment timesteps trained
- `seed`: integer PRNG seed used during training
- `obs_dim`: `1515`
- `action_dim`: `416`
- `obs_layout`: ordered slice metadata array matching the table above
- `obs_mean`: length-`1515` float list
- `obs_std`: length-`1515` float list (floored at `1e-6`)
- `obs_clip`: float clip bound (default `10.0`)
- `layers`: ordered list of `{name, in_dim, out_dim, activation, weight_f32_b64, bias_f32_b64}`:
  - `weight_f32_b64`: base64-encoded little-endian IEEE-754 float32 matrix in row-major `[out_dim, in_dim]` layout (`out_dim * in_dim * 4` bytes decoded)
  - `bias_f32_b64`: base64-encoded little-endian IEEE-754 float32 vector (`out_dim * 4` bytes decoded)
  - `activation`: `"tanh"`, `"relu"`, or `"linear"`
- `action_squash`: `"clip_0_1"` (`min(1.0, max(0.0, y))`)
- `disclaimer`: explicit simulation-only and quality statement

### Exact inference equation

1. Normalize: `x[i] = clamp((obs[i] - obs_mean[i]) / max(obs_std[i], 1e-6), -obs_clip, obs_clip)`
2. For each layer: `y = activation(W @ x + b)`, `x = y`
3. Squash: `action[j] = clamp(x[j], 0.0, 1.0)` for `j in 0..415`

## Upstream software and attribution

- `MyoHub/myo_sim` (`myo-sim==0.2.5`, Apache-2.0): anatomical model (`myofullbody`); see `NOTICE` and `LICENSES/Apache-2.0-myosim.txt`.
- MuJoCo `4.1.0` (Apache-2.0), Gymnasium (MIT), Stable-Baselines3 (MIT), NumPy (BSD-3-Clause), and PyTorch (BSD-3-Clause).
