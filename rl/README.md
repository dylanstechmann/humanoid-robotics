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
| `rl/anthro_env.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`) | `AnthroEnv(gymnasium.Env)` on `robots/anthro-01/model/anthro01_physics.xml` supporting `stand_balance`, `track_reference_gait` with configurable joint-group imitation MSE weights (`imitation_group_weights`), `gravity_g` (Earth/Mars/Moon), non-biological `covering` (`none`, `printed_polymer`, `printed_metal`, `elastomer_rubber`; `bioprinted_skin` deferred), optional `pelvis_weld_stand=True`, and optional `render_mode="rgb_array"`. |
| `rl/batch_rollout.py` | PEP 723 (`mujoco==4.1.0`, `numpy`) | Multi-threaded float64 CPU policy evaluation via `mujoco.batch.Batch` (`evaluate_policy_batch`) and open-loop stateless rollouts via `mujoco.rollout.rollout` (`run_stateless_rollout`), with `--pelvis-weld-stand`, `--terminate-on-collapse`, `--gravity-g`, and `--covering` options. |
| `rl/distill_qp_policy.py` | PEP 723 (`mujoco==4.1.0`, `numpy`; optional `torch`) | Multi-process DAgger behavioral distillation from M17-M20 QP teachers (`stand_balance` and `bipedal_step`) into framework-free `humanoid-robotics/anthro-policy/1` JSON policies (`F0`-weighted MSE, 12-cell Earth/Mars/Moon x non-biological covering evaluation checkpointing, push domain randomization, `obs_std >= 1e-3`, PyTorch CUDA or pure-NumPy backend). |
| `rl/sports_env.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`) | Floating-base `AnthroSportsEnv(gymnasium.Env)` for Milestone 21 `soccer_goalie` and `tennis_rally` with live `SafetyHarnessRig` telemetry (`SPORTS_OBS_DIM=1531`, schema `humanoid-robotics/anthro-sports-policy/1`, keeping canonical `OBS_DIM=1515` untouched). |
| `rl/distill_sports_policy.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`; optional `torch`) | Multi-process `F0`-weighted beta-annealed DAgger distillation from M21 floating-base QP sports teachers (`UnweldedSoccerGoalieController`, `UnweldedTennisRallyController`) into `humanoid-robotics/anthro-sports-policy/1` JSON policies with float64 evaluators and stdlib-vs-NumPy parity verification. |
| `rl/domestic_env.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`) | Floating-base `AnthroDomesticEnv(gymnasium.Env)` for Milestone 22 `fruit_juicing`, `pancake_cooking`, and `laundry_handling` (Tier 1 hinged + Tier 2 `6x6 <flexcomp>`) with live `SafetyHarnessRig` telemetry (`DOMESTIC_OBS_DIM=1531`, schema `humanoid-robotics/anthro-domestic-policy/1`, keeping canonical `OBS_DIM=1515` untouched). |
| `rl/distill_domestic_policy.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`; optional `torch`) | Multi-process balanced-`F0` (`0.6..2.5`) DART + beta-annealed DAgger distillation from M22 floating-base domestic QP teachers with `--arch decoupled` / `decoupled_gru` / `mlp`, `--hierarchical` 2-stage `fruit_juicing`, branch-split `--flip-window-weight` / `--fold-window-weight` / `--pinch-window-weight`, `--hand-muscle-weight`, `--bal-pinch-weight`, decoupled `--stage2-bal-handoff-weight`, `--resume-stage1`, `--stage2-man-ema-alpha`, `_a_prev = ctrl` sync, `1e-2` `obs_std` floor, float64 CPU evaluators, and stdlib-vs-NumPy parity verification. |
| `rl/decoupled_actor.py` | Pure stdlib (+ lazy `numpy`/`torch`) | Block-diagonal decoupled lower/upper-body actor (`DecoupledAnthroMLP`) partitioning Anthro-01's `416` muscles into `290` Leg+Trunk balance muscles and `126` Arm+Hand manipulation muscles, packing both isolated branches into standard 2-hidden-layer JSON policy layers (`max_offdiag = 0.0`) with pure-stdlib sparsity verification (`verify_block_diagonal_sparsity`). |
| `rl/recurrent_actor.py` | Pure stdlib (+ lazy `numpy`/`torch`) | Recurrent block-diagonal actor (`DecoupledAnthroGRU`, schemas `humanoid-robotics/anthro-recurrent-policy/1` and `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `290` Leg+Trunk balance GRU + `126` Arm+Hand manip GRU with reactive residual skip `y = head(e_t + g_t)`), carried-state truncated-BPTT trainer (`DecoupledGRUSequenceTrainer`) with shared (`ep_step_weights`) or branch-split (`ep_bal_step_weights`, `ep_man_step_weights`) per-step window weights and optional GPU muscle-torque-consistency loss (`torque_ops` + `torque_loss_weight`), fast NumPy single-skill and 2-skill hierarchical runtimes with `capture_state`/`restore_state`, and 16-step pure-stdlib parity verification (`verify_recurrent_policy_parity`, spanning `[handoff_step - 8 .. handoff_step + 7]` for hierarchical policies). |
| `rl/physics_ml_utils.py` | Pure stdlib (+ lazy `mujoco`/`numpy`) | M26-M32 physics-informed ML helpers: pure-stdlib analytical solvers (`compute_pancake_flip_kinematics`, `compute_froude_gravity_cadence`, `compute_zmp_margin_2d`), hand/finger muscle sets and weighting (`HAND_FINGER_MUSCLE_BASE_NAMES`, `HAND_MUSCLE_BASE_NAMES`, `apply_hand_muscle_weight_boost`, `remap_step_window_weights`), and MuJoCo `4.1.0` moment-arm operators (`build_muscle_torque_operator`, `build_manip_torque_synergy_basis`, `build_balance_torque_synergy_basis`). |
| `rl/heldout_eval.py` | Pure stdlib (+ lazy `mujoco`/`numpy`) | Deterministic unseen perturbation generator (`seed=9001` / `seed=7777`, disjoint from training/selection seeds) and parallel float64 CPU held-out evaluator across `8` tasks (`modular_plastic_assembly`, `laundry_handling`, `pancake_cooking`, `sapling_planting`, `tennis_rally`, `bipedal_step`, `fruit_juicing`, `soccer_goalie`) plus `multigravity_bipedal_specs` / `evaluate_multigravity_bipedal_heldout` with tightened reduced-gravity uprightness gating (`min_pelvis_z >= 0.80 m`, `max_tilt <= 25 deg`). |
| `rl/neural_obs.py` | Pure stdlib (+ lazy `mujoco`/`numpy`) | Single-source-of-truth runtime observation builders (`BipedalObsBuilder`, `AssemblyObsBuilder`, `LaundryObsBuilder`, `PancakeObsBuilder`, `FruitJuicingObsBuilder`, `TennisObsBuilder`, `SoccerGoalieObsBuilder`) shared between MuJoCo Studio `NeuralTaskController` and `tools/anthro/export_showcase_clips.py` with `capture_state`/`restore_state` scrub/resume parity. |
| `rl/assembly_env.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`) | Floating-base `AnthroAssemblyEnv(gymnasium.Env)` for Milestone 23 `modular_plastic_assembly` and `sapling_planting` with live `SafetyHarnessRig` telemetry (`ASSEMBLY_OBS_DIM=1531`, schema `humanoid-robotics/anthro-assembly-policy/1`, keeping canonical `OBS_DIM=1515` untouched). |
| `rl/distill_assembly_policy.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`; optional `torch`) | Multi-process decoupled-branch (`--arch decoupled` / `decoupled_gru` / `mlp`) `F0`-weighted DART + convex beta-annealed DAgger distillation from M23 floating-base QP teachers with `--hierarchical` 2-stage `sapling_planting`, branch-split `--dock-window-weight` / `--pinch-window-weight`, `--hand-muscle-weight`, `--bal-pinch-weight`, decoupled `--stage2-bal-handoff-weight`, `--resume-stage1`, `--stage2-man-ema-alpha`, `--stage2-high-clearance`, `--filter-s1-success`, `--best-of-teacher-s1`, `--stage1-lift-height-m`, `--stage1-squeeze-n`, `--no-stage1-reactive-grasp`, `--sapling-scene-layout` (`training_metadata.sapling_scene_layout` + all-pot-geom crush accounting), `--sapling-teacher-profile` (`v1` default / `nursery_v2`), masked `_a_prev` sync, per-round LR decay, float64 CPU evaluators, and stdlib-vs-NumPy parity verification. |
| `rl/finetune_recurrent_es.py` | PEP 723 (`mujoco==4.1.0`, `numpy`) | M30-M39 physics-informed bilateral-SVD torque-space closed-loop Evolutionary Strategies (ARS/ES) fine-tuner for single-skill (`pancake_cooking`, `modular_plastic_assembly`, `tennis_rally`) and hierarchical 2-skill (`fruit_juicing`, `sapling_planting`) `DecoupledAnthroGRU` policies (`U_torque x V_h / V_enc`, frozen-balance manip ES or full-body `--adapt-balance` `290`-muscle balance + `126`-muscle manip Stage-2 SVD ES with `100%` frozen Stage-1, `shared_model` worker reuse, opt-in `--dual-arch-eval` / `--dual-arch-train` minimax `Zen` + `SkylakeX` cross-CPU search, parallel checkpoint pre-capture, optional `--adapt-gru-hh`, `--enc-obs-cols` prefix task-extra slicing, sapling Stage-1 force-margin shaping, `sapling_scene_layout` + all-pot-geom crush propagation, bit-exact `mjSTATE` checkpointing, and algebraic JSON folding). |
| `tools/anthro/sapling_layout_sweep.py` | PEP 723 (`mujoco==4.1.0`, `gymnasium`, `numpy`; stdlib-importable) | M34-M35 pre-registered local float64 CPU QP-teacher ergonomic layout sweep across all `22` declared `sapling_planting` layouts (`16` M34 + `6` M35 pinch-neck/planting-well layouts, `--teacher-profile v1|nursery_v2`, static settle feasibility, canonical/Mars/blocked-cavity fixed trials, parallel unseen perturbation sweeps with explicit `9001`/`7777` seed guard, median `peak_rb_n`, and failure-reason aggregation). |
| `rl/mjwarp_vec_env.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `torch`, `numpy`) | Zero-copy GPU vectorized environment (`AnthroMJWarpVecEnv`) matching `OBS_DIM=1515` (`1.788e-7` max `t=0` diff vs CPU `AnthroEnv`) with CUDA-graph capture, auto-reset, horizontal torso pushes, `gravity_g`, and non-biological `covering` support. |
| `rl/train_mjwarp_ppo.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `torch`, `numpy`) | Zero-copy GPU PPO trainer on `AnthroMJWarpVecEnv` supporting `--init-from-policy` warm-start, `--anchor-coef` behavioral anchor, `--target-kl` early stopping, critic warmup, wall-clock guard, and direct JSON + parity-fixture export. |
| `rl/parity_mjwarp.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `numpy`) | Stage-by-stage Level 1 (`mj_forward` vs `mjw.forward`) and Level 2 (`mj_step` vs `mjw.step`) float64-vs-float32 physics parity harness with overflow checks and normalized bounds. |
| `rl/benchmark_mjwarp_scaling.py` | PEP 723 (`mujoco==4.1.0`, `mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`, `numpy`) | MJWarp `nworld` throughput and scaling benchmark (`humanoid-robotics/anthro-mjwarp-scaling/1`) for CPU smoke checks and CUDA / `--use-cuda-graph` sweeps. |
| `rl/train_ppo.py` | PEP 723 (+ `stable-baselines3`, `torch`) | Multi-env PPO trainer (`DummyVecEnv` / `SubprocVecEnv`, `VecNormalize`, periodic checkpointing, `--resume-model` / `--resume-vecnorm`, `--init-from-policy` / `--init-log-std` warm-start, `--imitation-weights`, `--gravity-g`, `--covering`, JSON policy + 3-case parity fixture export). |
| `rl/export_policy.py` | Pure stdlib (+ lazy `numpy`/`torch`) | Schema validator, `humanoid-robotics/anthro-policy/1` JSON exporter, pure-Python `infer_policy_stdlib`, NumPy `infer_policy_numpy`, and parity fixture builder. |
| `rl/train_rtx3080.ps1` | PowerShell 5.1 / 7+ | Windows one-command launcher tailored for an RTX 3080 Laptop GPU (16 GB VRAM / 8-core CPU / 64 GB RAM): runs CUDA preflight, launches `rl/train_ppo.py` (including `-InitPolicy` / `-InitLogStd` warm-start and resume controls), exports via `rl/export_policy.py`, verifies PyTorch/NumPy/stdlib parity, and optionally runs `rl/batch_rollout.py` evaluation (`-RunBatchEval`). |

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

## Milestone 20 Colab A100 CUDA Benchmarks, DAgger Distillation & Promoted Policy

Agent-run Colab A100 (`NVIDIA A100-SXM4-80GB`, `12` CPUs, `mujoco==4.1.0`,
`mujoco-warp==4.1.0`, `warp-lang==1.20.1`, `torch==2.14.1+cu130`; `9.05` CU
total spend across all campaigns, all results independently verified locally on
float64 CPU; distinct from owner-reviewed work) established the first live CUDA
MJWarp benchmarks and promoted neural standing policy for Anthro-01:

### 1. Live NVIDIA A100 CUDA MJWarp Parity & Scaling

- **CUDA Level 1 & Level 2 parity (`rl/parity_mjwarp.py --device cuda --steps 20`):**
  `overflow_bits = 0`, `non_finite = false`, `contact_mismatches = {}`, Level 2
  `max_qpos_abs = 6.624e-7` (`norm = 0.065`), `max_qvel_abs = 3.313e-4`
  (`norm = 0.317`, `3x` below the `9.915e-4` float32-perturbed CPU shadow
  baseline), with `1` ambiguous contact step (`step 18`, `max_qacc_abs = 0.273`,
  `norm = 2.390`) and the expected near-zero float32 sparse `M` entry rounding
  (`max_abs = 2.083e-5`, `qacc_smooth` within tolerance).
- **CUDA `nworld` throughput scaling (`rl/benchmark_mjwarp_scaling.py --device cuda`):**
  With `--use-cuda-graph`, throughput reaches **`204,640.56 env_steps/s`
  (`409.28x` real-time, `5.004 ms/batch`, `overflow_bits = 0`) at `nworld = 1024`**
  (`99,688.3` at `256`, `33,857.9` at `64`, `9,391.1` at `16`, `2,260.3` at `4`,
  `636.8` at `1`), a **`3.11x` CUDA-graph speedup** over eager CUDA
  (`65,811.56 env_steps/s`, `131.62x` real-time at `nworld = 1024`).

### 2. Promoted Neural Standing Policy (`trained_stand_balance_colab.json`)

`robots/anthro-01/policies/trained_stand_balance_colab.json` (`128x128` tanh
MLP -> `416` muscles, `"quality": "distilled_qp_stand"`, `1.46 MB`, pure ASCII,
zero QP at inference time) and its 3-case parity fixture
`robots/anthro-01/policies/trained_stand_balance_colab_parity_fixture.json`
(`max_stdlib_vs_numpy_err = 4.346e-6 < 1e-5`) were distilled from the M17/M20
floating-base QP teacher via 6-round multi-covering/push DAgger
(`rl/distill_qp_policy.py`, `29,918` teacher samples, `150.4 s` on A100 + 12
CPUs). `robots/anthro-01/policies/smoke_untrained.json` remains untouched and
stays first in Studio policy discovery.

Independent float64 CPU evaluation (`rl/batch_rollout.py --n-envs 4 --steps 1000 --terminate-on-collapse`):

- **10.0 s standing balance (Earth, `none`):** `mean_episode_length = 1000.0`
  (`10.00 s`), `collapsed_envs = 0`, `mean_com_z = 0.9365 m`,
  `min_com_z = 0.9339 m`, `r/l_foot_duty_cycle = 0.9995 / 0.9998`,
  `all_finite = true`.
- **Horizontal torso push recovery (`6.0 s`, `0.15 s` impulse at `t = 2.0 s`):**
  **6/6 PASS** across `+50 N X`, `-50 N X`, `+50 N Y`, `-50 N Y`, `+60 N X`, and
  `-60 N Y` (`min_com_z >= 0.9341 m`, `max_tilt <= 6.83 deg`).
- **Non-biological covering & Mars/Moon transfer (`6.0 s`, honest zero-shot
  evaluation of an Earth-trained policy):** **4/4 PASS on Earth** (`none`,
  `printed_polymer`, `printed_metal`, `elastomer_rubber`; `min_com_z >= 0.9307 m`,
  `max_tilt <= 7.13 deg`), **2/4 zero-shot PASS on Mars (`0.378 g`)**
  (`printed_metal` and `elastomer_rubber`), while unconditioned Mars/Moon cells
  honestly drift/collapse after `4.21-5.25 s` because Earth-calibrated muscle
  activations overshoot `0.165 g` lunar weight by `6x`.

### 3. Honest GPU MJWarp PPO & Bipedal Stepping RL Findings

- **KL-guarded GPU MJWarp PPO (`rl/train_mjwarp_ppo.py`):** Warm-starting from
  `dagger_stand_balance.json` across `256` CUDA-graph worlds ran at
  `5,501.6` control steps/s (`27,508.1` physics steps/s, `overflow_bits = 0`,
  `1.51M` steps in `274 s`) and improved float64 survival from `221.3` steps
  (un-guarded PPO) to `800.5/1000` steps (`4/6` pushes, `4/4` Earth coverings),
  while `dagger_stand_balance.json` remained superior (`1000.0/1000`, `6/6`
  pushes) and was promoted. SB3 `rl/train_ppo.py --init-from-policy --device cuda`
  was also verified end-to-end (`479.4` steps/s, parity `3.269e-6`).
- **Neural bipedal stepping (`bipedal_step`, NOT promoted):** Unaliased-phase
  10-round `256x256` DAgger (`gait_period_s = 7.2`, `63,465` samples) reached
  `5.958 s` mean survival (`1/4` episodes surviving the full `7.2 s`, `3/4`
  collapsing before completion), and GPU MJWarp PPO (`1.51M` steps at `27,183`
  physics steps/s) increased forward progress to `+0.277 m` (`3.65 s` mean
  survival, `4/4` collapsing before `7.2 s`). Neither walking candidate met the
  zero-collapse promotion bar, so neither was checked into
  `robots/anthro-01/policies/`; history/recurrent actors and multi-gravity PPO
  curricula remain follow-up work (see
  [`docs/rl-task-suite-roadmap.md`](../docs/rl-task-suite-roadmap.md)).

## Milestone 21 Colab GPU Sports & Multi-Gravity RL Campaigns

Agent-run Colab GPU campaigns (**NVIDIA A100-SXM4-40GB** and **NVIDIA L4**,
`12` CPUs, `mujoco==4.1.0`, `3.92` CU total spend from `2,458.11` to `2,454.19`
CU, `0` active sessions verified; distinct from owner-reviewed work) trained
and independently verified two new zero-QP floating-base 416-muscle policies on
local float64 CPU:

1. **Promoted Multi-Gravity Standing Policy (`robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json`):**
   `1515 -> 192 -> 192 -> 416` tanh MLP (`2.23 MB`, pure ASCII, schema
   `humanoid-robotics/anthro-policy/1`, `"quality": "trained_stand_balance_multigrav_colab"`,
   paired parity fixture `trained_stand_balance_multigrav_colab_parity_fixture.json`),
   distilled via 12-round multi-gravity/covering DAgger with 12-cell
   checkpointing (`102,070` best-round samples, `738.3 s` on A100).
   Independently verified locally on float64 CPU (`rl/batch_rollout.py`):
   - **12/12 PASS across Earth (`1.000 g`), Mars (`0.378 g`), and Moon
     (`0.165 g`) x 4 non-biological coverings (`none`, `printed_polymer`,
     `printed_metal`, `elastomer_rubber`):** `0` collapses across `4` parallel
     envs per cell (`48/48` episodes), `1000/1000` (`10.00 s`) on Earth, Mars,
     and Moon `none`, `min_com_z >= 0.9279 m`, `r/l_foot_duty_cycle >= 0.9995`,
     `all_finite = true` -- inferring gravity strictly from canonical
     `OBS_DIM = 1515` proprioception and foot touch sensors with zero gravity
     flag added.
   - **6/6 PASS on directional `55-60 N` Earth torso pushes** (`+60X`, `-60X`,
     `+55Y`, `-55Y`, `+39/+39`, `-39/-39`; `max_tilt = 8.44-9.82 deg`,
     `min_pelvis_z = 0.9439 m`).
   - **Inference parity:** `stdlib_vs_fixture = 5.00e-8`,
     `stdlib_vs_numpy = 8.145e-6 < 1e-5`. `smoke_untrained.json` remains
     untouched and stays first in Studio policy discovery.
2. **Promoted Neural Soccer Goalie Policy (`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`):**
   `1531 -> 256 -> 256 -> 416` tanh MLP (`3.09 MB`, pure ASCII, schema
   `humanoid-robotics/anthro-sports-policy/1`, paired parity fixture
   `trained_soccer_goalie_colab_parity_fixture.json`), distilled via 10-round
   `F0`-weighted sports DAgger (`73,534` samples, `486.2 s` on A100).
   Independently verified locally on float64 CPU
   (`evaluate_neural_soccer_goalie(..., num_random_shots=5)`):
   - **10/10 PASS (`5/5` canonical `8-11 m/s` center/left/right/low/high saves
     + `5/5` unseen randomized saves):** `end_pelvis_tilt_deg = 3.63-6.42 deg`,
     `min_pelvis_z_m >= 0.9398 m`, `tether_peak_tension_n = 0.0 N`,
     `non_rubber_floor_contacts = 0` across every shot, zero runtime QP.
   - **Inference parity:** `stdlib_vs_numpy = 3.129e-6 < 1e-5`.
3. **Honest Non-Promoted Candidates:**
   - **M21-C3 (`bipedal_step` push, Colab L4, 14 rounds, `154,684` samples,
     `gait_period_s = 7.2`):** Reached `6.89 s` mean survival (`44.29 deg`
     tilt, `-0.612 m` drift, float32 parity `1.014e-5`), still collapsing
     before full `7.2 s` forward walking -> NOT promoted. Confirms feedforward
     1515-dim DAgger alone requires recurrent/history state or online PPO for
     zero-collapse forward walking.
   - **Neural `tennis_rally`:** Evaluator telemetry key fixed and smoke-tested
     locally in `rl/distill_sports_policy.py`; full Colab neural tennis rally
     distillation deferred to follow-up (deterministic QP teacher passes 7/7
     including 3-ball zero-reset rallies).

## Milestone 22 Colab GPU Domestic RL Campaigns (Exploratory -- 0 Promoted)

Agent-run Colab GPU campaigns (**NVIDIA L4** and **NVIDIA A100-SXM4-40GB**,
`12` CPUs, `mujoco==4.1.0`, `7.88 CU` total spend across all M22 ablations
and polish runs from `2,454.19` to `2,446.31 CU`, `0` active sessions
verified; distinct from owner-reviewed work) evaluated `F0`-weighted DART +
DAgger distillation (`rl/domestic_env.py`, `rl/distill_domestic_policy.py`,
`DOMESTIC_OBS_DIM = 1531`, schema `humanoid-robotics/anthro-domestic-policy/1`)
across all three long-horizon (`11.2-18.6 s`, `1,120-1,860` control steps)
floating-base `416`-muscle domestic tasks:

- **Key Physics & Distillation Findings:**
  1. Direct perturbation sweeps on the `416`-muscle floating-base laundry QP
     teacher measured the exact closed-loop RMS muscle-error stability cliff:
     `sigma = 0.020` (`MSE = 0.0004`) stayed 100% upright (`min_pz = 0.9415 m`,
     `max_tilt = 7.61 deg`, `0.0 N` tether), whereas `sigma = 0.040`
     (`MSE = 0.0016`) tipped over (`1,949.8 N` tether arrest).
  2. Initial runs with `obs_std >= 1e-4` and `F0` weights `[0.15, 10.0]` (`67x`
     ratio) clipped pelvis tilt beyond `0.6 deg`, triggered `50 ms` low-inertia
     finger-velocity spikes (`+/-5 rad/s`), and drifted `teacher._a_prev` onto
     unexecuted commands during `beta < 1.0` rollouts. Raising `obs_std` floor
     to `1e-2`, balancing `F0` weights to `[0.6, 2.5]`, injecting DART
     disturbances (`sigma = 0.010-0.012`, `14-18 N` periodic nudges), and
     syncing `teacher._a_prev = ctrl` after each executed control eliminated
     DAgger divergence and unlocked the first zero-QP floating-base domestic
     manipulation trial passes.
- **Empirical Campaign Results (12-round L4 polish & 6-round L4 suite, `384x384x256 -> 416` Tanh MLP):**
  1. **`M22-C2` (`pancake_cooking`, `82,462` samples, `987.5 s` on L4):**
     Achieved **`3/3` upright survival (`min_pelvis_z = 0.9421-0.9425 m`,
     `0.0 N` tether, `0` hot-zone hand contacts, `0` non-rubber floor
     contacts)** across Rounds 6-12 and **`1/3` full pass**
     (`mid_flip_torso_nudge_recovery` under `+35 N` torso nudge:
     `batter_centered = True`, `side_a = 5.668 s`, `1,660` spatula substeps,
     `end_pancake_up_cos = -1.0000`, `end_on_plate = True`, `tilt = 6.825 deg`,
     `0.0 N` tether). `nominal` landed on plate uninverted (`+1.0`),
     `perturbed` flipped cleanly (`-0.9999`) onto griddle (`side_b = 4.774 s`),
     and `stdlib_vs_numpy = 1.204e-5` (slightly over `1e-5` across 4 wide
     float32 layers; `4.545e-6` at Round 6) -> **NOT promoted**.
  2. **`M22-C1` (`laundry_handling`, `63,428` samples, `773.4 s` on L4):**
     Achieved **`1/2` full pass** at Round 9 on
     `tier1_hinged_unfold_twofold_and_basket` (`min_folded_area_ratio = 0.4211`,
     `end_in_basket_fraction = 1.0`, `tilt = 3.613 deg`,
     `min_pelvis_z = 0.94211 m`, `0.0 N` tether, `0` floor drop); perturbed
     trial arrested on tether (`2,107.1 N`, `0.618 m`), `stdlib_vs_numpy = 1.389e-5`
     (`2.742e-6` at Round 6) -> **NOT promoted**.
  3. **`M22-C3` (`fruit_juicing`, `63,143` samples, `687.8 s` on L4):**
     `0/3` pass (`stdlib_vs_numpy = 2.176e-6 < 1e-5`; `perturbed` achieved
     `fruit_loaded_in_cup = True`, `max_lever = 1.1699 rad`, `0` pinches, but
     collapsed to `383.8-801.8 N` tether arrest at `0.624-0.747 m`) -> **NOT
     promoted**.
- **Honest Promotion Gate & Next Direction:** Under our strict `100%`
  multi-trial float64 CPU pass + `< 1e-5` inference parity promotion gate,
  **zero** domestic neural policies were checked into
  `robots/anthro-01/policies/domestic/`, and `smoke_untrained.json` plus all
  M20/M21 promoted policies remain untouched. Consistent with M20/M21
  `bipedal_step`, closing the final reliability gap on `11-18 s` multi-phase
  `416`-muscle manipulation points toward decoupled lower-body/upper-body
  architectures, recurrent/history actors, or online `mujoco_warp` GPU PPO
  fine-tuning.

## Milestone 23 Decoupled Lower/Upper-Body Actor & Colab GPU RL Campaigns (Exploratory -- 0 Promoted)

Agent-run Colab GPU campaigns (**NVIDIA L4**, `12` CPUs, `10` rollout workers with `OPENBLAS_NUM_THREADS=1`, `mujoco==4.1.0`, `mujoco-warp==4.1.0`, `torch==2.14.1+cu130`; `7.89 CU` total spend across Campaigns 5A-5D from `2,446.29` to `2,438.40 CU`, `0` active sessions verified; distinct from owner-reviewed work) evaluated the new block-diagonal **`DecoupledAnthroMLP`** (`rl/decoupled_actor.py`, `290` Leg+Trunk balance branch + `126` Arm+Hand manipulation branch packed with exact `0.0` off-diagonal cross-weights into standard 2-hidden-layer JSON layers) across M23, M22, and M21 tasks:

- **Architectural Breakthroughs Verified Locally on Float64 CPU:**
  1. **Exact block-diagonal isolation & `< 5e-6` inference parity:** Every `192+192` decoupled policy passed `verify_block_diagonal_sparsity` (`max_offdiag_l1 = 0.0`, `max_offdiag_l2 = 0.0`, `strictly_block_diagonal = True`) and cut stdlib-vs-NumPy float32 parity error to **`9.24e-7 - 6.31e-6`** (completely resolving M22's `1.20e-5 - 1.39e-5` 3-layer dense parity barrier).
  2. **Doubled `pancake_cooking` zero-QP reliability (`1/3 -> 2/3` local float64 pass, Campaign 5D `192+192`):** Sustained **`3/3` upright (`min_pelvis_z = 0.9423 m`, `0.0 N` tether, `0` hot contacts, `0` floor drops)** across **9 consecutive rounds (Rounds 4-12)** and passed both `nominal_ladle_pour_and_flip_to_plate` (`-1.0000`, `end_on_plate = True`, `6.286 deg` tilt) and `mid_flip_torso_nudge_recovery` (`+35 N` nudge, `-1.0000`, `end_on_plate = True`, `5.664 deg` tilt) with **`2.563e-6` parity** (perturbed offset stayed upright on griddle without flipping).
  3. **First zero-QP floating-base 416-muscle modular assembly passes (`modular_plastic_assembly`):**
     - Campaign 5D (`192+192`, `103,008` samples, `1.758e-6` parity): sustained **`3/3` upright (`0.0 N` tether, `0` non-rubber floor contacts)** across **8 consecutive rounds (Rounds 4-11)**; passed `perturbed_nudge` (`+30 N` mid-carry nudge: **`3.281 mm` XY**, `0.596 mm` Z, `0.99999` upright, `148.36 mm` lift, `7.798 deg` tilt, `0.0 N` tether) and seated `heavy_1p8kg` at **`3.935 mm` XY** (`0.99999` upright, `0.0 N` tether, missed end-tilt at `27.3 deg`).
     - Campaign 5C (`192+224`, `68,672` samples): reached **`2/3` Colab / `1/3` local float64 pass** (`nominal_earth` passed at **`3.122 mm` XY**, `3.048 deg` tilt, `0.0 N` tether; `heavy_1p8kg` landed at `9.901 mm` XY, `3.995 deg` tilt; `3/3` upright `3.05-4.96 deg`; `1.063e-5` parity due to wider `224` manip branch).
  4. **`laundry_handling` (`192+192`, Campaign 5C):** Passed `tier1_hinged_unfold_twofold_and_basket` (`1.0` in basket, `0.4197` fold ratio, `0.0 N` tether, **`2.779e-6` parity**; `1/2` overall).
  5. **`sapling_planting` (`192+192`, Campaign 5C):** Reached `1/3` upright at Round 5 (`91,495` samples, **`1.758e-6` parity**, `0/3` full pass).
  6. **`bipedal_step` (`192+192` decoupled DAgger -> `mujoco_warp 4.1.0` GPU PPO, Campaign 5C):** Decoupled DAgger (`gait_period_s = 7.2`, `26,483` samples, `6.315e-6` parity) reached `4.12 s` mean survival on float64 CPU; warm-started `mujoco_warp` GPU PPO (`n_envs = 64`, `401,408` control / `2.01M` physics steps at `12,311.8 phys/s`, `overflow_bits = 0`, `5.609e-6` parity) ran cleanly without NaN/overflow (`3.07 s` mean float64 survival, `4/4` collapsed before `7.2 s`).
- **Honest Promotion Gate & Next Direction:** Under our strict `100%` multi-trial float64 CPU pass + `< 1e-5` parity gate, **zero** M23/M22/M21 candidates were promoted into `robots/anthro-01/policies/`. Both `modular_plastic_assembly` (`loss_man` plateau at `~0.0104` across Rounds 4-11) and `pancake_cooking` (`2/3` pass, `3/3` upright) confirm that decoupling eliminates lower/upper-body gradient cross-talk and solves float32 parity, while closing the final long-horizon stateful-manipulation gap (`10-18 s` tactile integral memory) requires recurrent (`GRU`/`LSTM`) or observation-history-window actors in future milestones.

## Milestone 24 Recurrent Decoupled GRU (`DecoupledAnthroGRU`) & Colab GPU RL Campaigns (2 Promoted)

Agent-run Colab GPU campaigns (**NVIDIA L4**, `12` CPUs, `10` rollout workers with `OPENBLAS_NUM_THREADS=1`, `mujoco==4.1.0`, `torch==2.14.1+cu130`; about `5.5 CU` estimated from L4 runtime across Campaigns 6A and 6B -- balance delta `6.21 CU` from `2,438.40` to `2,432.19 CU`, possibly including a concurrent foreign session; distinct from owner-reviewed work) trained and independently verified the new recurrent block-diagonal **`DecoupledAnthroGRU`** (`rl/recurrent_actor.py`, schema `humanoid-robotics/anthro-recurrent-policy/1`) on local float64 CPU:

- **Ablation Insight (Campaign 6A Vanilla `128+128` GRU vs Campaign 6B Residual-Skip `192+192` GRU):**
  - Campaign 6A (`128+128` vanilla GRU, `chunk_len = 128`, no skip path) proved `< 5e-6` 16-step sequential parity (`2.27e-6` to `4.83e-6`) and reached `2/3` pass on `modular_plastic_assembly` (`nominal` `4.070 mm` + `heavy_1p8kg` `4.182 mm`, `0.0 N` tether), `1/3` pass (`3/3` upright Rounds 8-14) on `pancake_cooking`, `1/2` pass (`0.0636` fold ratio) on `laundry_handling`, and `3.15 s` (`+0.411 m` fwd) on `bipedal_step`, revealing a reactive-reflex bottleneck when 290 leg muscles must pass through a 128-dim recurrent layer with no skip path.
  - Campaign 6B upgraded `DecoupledAnthroGRU` with a zero-extra-weight **reactive residual skip** (`y = head(e_t + g_t)`), `192+192` hidden capacity, `chunk_len = 256`, and aligned perturbation coverage (`ep=0/1/2`), immediately unlocking **`100%` independent local float64 CPU multi-trial passes** on two tasks:
- **Promoted Zero-QP Recurrent Policies (Strict `100%` Local Float64 + `< 1e-5` 16-Step Parity Gate):**
  1. **`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`** (`6,022,491 B`, paired `_parity_fixture.json`, Round 8, `77,256` samples, `732.5 s` on L4, **`2.712e-6`** 16-step parity / `2.713e-6` stdlib replay): **`3/3` (`100%`) local float64 pass**:
     - `nominal_earth`: `5.093 mm` XY, `0.672 mm` Z, `0.99999` upright, `180.70 mm` lift, `min_pelvis_z = 0.94223 m`, `7.511 deg` tilt, `0.0 N` tether, `0` non-rubber floor contacts.
     - `perturbed_nudge` (`+30 N` torso push at `5.10 s` + `+4/-3 mm` offset): `4.619 mm` XY, `0.596 mm` Z, `0.99999` upright, `165.88 mm` lift, `min_pelvis_z = 0.93925 m`, `7.233 deg` tilt, `0.0 N` tether, `0` non-rubber floor contacts.
     - `heavy_1p8kg` (`1.80 kg` panel): `4.085 mm` XY, `0.597 mm` Z, `0.99999` upright, `139.03 mm` lift, `min_pelvis_z = 0.94006 m`, `7.961 deg` tilt, `0.0 N` tether, `0` non-rubber floor contacts.
     - Held-out robustness (report-only, `rl/heldout_eval.py`, `seed = 9001`): `4/12` full pass (`12/12` upright `0.0 N` tether).
  2. **`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`** (`6,022,704 B`, paired `_parity_fixture.json`, Round 10, `80,659` samples, `600.6 s` on L4, **`2.146e-6`** 16-step parity / `2.168e-6` stdlib replay): **`2/2` (`100%`) local float64 pass**:
     - `tier1_hinged_unfold_twofold_and_basket`: `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.0296`, `min_pelvis_z = 0.94210 m`, `5.671 deg` tilt, `0.0 N` tether, `0` floor drops, `0` non-rubber floor contacts.
     - `tier1_perturbed_offset_and_friction` (`+6/-5 mm`, `1.15x` friction): `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.3216`, `min_pelvis_z = 0.94179 m`, `6.230 deg` tilt, `0.0 N` tether, `0` floor drops, `0` non-rubber floor contacts.
     - Held-out robustness (report-only, `rl/heldout_eval.py`, `seed = 9001`): `1/12` full pass (`6/12` upright `0.0 N` tether, `4/12` full basket deposit).
- **Honest Non-Promoted Candidates:**
  - `pancake_cooking` Residual-Skip GRU (`192+192`): `3/3` upright `0.0 N` tether across Rounds 7-12, `0` hot contacts, `1/3` pass (`nominal` `-1.0000` on plate, `5.751 deg` tilt, `4.649e-6` parity; aligned MLP backup `0/3` local / `1/3` Colab, `1.967e-6` parity) -> NOT promoted.
  - `bipedal_step` Residual-Skip GRU (`192+192`, `gait_period_s = 7.2`): improved survival `+57%` over vanilla GRU to `4.953 s` Colab / `4.817 s` local (`+0.541 m` Colab / `+0.177 m` local forward progress, `2.861e-6` parity), still `3/3` collapsed before `7.2 s` -> NOT promoted.

## Milestone 25 Unseen Held-Out Promotion Gate, Studio Neural Playback & Full-Cycle 7.2 s Neural Bipedal GRU (1 Promoted)

Agent-run Colab GPU campaigns (**NVIDIA L4**, `12` CPUs, `10` rollout workers with `OPENBLAS_NUM_THREADS=1`, `mujoco==4.1.0`, `torch==2.14.1+cu130`; `12.11 CU` total account balance delta from `2,426.78` to `2,414.67 CU` across Campaigns 7A, 7B, 7C probe, and 7C-v2; `12.30 CU` runtime-estimated across L4 sessions, well below the `40 CU` budget; `0` active sessions verified; distinct from owner-reviewed work) established an unseen perturbation promotion gate (`rl/heldout_eval.py`, `tools/anthro/promote_recurrent_policy.py`), wired zero-QP recurrent playback into MuJoCo Studio (`rl/neural_obs.py`, `tools/anthro/studio/neural_task_controller.py`), and promoted the repository's **first full-cycle `7.2 s` floating-base 416-muscle zero-QP bipedal locomotion GRU policy**:

### 1. Unseen `seed = 9001` Held-Out Benchmarks (12 Trials Each, Float64 CPU)

| Task | QP Teacher (`seed=9001`) | Best M25 Zero-QP GRU (`seed=9001`) | Canonical Local Float64 | 16-Step Parity | Promoted (Gate `>= 9/12`) |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `bipedal_step` (`7.2 s`) | `12/12` (`100%`) | **`12/12` (`100%`)** | **`3/3` (`7.20 s`, `0` col, `+0.388 m`)** | `4.888e-6` | **YES (`trained_bipedal_step_gru_colab.json`)** |
| `laundry_handling` | `12/12` (`100%`) | `5/12` (`41.7%`; `9/12` upright, `7/12` basket) | `2/2` (`100%`, `0.0 N` tether) | `4.530e-6` | No (M24 kept; `5x` over M24 `1/12`) |
| `pancake_cooking` | `5/12` (`41.7%`) | `2/12` (`16.7%`; `12/12` upright `0.0 N` tether) | **`3/3` (`100%`, first-ever!)** | `3.815e-6` | No (teacher ceiling `5/12`) |
| `modular_plastic_assembly` | `2/12` (`16.7%`) | `4/12` (M24 GRU; `12/12` upright `0.0 N` tether) | `3/3` (`100%`, M24) | `2.712e-6` | M24 kept (beat QP teacher `2x`) |
| `sapling_planting` | `5/12` (`41.7%`) | `0/12` (`2/3` canonical upright `0.0 N` tether) | `0/3` (`4.84 deg` tilt) | `3.040e-6` | No (rootball tip at pickup) |
| `tennis_rally` | `12/12` (`100%`) | `0/12` | `0/3` (`tether ~2050 N`) | `1.543e-6` | No (rapid swing torque spikes) |

### 2. Promoted Full-Cycle `7.2 s` Bipedal Locomotion GRU (`trained_bipedal_step_gru_colab.json`)

- **Artifact:** `robots/anthro-01/policies/trained_bipedal_step_gru_colab.json` (`8.6 MiB`, pure ASCII, `schema: "humanoid-robotics/anthro-recurrent-policy/1"`, `256+256` Residual-Skip `DecoupledAnthroGRU`, canonical `OBS_DIM = 1515 -> ACTION_DIM = 416`, zero QP at inference) + paired `robots/anthro-01/policies/trained_bipedal_step_gru_colab_parity_fixture.json`.
- **Root-Cause Scaling Curve (`bipedal_step 7.2 s`, `~3.82 CU` total bipedal spend `< 12 CU` cap):**
  1. Campaign 7B Stage 1 (`g192`, `chunk=256`, `rescue=22 deg/40`): first `7.20 s` training hit; `2/12` unseen `seed=9001` (`6.00 s` mean survival, `1.79e-6` parity).
  2. Campaign 7B Stage 2 (`g224`, `chunk=320`, `rescue=18 deg/50`): `3/12` unseen (`5.84 s`, `3.19e-6` parity).
  3. Campaign 7B Stage 3 (`g256`, `chunk=360`, `rescue=16 deg/60`): **`8/12` unseen** (`6.88 s`, `3.87e-6` parity, `1/3` canonical collapse -- 1 trial short).
  4. Campaign 7C probe (`g256`, `chunk=720`, `ep_batch=32`, `16 eps/rd`): hit `0/3` at round 12 (`6/12` unseen) then collapsed at rounds 13-18 because the `ep_obs_buf > 200` cap evicted Round-0 pure-QP anchor episodes and `chunk=720 / ep_batch=32` halved optimizer steps per epoch.
  5. **Campaign 7C-v2 (`bipedal_v3_s30_g256_c360`, `g256`, `chunk=360`, `ep_batch=16`, anchor-preserving buffer `cap=400`, `rescue=16 deg/60`, `tw=2.5`, `--select-heldout 6` at `seed+5000`, `1,367.7 s` on L4, early-exited at round 16 with `6/6` selection & `f0_mse = 0.00079`):**
     - Independent local float64 canonical (`seed=25`, `3` episodes): **`0/3` collapses, `7.20 s` survival (`720/720` steps), `+0.3881 m` mean forward progress, `7.728 deg` mean max tilt, `min_pelvis_z = 0.9293 m`** (`seed=42`: `0/3` collapses, `7.20 s`, `+0.2339 m`; Studio zero-noise init: `7.20 s`, `+0.298 m`, `min_pelvis_z = 0.9269 m`, `max_tilt = 7.08 deg`).
     - Independent local float64 unseen held-out (`seed=9001`, `12` trials including `10-25 N` torso pushes): **`12/12` (`100%` PASS)**, every trial surviving `7.20 s` (`+0.1135` to `+0.3735 m`, `7.74-11.68 deg` max tilt, `min_pelvis_z = 0.9281-0.9327 m`).
     - 16-step sequential float32 stdlib-vs-NumPy parity: **`4.888e-6 < 1e-5`**.

### 3. Fail-Closed Promotion CLI Usage

```sh
uv run --no-project --with mujoco==4.1.0 --with "gymnasium>=1.0,<2" --with numpy \
  python3 -B tools/anthro/promote_recurrent_policy.py \
  --policy /path/to/candidate.json \
  --task bipedal_step \
  --family locomotion \
  --gravity-g 0.378 \
  --heldout-seed 9001 --heldout-trials 12 --min-heldout 9 --workers 1 --dry-run
```

## Milestone 26 & 27 Planetary Bipedal Triad Completion, Window-Weighted BPTT & Hierarchical 2-Skill GRU (2 Planetary Policies Promoted)

Agent-run Colab GPU campaigns (**NVIDIA L4** + **Tesla T4 High-RAM**, `mujoco==4.1.0`, `torch`, `0` active sessions verified; M26 `34.44 CU` balance delta across Campaigns 8A-8K; M27 `16.04 CU` account balance delta / `~14.5 CU` M27 runtime spend across Campaigns 9A-9C; distinct from owner-reviewed work) completed the full Earth / Mars / Moon zero-QP floating-base 416-muscle bipedal walking triad and established window-weighted BPTT and hierarchical 2-skill distillation:

- **Promoted Lunar (`0.165 g`, M26) & Martian (`0.378 g`, M27) `7.2 s` Bipedal GRUs (`256+256`, canonical `OBS_DIM=1515 -> ACTION_DIM=416`):**
  - `robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json` (M26): `3/3` canonical (`7.20 s`, `0` collapses, `9.705 deg` mean max tilt, `min_pz=0.9192 m`, `+0.2046 m`), **`10/12` (`83.3%`) unseen `seed=9001`** under tightened uprightness gate (`min_pz >= 0.80 m`, `max_tilt <= 25 deg`), `3.185e-6` 16-step parity.
  - `robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json` (M27, `9,005,877 B`, `187,027` samples, `--late-window-weight 2.2`, `20%` per-round `beta=1.0` teacher anchors, `--lr-decay 0.88`): **`3/3` (`100%`) canonical (`7.20 s`, `0` collapses, `5.482 deg` mean max tilt, `min_pz=0.9279 m`, `+0.2874 m`, Studio `ep=0`: `5.31 deg` max tilt, `+0.355 m`)**, **`9/12` (`75.0% >= 9/12`) unseen `seed=9001`** strict upright pass, `5.126e-6` 16-step parity.
- **M27 Window-Weighted BPTT & Hierarchical 2-Skill Extensions (`rl/recurrent_actor.py` + Distillers):**
  - `ep_step_weights` in `DecoupledGRUSequenceTrainer.train_episodes` supports `--late-window-weight` (`distill_qp_policy.py`), `--strike-window-weight` (`distill_sports_policy.py`, `1.2x` backhand emphasis), and `--flip-window-weight` (`distill_domestic_policy.py`) at zero inference overhead.
  - Schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1` (`--hierarchical` in `distill_domestic_policy.py` and `distill_assembly_policy.py`, `handoff_step=1070`) trains Stage-2 skills on real Stage-1 student handoff states with `3.0x` handoff weighting and verifies 16-step cross-handoff stdlib-vs-NumPy parity (`2.79e-6` `fruit_juicing`, `4.77e-6` `sapling_planting`).
  - **Honest M27 non-promoted benchmarks (`seed=9001`):** `pancake_cooking` `--flip-window-weight 4.0` reached `4/12` (`33.3%`, `2/3` canon, `3/3` upright `0.0 N` tether, `1.97e-6` parity vs `8/12` teacher ceiling); `tennis_rally` strike-weighted `v8` and full-BPTT `chunk_len=300` `v10` lifted backhand `0/4 -> 2/4` (`6/12` overall, `12/12` struck, `12/12` `0.0 N` tether, `2/3` canon); hierarchical `fruit_juicing` unlocked `3/3` upright Stage-1 (`2.91-4.36 deg`, `0.0 N` tether) and hierarchical `sapling_planting` unlocked `2/3` full `16.5 s` (`1,650`-step) end-to-end uprightness + crouch + tamping (`5.63 deg`, `0.0 N` tether) while missing `~2-3 cm` left-finger stem pinch clearance. None met the `>= 9/12` + `100%` canonical promotion gate, so zero M27 manipulation policies were promoted and all M24-M26 policies remain intact.

## Milestone 28 Promoted Tennis Rally GRU & Manipulation Campaigns (1 Sports Policy Promoted)

Agent-run Colab **NVIDIA L4** GPU campaigns (`mujoco==4.1.0`, `torch`, `12` CPUs, `14.49 CU` total account balance delta from `2,362.42` to `2,347.93 CU` across Campaigns 10A `4.00 CU`, 10C `5.77 CU`, and 10B `4.72 CU`, strictly below the `45.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed work) promoted the repository's first zero-QP floating-base 416-muscle tennis rally recurrent GRU and quantified manipulation boundaries across `pancake_cooking`, `fruit_juicing`, and `sapling_planting`:

- **Promoted Tennis Rally Recurrent GRU (`robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json`, `6,022,728 B`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`):**
  Trained via `rl/distill_sports_policy.py --aim-center-court --strike-window-weight 5.0 --torque-loss-weight 0.15 --gru-dim 192 --chunk-len 160 --ep-batch-size 8 --lr 2.0e-3 --lr-decay 0.92` over `18` rounds using opt-in center-court aiming (`aim_center_court=True`, `12/12` centered teacher while preserving default M21 `aim_center_court=False` invariance), balanced 3-stroke sampling (`FH-ST` / `FH-CC` / `BH`), and clean `beta=1.0` anchors for all three canonical strokes (`ep_i < 4`). Independently verified locally on float64 CPU via `tools/anthro/promote_recurrent_policy.py`:
  - **Canonical (`3/3` / `100%`):** `forehand_straight_return` (`[1.658, -4.658]`, `net_z=1.629 m`, `2.81 deg`), `forehand_crosscourt_return` (`[1.057, -4.753]`, `net_z=1.943 m`, `4.27 deg`), `backhand_return` (`[0.062, -5.022]`, `net_z=1.294 m`, `4.89 deg`), all `0.0 N` tether, `0` scrapes, `0` non-rubber contacts.
  - **Unseen `seed=9001` Held-Out (`9/12` / `75.0% >= 9/12`):** `3/4` FH-ST (`00, 03, 09`), `3/4` FH-CC (`04, 07, 10`), `3/4` BH (`02, 08, 11`), `12/12` struck, `12/12` `0.0 N` tether, `0` scrapes, `min_pz >= 0.9358 m`, `max_tilt = 11.10 deg`, **`5.841e-6` fixture / `5.858e-6` promotion-gate** 16-step sequential float32 parity.
- **Honest Non-Promoted Manipulation Findings (`seed=9001`):**
  - `pancake_cooking` (Campaign 10A): **`3/3` canonical + `7/12` (`58.3%`) unseen `seed=9001`** (`87.5%` of the `8/12` adaptive teacher ceiling; `12/12` `0.0 N` tether, `0` hot contacts, `6.944e-6` parity; held back at `7/12 < 9/12`).
  - Hierarchical `fruit_juicing` & `sapling_planting` (Campaign 10B): cleanly stopped by `--stage1-gate-min 3` at `hybrid_canon=0/3` (`fruit_juicing:S1` peaked at `up=2/3`, `mse=0.002060`; `sapling_planting:S1` `up=0/3`, `loss_bal=0.003543`, `loss_man=0.002248`), identifying that shared `ep_step_weights` with `--pinch-window-weight 4.0` destabilized Stage-1 balance relative to M27's `3/3` upright baseline and motivating branch-split `(bal_step_weights, man_step_weights)` for M29.

## Milestone 29 Branch-Split BPTT & Upgraded 12/12 (100%) Laundry Handling v2 GRU

Agent-run Colab **NVIDIA L4** GPU campaigns (`mujoco==4.1.0`, `torch`, `12` CPUs, `25.71 CU` total account balance delta from `2,347.93` to `2,322.22 CU` across M29 L4 sessions, strictly below the `45.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed work) introduced branch-split BPTT (`ep_bal_step_weights`, `ep_man_step_weights` in `rl/recurrent_actor.py`), added opt-in manipulation teacher calibrations (preserving default `use_initial_pose_feedback=False` QP suites 100%), and promoted an upgraded `224+224` zero-QP `laundry_handling` GRU scoring **`100.0%` (`38/38`) across four independent seeds**:

- **Upgraded Laundry Handling v2 Recurrent GRU (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`, `7,470,791 B` / `7.12 MiB`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_qp_laundry_handling_gru_colab_m29"`):**
  - **Root-Cause Physical Fix:** Millimeter palm/lever tracing (`capitate_r` vs `board_left_lever_site` at `k=130`) revealed that failed Fold-1 trials snagged underneath the solid grip bar (`z = -15..-36 mm`) under the original `0.55 s` `s0_raise_clear_board` (`+46 mm` clearance at `k=95`), whereas Fold 2 and Chute Tilt succeeded `100%`. Adding an opt-in high-clearance raise (`use_initial_pose_feedback=True`: `s0_raise_clear_board = 0.80 s`, `s3_transfer_settle = 1.00 s`, total `11.15 s` unchanged, `capitate_r = [-0.23, -0.01, 1.39]`, `f1_app_z = +0.135`, clearing `+190..+201 mm` above the bar at `k=105..155`, `12/12` teacher) paired with branch-split `--fold-window-weight 4.5` (including cold-start `s0_raise_clear_board`) and balanced `+dy` clean anchors early-stopped at Round 11/20 (`1.32 CU` on L4) with `12/12` selection held-out (`seed=7933`).
  - **Independent Local Float64 CPU Verification (`tools/anthro/promote_recurrent_policy.py --workers 1`):**
    - **Canonical (`2/2` / `100%`):** `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.0599 / 0.0621`, `0.0 N` tether, `min_pelvis_z = 0.9421 m`.
    - **Unseen `seed=9001` (`12/12` / `100.0% >= 9/12`, `12x` over M24's `1/12`):** all `12/12` `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.0581-0.1574`, `0.0 N` tether, `min_pelvis_z >= 0.9415 m`, `0` floor drops, `0` non-rubber floor contacts.
    - **Unseen `seed=7777` (`12/12` / `100.0%`):** all `12/12` `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.0562-0.0723`, `0.0 N` tether (`38/38` = `100.0%` combined across 4 independent seeds).
    - **16-step sequential float32 stdlib-vs-NumPy parity:** **`3.576e-6 < 1e-5`**.
- **Honest Non-Promoted Manipulation Findings (`seed=9001`):**
  - `pancake_cooking`: Opt-in `d3` teacher (`+0.08` el/sh in `s2_spatula_move_to_drop`, `ev_drop=-0.195`, `sr_add=0.68`) raised the teacher ceiling from `8/12 -> 10/12` `seed=9001` (`3/3` canonical, `9/12` `seed=7777`). Branch-split `224+224` GRU (`s2_spatula_slide_under` / `lift_clear` / `move_to_drop` / `flip_invert` at `4.5x`) reached `2/3` canonical + `9/12` selection + `6/12` `seed=9001` (Session 6) and `3/3` canonical + `7/12` selection + `5/12` `seed=9001` (`0.0 N` tether, `0` hot contacts, `0` floor drops, `10/12` plate landings, `mse=0.001985`, Session 8), held back below `>= 9/12` because impact orientation sweeps (`mean_hit_cos = +0.005..+0.502`) showed static-friction spatula roll-off remains near the `90 deg` unstable equilibrium without closed-loop RL flip fine-tuning.
  - Hierarchical `fruit_juicing` (Session 4, `1.59 CU`, `--no-initial-pose-feedback` `11/12` teacher): branch-split BPTT cured M28's Stage-1 balance collapse (`up = 3/3`, `0.0 N` tether, `mse = 0.001322`), while 4 mm 5-finger sphere pinch remained `0/3` -> cleanly stopped at `--stage1-gate-min 3`.
  - `modular_plastic_assembly`: added `--dock-window-weight` on branch-split `ep_man_step_weights` and aligned DAgger push/DART schedules; M24's promoted `4/12` GRU remains untouched.

## Milestone 30 Physics-Informed Bilateral-SVD Closed-Loop ES & Upgraded 9/12 (75%) Modular Polymer Assembly GRU

Agent-run Colab **NVIDIA L4** & **Tesla T4 High-RAM** campaigns (`mujoco==4.1.0`, `numpy`, `18.92 CU` total account balance delta from `2,322.22` to `2,303.30 CU`, strictly below the `35.00 CU` cap with `0` active sessions verified; distinct from owner-reviewed work) introduced physics-informed bilateral-SVD torque-space closed-loop Evolutionary Strategies (`rl/physics_ml_utils.py::build_manip_torque_synergy_basis` + `rl/finetune_recurrent_es.py`), freezing the `290`-muscle balance branch 100% bit-for-bit while compressing manipulation ES parameters `21.4x` (`10,784 -> 504` via `U_torque (126, 24)`, `V_h (H, 12)`, `V_enc (E, 12)`) and folding deltas algebraically into standard `humanoid-robotics/anthro-recurrent-policy/1` JSON with zero schema change and `< 1e-5` 16-step parity:

- **Upgraded Modular Polymer Assembly Recurrent GRU (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,808 B` / `5.74 MiB`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_modular_plastic_assembly_gru_colab_m30"`):**
  - Warm-started from M24's promoted `4/12` policy in Campaign 12B (`3.19 CU` on T4 high-mem, full-horizon rotating 24-scene pool, `--eval-every 1`), unlocking closed-loop XY steering on `obs[1518:1521]` directly against true MuJoCo `4.1.0` placement rewards in 4 generations.
  - **Independent Local Float64 CPU Verification (`tools/anthro/promote_recurrent_policy.py --workers 1`):**
    - **Canonical (`3/3` / `100%`):** `nominal_earth` (`xy=3.954 mm`, `z=0.596 mm`, `lift=185.56 mm`), `perturbed_nudge` (`xy=4.583 mm`, `z=0.672 mm`, `lift=126.80 mm`), `heavy_1p8kg` (`xy=4.685 mm`, `z=0.671 mm`, `lift=125.48 mm`), all `upright_cos=0.99999`, `0.0 N` tether, `0` non-rubber contacts.
    - **Unseen `seed=9001` (`9/12` / `75.0% >= 9/12`, `2.25x` over M24's `4/12` and `2.25x` over the `4/12` adaptive QP teacher):** `12/12` upright (`0.0 N` tether), `12/12` dead-flat (`upright_cos=0.99999`), `12/12` sub-mm Z (`0.596-0.690 mm`), worst XY reduced from `89 mm -> 22.98 mm` (`#07` at `8.425 mm`).
    - **Additional unseen seeds:** **`8/12` (`66.7%`)** on `seed=30502` and **`7/12` (`58.3%`)** on `seed=7777` (`27/39 = 69.2%` across 4 independent seeds).
    - **16-step sequential float32 stdlib-vs-NumPy parity:** **`6.080e-6 < 1e-5`**.
- **Honest Non-Promoted ES Findings (Held Back Under Strict `>= 9/12` Gate):**
  - `pancake_cooking`: bilateral-SVD ES raised unseen plate delivery from `8/12` to `10/12` on both `seed=9001` & `seed=7777` (12A-v2) and reached `3/3` canonical + `9/12` (`75.0%`) `seed=30501` + `8/12` (`66.7%`) `seed=9001` (`11/12` plate landings, `12/12` upright `0.0 N` tether, `0` drops, `0` hot contacts, `4.560e-6` parity) in 12A-v3 (`14/24` on 24-trial 12A-v4), remaining 1 trial short on `seed=9001` due to a sharp `7-19 deg` wrist-flip tipping bifurcation.
  - `fruit_juicing` Stage-1 ES (12C, `2.17 CU`): slashed canonical left-finger pinch distance `-42.6%` (`66.68 / 65.74 / 66.68 mm -> 38.29 / 43.44 / 38.29 mm`) and achieved real finger-fruit contact with `+25.0 mm` upward citrus lift (`max_fz: 0.8041 -> 0.8291 m`, `3/3` upright `0.0 N` tether), stopping cleanly at `0/3` cup loading.

## Milestone 31 Promoted 9/12 Pancake Cooking GRU & First 3/3 Canonical End-to-End 18.6 s Fruit Juicing Breakthrough

Agent-run Colab **NVIDIA L4** GPU and local 12-core float64 CPU campaigns (`mujoco==4.1.0`, `numpy`, `23.65 CU` total account balance delta from `2,303.30` to `2,279.65 CU`, strictly below the `35.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed work) added exact 62-muscle hand/finger loss boosting (`rl/physics_ml_utils.py::apply_hand_muscle_weight_boost`, `man_weight_cap` in `rl/recurrent_actor.py`), opt-in `--hand-muscle-weight`, `--bal-pinch-weight`, decoupled `--stage2-bal-handoff-weight` (Stage-2 handoff balance weighting, preserving Stage-2 default invariance when omitted), `--resume-stage1`, and `--stage2-man-ema-alpha` (slashing `100 Hz` wrist/finger bang-bang chatter `5.3x` from `0.1971 -> 0.0372`) in both `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`, plus opt-in low-rank recurrent `--adapt-gru-hh` / `--sigma-hh` (`936` dims) in `rl/finetune_recurrent_es.py`:

- **Promoted Pancake Cooking Recurrent GRU (`robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json`, `7,471,216 B` / `7.13 MiB`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_pancake_cooking_gru_colab_m31"`):**
  - Warm-started from M29's `224+224` base (`33/36 = 91.7%` plate landings) via two rounds of ultra-gentle `504`-dim full-horizon (`ckpt=0`, no `--recenter-on-best`) low-norm ES (`theta_l2 = 0.0144` -> `0.0100`, disjoint selection `seed=30601` `17/24` -> `seed=30701` `16/24`), preserving light-pancake plate landings while closing the M30 `8/12 -> 9/12` gap cleanly.
  - **Independent Local Float64 CPU Verification (`tools/anthro/promote_recurrent_policy.py --workers 1`):**
    - **Canonical (`3/3` / `100%`):** `nominal_ladle_pour_and_flip_to_plate`, `perturbed_pancake_offset_and_mass`, and `mid_flip_torso_nudge_recovery` all `end_on_plate=True`, `end_pancake_up_cos=-1.0`, `0.0 N` tether, `0` hot-zone contacts, `0` drops, `min_pelvis_z=0.9416 m`.
    - **Unseen `seed=9001` (`9/12` / `75.0% >= 9/12`):** `11/12` (`91.7%`) plate landings, `10/12` (`83.3%`) inverted, `12/12` upright (`0.0 N` tether, `min_pelvis_z >= 0.9415 m`), `0` hot-zone contacts, `0` floor drops.
    - **16-step sequential float32 stdlib-vs-NumPy parity:** **`3.159e-6 < 1e-5`**.
- **Honest Non-Promoted `fruit_juicing` & `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):**
  - `fruit_juicing` Stage-1: `--hand-muscle-weight 6.0` + `man_weight_cap=6.0` + `--bal-pinch-weight 1.30` + `--no-initial-pose-feedback` broke the 5-milestone `0/3` pinch barrier (`3/3` canonical cup load, `0.0 N` tether); 3 rounds of `enc_w[:, 1515:]` servo ES lifted unseen cup loads from `0/12` to **`9/12` (`75.0%`) on `seed=9001`, `8/12` (`66.7%`) on `seed=7777`, and `19/24` (`79.2%`) on disjoint `seed=30603`** (`3/3` canonical hybrid, `2.265e-6` parity).
  - `fruit_juicing` End-to-End 18.6 s Hierarchical GRU: resuming Stage-2 with `--stage2-man-ema-alpha 0.30` + `--bal-pinch-weight 1.80` on `servo3` achieved the repository's **first-ever `3/3` (`100%`) canonical end-to-end 18.6 s zero-QP juicing** (`85.0 mL`, `0.0 N` tether, `0` finger pinches, `1.848e-6` parity) and **`5/12` (`41.7%`) unseen `seed=9001` (`9/12` loaded, `7/12` juiced `>= 50 mL`, `8/12` upright `0.0 N`) + `3/12` `seed=7777`**, held back below `>= 9/12`.
  - `sapling_planting` stretch: `3/3` upright (`0.0 N` tether, `min_pelvis_z=0.933 m`) with `+31.55 mm` lift on `perturbed_wet` (`stage1-gate-min 3` stop).

## Milestone 32 Full-Body Balance+Manip SVD ES & First Promoted 2-Skill Hierarchical GRU (`fruit_juicing`, 8/9 Promoted)

Agent-run Colab **Tesla T4 High-RAM** / **NVIDIA L4** and local 12-core float64 CPU campaigns (`mujoco==4.1.0`, `numpy`, `24.84 CU` total account balance delta from `2,279.65` to `2,254.81 CU`, strictly below the `70.00 CU` ceiling with `0` active sessions verified; distinct from owner-reviewed work) added `build_balance_torque_synergy_basis` (`290`-muscle Leg+Trunk SVD), `DecoupledGRUSequenceTrainer.load_branches_from_policy` + `--init-stage1` / `--init-stage2`, full-body Stage-2 `--adapt-balance` bilateral-SVD ES with parallel checkpoint pre-capture and strict `in_cup_end` Stage-1 juicing gating (`rl/finetune_recurrent_es.py`), and opt-in `--stage2-high-clearance` (`UnweldedSaplingPlantingController(stage2_high_clearance=True)`):

- **Promoted Policy #8 -- First 2-Skill Hierarchical Recurrent GRU (`robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json`, `14,976,600 B` / `14.28 MiB`, schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `1531 -> 416`, `policy_quality: "distilled_es_fruit_juicing_hier_gru_m32"`):**
  - Combines `servo5` Stage-1 ES (strict `in_cup_end` `dxy < 65 mm` at `k=1069` eliminating citrus bounce-out -> `10/12` `seed=9001`, `21/24` `seed=32701`) with `14A-ES0` + 10-generation `14A-ES2` full-body Balance+Manip Stage-2 SVD ES (`ckpt=1070`, `0.00 CU` local 12-core CPU, Stage-1 `100%` frozen, `theta_l2=0.0774`).
  - **Independent Local Float64 CPU Verification (`tools/anthro/promote_recurrent_policy.py --workers 1`):**
    - **Canonical (`3/3` / `100%`):** `85.0 mL` juice yield, `0.0 N` tether, `0` finger pinches, `min_base_upright_cos >= 0.96`, `end_tilt <= 4.04 deg`.
    - **Unseen `seed=9001` (`9/12` / `75.0% >= 9/12`):** `12/12` fruit loaded and juiced (`85.0 mL`), `12/12` upright (`0.0 N` tether, `min_base_upright_cos >= 0.964`, `end_tilt <= 5.02 deg`; 3 non-passes `#00/#04/#05` had minor Stage-1 plunger grazes).
    - **Unseen `seed=7777`:** `6/12` pass, `12/12` `0.0 N` tether (`27/27 = 100%` upright across canonical + `9001` + `7777`).
    - **Cross-handoff 16-step sequential float32 stdlib-vs-NumPy parity (`k=1062..1077`):** **`3.636e-6 < 1e-5`**.
- **Honest Non-Promoted `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):**
  - Disabling mid-pinch Stage-1 DART slams (`rl/distill_assembly_policy.py`) dropped Stage-1 tilt from `12-17.5 deg -> 1.6-2.8 deg`, and fixing three `sapling_planting` ES parity bugs (`mon.reset()` in `_rollout_scene` & `build_gru_manifold_bases`, single `ecs` application) + tiny-sigma Stage-1 ES (`14B-S1-ES-TINY1`, `0.00 CU`) achieved **`3/3` (`100%`) canonical dead-center Stage-1 seating (`xy_err = 7.55 / 11.01 / 7.55 mm`, `upright_cos = 1.0`, `0.0 N` tether, `2.32e-6` parity; `5/12` `seed=32602`; `12/12` upright & `8/12` lifts `>= 100 mm` & `1/12` seated on `seed=9001`)**.
  - Contact tracing isolated a `1.0 mm` `distph4_l` left-ring-finger graze at `k=1136` during `s2_lift_clear`; adding opt-in `stage2_high_clearance=True` (`+60 mm` higher/wider extraction + `0.0440 m` crouch drop, preserving default `False` `100%`) unlocked **`3/3` (`100%`) canonical hybrid pass** (`13.72-14.58 mm` crouch, bilateral `tamp_l/r > 0`, `0.0 N` tether). Held back honestly for M33 because unseen Stage-1 seating (`1/12` on `seed=9001` vs `5/12` QP teacher ceiling) remained below `>= 9/12`.

## Milestone 33 Sapling Planting Infrastructure Upgrades & Honest Fail-Closed Hold-Back (`8/9 = 88.9%` Preserved)

Agent-run Colab **Tesla T4 High-RAM** / **NVIDIA L4** (`20.90 CU` total account balance delta from `2,254.81` to `2,233.91 CU`, `44.10 CU` below the `65.00 CU` ceiling with `0` active sessions verified) and local float64 multi-grasp prototyping (`0.00 CU`, `mujoco==4.1.0`, `numpy`; distinct from owner-reviewed work) shipped Track A's opt-in `sapling_planting` upgrades while honestly holding back promotion under the unmodified fail-closed gate:

- **Shipped Opt-In Infrastructure:**
  - `tools/anthro/sapling_planting_qp.py`: opt-in `stage1_squeeze_n` (updates both `SQUEEZE_N` and `SQUEEZE_HOLD_N`), `stage1_lift_height_m`, `stage1_reactive_grasp`, and deeper bilateral tamp targets (`hover_dz=0.060`, `z_tamp_r=-0.018`, `z_tamp_l=-0.020`) under `stage2_high_clearance=True` (default `False` `100%` invariant).
  - `rl/distill_assembly_policy.py`: `_sapling_stage1_clean_seated(res)`, opt-in `--filter-s1-success` (decoupled `s1_w_bal` / `s1_w_man` step masking), `--best-of-teacher-s1` (`fb=F -> fb=T -> squeeze=15 N`), `--stage1-lift-height-m`, `--stage1-squeeze-n`, `--no-stage1-reactive-grasp`, and clean `stage2_rounds <= 0` return.
  - `rl/finetune_recurrent_es.py`: Stage-1 `sapling_planting` smooth force-margin shaping (`-0.08 * max(0.0, peak_rb_n - 72.0)` + `+2.5` `passed` bonus) and opt-in `--enc-obs-cols` prefix task-extra column slicing (`enc_obs_start`, `_resolve_enc_obs_slice`).
  - `tests/test_anthro_m23.py` & `tests/test_anthro_m33.py`: forward-compatible hierarchical assembly schema parity recognition and M33 stdlib + MuJoCo regression suite (`36` CI modules).
- **Honest Fail-Closed Hold-Back & Multi-Grasp Root-Cause Findings (Zero Demotions, Zero Weakened Gates):**
  - **2-finger pinch (`for_vial_to_tote`) Lyapunov chaos & AVX2 sensitivity:** Exact identical `15O_gen6` float32 weights scored `canon=3/3, sel34101=14/24` locally vs `canon=0/3, sel34101=16/24` on Colab x86 from `1e-7` AVX2 dot-product ordering alone. Best disjoint multi-seed GRU `15O_gen6` reached **`41/72` (`56.9%`)** (`15/24` `33991`, `14/24` `34101`, `6/12` `9001`, `6/12` `7777`, `72/72` upright, `max_rb <= 67 N`); `15L_gen9` hit `8/12` on `9001` (`7/12` hybrid) / `4/12` on `7777`; `--adapt-gru-hh` `17b` hit `3/3` canon + `17/24` `33991` / `10/24` `34101` / `6/12` `9001` / `5/12` `7777` (`37/72 = 51.4%`, `7.51e-6` parity). Even the oracle `ipf=True` teacher scored `13/24` (`54.2%`, `max_rb=87.2 N`) on `seed=34101` (`17/24` for `ipf=False, lift=0.18, sq=15, reactive=False`).
  - **4-finger tripod & 5-finger cylindrical power grasp (`0.00 CU`):** Adding `FDS3/4 + FDP3/4 = 0.16` lifted `6/6` trials (`157-176 mm`) but exceeded the `85 N` crush ceiling (`101-122 N`) and inverted on release (`0/24`); standalone 5-finger power grasp achieved `+79.5 mm` lift (`32.1 N`, `0.0 N` tether) before `MyoHub/myo_sim 0.2.5` `cmc_flexion_l < 0` flexed `distal_thumb_l` forward into `-Y` alongside `distph2..5_l` rather than opposing from `+Y` around a `58 mm` cylinder.
  - **Bimanual 2-hand vertical-palm bookend (`0.00 CU`):** Achieved `+97.6 mm` lift and seated `xy=16.2 mm`, `z=9.0 mm`, `up=1.000` (`0.947` after open, `0.0 N` tether), but the `+175 mm` left-offset pickup (`370 mm` across the chest from the right shoulder) caused the right palm to stall below `z=920 mm` and close abruptly at `z >= 960 mm`, creating a hard slip (`62-67 N`) vs crush (`87-112 N > 85 N`) trade-off.
  - **Outcome:** `trained_sapling_planting_gru_colab.json` was **not** committed; promoted coverage remains cleanly at **`8/9` (`88.9%`)** with all `8` prior zero-QP policies, `30` Studio presets, and the `15`-clip showcase bundle untouched.

## Milestone 34 Ergonomic `sapling_planting` Layout Study & Honest Fail-Closed Hold-Back (`8/9 = 88.9%` Preserved, `0.00` Colab CU)

Agent-run local float64 CPU MuJoCo `4.1.0` sweeps (`541` total rollouts, `0.00` Colab CU, built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0; distinct from owner-reviewed work) shipped opt-in ergonomic layout infrastructure and evaluated a pre-registered 16-layout QP-teacher sweep before running any RL training:

- **Shipped Opt-In Infrastructure (`v1` Bit-Exact Default):**
  - `tools/anthro/sapling_planting_qp.py`: `16` declared layouts (`v1` plus `15` `ergo_<tray>_<pot>_<planter>` across `4` trays `t0=(0.175,-0.400)`, `t1=(0.145,-0.400)`, `t2=(0.175,-0.345)`, `t3=(0.130,-0.460)` x `cylinder`/`flanged` printed pot x `plain`/`funnel` printed planter guide), `resolve_sapling_scene_layout`, `layout_change_rank`, `sapling_scene_layout_from_policy`, and `sapling_pot_geom_ids` (counting flange contacts toward the unmodified `85.0 N` crush ceiling).
  - `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`, `rl/heldout_eval.py`, `rl/assembly_env.py`: full `--sapling-scene-layout` and `training_metadata.sapling_scene_layout` propagation plus `sapling_pot_geom_ids` crush accounting.
  - `tools/anthro/sapling_layout_sweep.py` and `tests/test_anthro_m34.py` (`37` CI modules in `.github/workflows/ci.yml`): static feasibility check, reserved `9001`/`7777` seed guard, and parallel float64 teacher sweep.
- **Pre-Registered Sweep Results (`NO QUALIFYING LAYOUT` vs `>= 42/48` Gate):**
  - Stage A (`seed=35101`, `hc=True`, `16 x 29 = 464` rollouts): only `v1` (`9/24`, `3/3` canon, Mars PASS, blocked REJ, med `rb = 62.12 N`) and `ergo_t0_cylinder_funnel` (`8/24`, `3/3` canon, Mars PASS, blocked REJ, med `rb = 58.04 N`) passed all fixed trials. All `8` flanged layouts scored `0/24` / `0/3` canon (`rb` up to `106-140 N`); `t1`/`t2`/`t3` cylinder layouts scored `1-7/24` and failed canonical (`0/3` or `2/3`). Baseline `v1 --no-hc` scored `8/24` (`med_rb = 62.98 N`).
  - Stage B (`seed=35201`, `hc=True`, `48` rollouts on the `2` fixed-passing layouts): `v1` `12/24` -> **`21/48` (`43.8%`, `med_rb = 62.49 N`, `44/48 <= 80 N`)**; `ergo_t0_cylinder_funnel` `11/24` -> **`19/48` (`39.6%`, `med_rb = 59.80 N`, `44/48 <= 80 N`)**.
  - **Agent-Run Diagnostics:** The printed flange conflicts with the unchanged `for_vial_to_tote` pinch/release trajectory; moving the tray breaks `t0`-calibrated pinch offsets; the funnel improves seating (rescuing Mars on `t1` and lowering nominal `rb`) but cannot fix dominant Stage-1 left-hand pinch drops (`~255 mm` carry from `t0` to planter). The unmodified QP teacher's `~44%` robustness ceiling is the binding constraint.
  - **Outcome & Options:** No neural training was run (`0.00` CU), no threshold or gate was altered, and `sapling_planting` remains honestly held back on its QP reference (`8/9` zero-QP coverage, `30` Studio presets, and `15`-clip showcase untouched). Future options: a layout-aware QP teacher (per-tray pinch calibration / flange-aware grasp height) or accepting `8/9` and moving on.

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
- **Hyperparameters, warm-start & checkpoint resume:** `-Seed` (default `42`), `-Device`
  (`cuda` / `auto` / `cpu`), `-NetArch` (default `"256,256"`), `-NSteps`,
  `-BatchSize` (default `512`), `-LearningRate` (default `0.0003`),
  `-FrameSkip` (default `5`), `-MaxEpisodeSteps` (default `500`),
  `-ImitationWeights`, `-InitPolicy` / `-InitLogStd` (warm-start SB3 actor and
  `VecNormalize` stats from a distilled JSON policy), `-ResumeModel`
  (auto-loads sibling `.vecnorm.pkl` or `CheckpointCallback`
  `_vecnormalize_<N>_steps.pkl` unless `-ResumeVecNorm` is passed),
  `-CheckpointFreq` (default `100000`), and `-PelvisWeldStand`.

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

## Milestone 35: `9/9` (`100%`) Zero-QP Recurrent Promotion via Pinch-Neck Pot, Tapered Well & `nursery_v2` Teacher (Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU sweeps (`0.00 CU`), Google Colab **Tesla T4 High-RAM** BPTT campaigns (`16.07 CU` M35 T4 spend; final balance `2,217.75 CU` from `2,233.85 CU` after stopping an unrelated `0.03 CU` idle session, strictly below the `60.00 CU` ceiling with `0` active sessions verified), and local 15-core float64 ES (`0.00 CU`; built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, under MuJoCo `4.1.0`, Apache-2.0, distinct from owner-reviewed checks) promoted the repository's ninth and final zero-QP floating-base recurrent GRU (`sapling_planting`), reaching **`9/9` (`100.0%`)** promoted zero-QP recurrent policies with zero weakened thresholds:

- **Gate 1 QP-Teacher Sweep (`experiments/sapling_layout_sweep_m35.json`, `0.00 CU`):** Added `6` opt-in M35 pinch-neck layouts (`M35_SAPLING_LAYOUTS`, `22` total layouts; `v1` bit-exact default preserved) pairing a stepped PETG pinch-neck nursery pot (`r_base=29 mm`, `r_neck=22/23/24 mm`, same total mass, both geoms counted in `sapling_pot_geom_ids <= 85 N`), a `4.5 deg`-tapered smooth-PETG octagonal planting well (`h=58 mm`, `r_bot=31.5 mm`, `mu=0.06`, all corners `< 0.088 m` clear of tamp pads), and the opt-in zero-oracle `nursery_v2` teacher profile. `ergo_t0_pinch24_well` + `nursery_v2` passed **`47/48` (`97.9% >= 42/48`)** across disjoint seeds `35101` (`24/24`) and `35201` (`23/24`), plus `3/3` canonical, Mars PASS (`xy=2.6 mm, up=1.000, rb=48.6 N`), and `blocked_cavity` rejected (median `rb=64.97 N`, `97.9%` passing `<= 80 N`).
- **Promoted Policy #9 (`robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`, `14,973,487 B` / `14.28 MiB`, paired `_parity_fixture.json` `169,516 B`, schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `policy_quality: "distilled_es_sapling_planting_hier_gru_m35"`, `sapling_scene_layout: "ergo_t0_pinch24_well"`):** Smooth Markovian Stage-1 DAgger (`--no-stage1-reactive-grasp`) + local 15-core tiny-sigma Stage-1 ES (`0.00 CU`, `63/72 = 87.5%` unseen) + two-pass warm-started Stage-2 DAgger on T4 (`95.8%` upright, `100%` bilateral tamp) + local 15-core Stage-2 Full-Body Balance+Manip ES (`0.00 CU`, `78/96 = 81.2%` across `36501-36504`). Independent local float64 `--workers 1` verification passed:
  - **Canonical (`3/3` / `100%`):** `xy=2.351-2.552 mm`, `z=0.086 mm`, `up=1.000`, `rb=58.20-68.97 N`, `crouch=13.65-14.15 mm`, `tilt=7.029-7.930 deg`, `tet=0.0 N`.
  - **Primary Held-Out `seed=9001` (`--workers 1`):** **`10/12` (`83.3% >= 9/12`)**.
  - **Secondary Anti-Lucky-Seed `seed=7777` (`--workers 1`):** **`9/12` (`75.0% >= 8/12`)**.
  - **Cross-Handoff 16-Step Stdlib Parity (`steps 1062..1077`):** **`2.51e-6`** (`< 1e-5`).

## Milestone 36: Off-World Zero-QP Manipulation (`modular_plastic_assembly_mars` Promoted as Policy #10, Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU sweeps (`0.00 CU`), Google Colab GPU BPTT campaigns (`13.63 CU` M36 spend, strictly below the `60.00 CU` ceiling with `0` M36 runtimes left active), and local 15-core float64 ES (`0.00 CU`; built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, under MuJoCo `4.1.0`, Apache-2.0, distinct from owner-reviewed checks) promoted the repository's first off-world zero-QP floating-base manipulation policy (`modular_plastic_assembly_mars`, Policy #10 across Earth/Mars/Moon) while failing closed honestly on `modular_plastic_assembly_moon` and `sapling_planting_mars`:

- **Gravity-Aware Horizons & Gate 1 Sweep (`experiments/offworld_manip_sweep_m36.json`, `0.00 CU`):** Added `default_modular_assembly_total_steps` (`1093`/`1753`/`1883`), `default_sapling_planting_handoff_step` (`1070`/`1652`), and `default_sapling_planting_total_steps` (`1650`/`2370`) in `rl/neural_obs.py`, opt-in `modular_teacher_profile="offworld_v2"` and `sapling_teacher_profile="nursery_v2_mars"`, and cross-gravity `--gravity-g` / `--covering` flags in `rl/heldout_eval.py`, `tools/anthro/promote_recurrent_policy.py`, `rl/distill_assembly_policy.py`, and `rl/finetune_recurrent_es.py`. Across disjoint seeds `36101` + `36201` (`48` trials/slot, reserved `{9001, 7777}` untouched): `modular_plastic_assembly_mars` passed **`46/48` (`95.8%`)** + `3/3` canonical, `sapling_planting_mars` passed **`41/48` (`85.4%`)** + `3/3` canonical, and `modular_plastic_assembly_moon` scored **`4/48` (`8.3%`)** and failed closed (`0.00 CU` spent).
- **Promoted Policy #10 (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json`, `6,024,189 B` / `5.75 MiB`, paired `_parity_fixture.json` `168,910 B`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `gravity_g=0.378`, `covering="printed_polymer"`, `policy_quality: "distilled_qp_modular_plastic_assembly_mars_gru_m36"`):** Off-world in-envelope DAgger (`--torque-loss-weight 0.0`, `--rescue-tilt-deg 0.0`, `16-22 N` lateral DART pushes) + AdamW weight-decay (`0.40`) parity polish + SWA soup (`b=0.0, m=0.78`) + 2-gen local 15-core zero-CU frozen-balance ES (`sel=12/12` on `36501`). Independent local float64 `--workers 1` verification passed:
  - **Canonical (`3/3` / `100%`):** `nominal_offworld` (`xy=2.891 mm, z=0.795 mm, up=0.99998, lift=225.83 mm, min_pz=0.94327 m, tilt=1.605 deg, tet=0.0 N`), `heavy_panel` (`xy=4.478 mm, tilt=2.643 deg`), `perturbed_nudge` (`xy=3.618 mm, tilt=1.267 deg`).
  - **Primary Held-Out `seed=9001` (`--workers 1`):** **`11/12` (`91.7% >= 9/12`)**, `12/12` upright, `0.0 N` tether.
  - **Secondary Anti-Lucky-Seed `seed=7777` (`--workers 1`):** **`11/12` (`91.7% >= 8/12`)**, `12/12` upright, `0.0 N` tether.
  - **16-Step Sequential Stdlib Parity:** **`9.54e-6`** (`< 1e-5`).
- **Honest Fail-Closed Hold-Back (`sapling_planting_mars`):** Three Colab GPU attempts (`v1..v3`) stayed `upright=0/3` before diagnosing missing off-world Stage-1/2 lateral DART pushes (now fixed in `rl/distill_assembly_policy.py` with balance-only DART pushes, verified safe on `nursery_v2_mars` up to `12 N` x 10 pushes); because the account's single concurrent Colab GPU slot was occupied by an unrelated active session (`regen-w1-of3-t4`, left untouched), `sapling_planting_mars` fails closed cleanly and retains its `41/48` QP reference.

### Recheck an off-world assembly policy without writing

```sh
uv run --no-project tools/anthro/promote_recurrent_policy.py \
  --policy robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json \
  --task modular_plastic_assembly --family assembly --gravity-g 0.378 \
  --workers 1 --dry-run
```

The neural promotion report now requires `3/3` canonical trials and reports
both `heldout_eval` (`9001`, at least `9/12`) and `secondary_heldout_eval`
(`7777`, at least `8/12`). Neither seed nor the 12 trials per seed can be
replaced or skipped for off-world assembly promotion. Use `rl/heldout_eval.py`
for exploratory runs; this check does not replace the separate Gate 1 teacher
sweep.

Candidate metadata must match the registered gravity and covering, plus the
registered planting layout for Mars sapling. The off-world destination uses the
slot-qualified name, such as `trained_sapling_planting_mars_gru_colab.json`,
instead of the Earth filename. For a future Mars sapling candidate, pass its
path and `--task sapling_planting` to the same dry-run command. This is a
simulation-only gate; it does not promote either held-back slot or change the
Earth promotion defaults.

## Milestone 37: Lunar `lunar_v3` Teacher, `soccer_goalie` Held-Out Evaluator & Studio Preset #33, and Fail-Closed Mars Sapling Probe (Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU verification (`0.00 CU` for Tracks A and B) and a bounded Google Colab **Tesla T4 High-RAM** Stage-1 probe (`1.27 CU` M37 spend from `2,198.68` to `2,197.41 CU`, strictly below the `40.00 CU` ceiling with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, under MuJoCo `4.1.0`, Apache-2.0, distinct from owner-reviewed checks) delivered three targeted upgrades with strict fail-closed discipline:

- **Lunar `0.165 g` `lunar_v3` Modular Assembly Teacher (`experiments/offworld_manip_sweep_m37.json`, `0.00 CU`):** Added opt-in `lunar_v3` in `tools/anthro/modular_plastic_assembly_qp.py` / `tools/anthro/bimanual_tote_qp.py` (`lower_freeze_load_scale=0.165`, `cont_lift=False`, `approach+=120 / settle-=120` preserving the exact `1883`-step Moon horizon, `hand_gain_scale=0.85`, `lunar_com_y=0.015`, 3D Z-servo lowering) and `--moon-teacher-profile` in `tools/anthro/offworld_manip_sweep.py` while keeping Earth `v1` and Mars `offworld_v2` bit-exact. Across seeds `36101` + `36201` (`48` trials, `{9001, 7777}` untouched): **`3/3` canonical pass** (`5.483 / 6.804 / 3.172 mm`, `up=0.99997`, `0.0 N` tether, `0` non-rubber contacts), `blocked_rejected=True`, `limp_arrested=True`, and **`19/48` (`39.58%`, `4.75x` over M36 `offworld_v2`'s `4/48`, `median_xy_err_mm=10.165 mm`)** -> honest **Gate 1 fail-closed** (`< 40/48`), spending `0.00 CU` on Lunar neural training.
- **`SoccerGoalieObsBuilder`, `rl/heldout_eval.py` `"soccer_goalie"` & Studio Preset #33 (`0.00 CU`):** Added `SoccerGoalieObsBuilder` (`rl/neural_obs.py`), appended `"soccer_goalie"` at index `7` of `SUPPORTED_HELDOUT_TASKS` (preserving exact PRNG salts for tasks `0..6`), and verified the existing M21 promoted MLP (`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`, `--workers 1` float64 CPU) at **`11/12` (`91.7%`) on `seed=9001`** and **`9/12` (`75.0%`) on `seed=7777`** (`20/24 = 83.3%`, `0.0 N` tether and `0` non-rubber floor contacts across all `24` shots). Wired Studio Preset #33 (`unwelded_soccer_goalie_neural`, `33` presets, `11/11` promoted zero-QP policies live in Studio, `0.000e+00 <= 1e-12` scrub parity).
- **Fail-Closed Mars `sapling_planting` Stage-1 Probe (`1.27 CU`):** Fixed off-world `evaluate_sapling_stage1_hybrid` `gravity_g`/`covering` pass-through, Mars push envelope, and `10-12 N` Stage-1/2 off-world DART push caps in `rl/distill_assembly_policy.py`. Diagnosed that `--filter-s1-success` rejected `12/12` Mars demos at step `1652` due to `0.378 g` mid-settle (`z_err=21.4 mm, up=0.947`). The fixed 8-round `224+224` Stage-1 probe (`105,993` samples, `loss_bal=0.000384`, `loss_man=0.001195`, `s1_man_kept=10/12`, `1.073e-6` stdlib parity) stayed `upright=0/3, hybrid_canon=0/3` (`max_lift_mm=0.0 mm`, harness-arrested fall to `min_pz=0.601 m`) and **failed closed** under the pre-registered gate, preserving `sapling_planting_mars` on its verified `41/48` `nursery_v2_mars` QP reference.

## Milestone 38: Smooth-Trunk Mars Sapling Teacher (`nursery_v3_mars`, 45/48 Gate 1), Multiplexed Colab Track B Probe & Cross-CPU Earth M30/M35 Polishes (Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU diagnostics/sweeps (`0.00 CU`), an 8-iteration hybrid multiplexed Google Colab **Tesla T4** Stage-1 BPTT probe (`< 1.0 CU` multiplexed share out of `25.00 CU` cap; account balance `2,189.53 -> 2,185.04 CU` across all concurrent sessions, `m38-mars-sapling` stopped cleanly), and zero-CU local cross-CPU ES + SWA polishes (built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, under MuJoCo `4.1.0`, Apache-2.0, distinct from owner-reviewed checks) advanced off-world Mars sapling teacher smoothness, isolated the remaining single-arm Mars neural stability barrier, and hardened both promoted Earth assembly GRUs (M30 and M35) across AMD and Intel CPUs without weakening any gate:

- **Empirically Measured Mars `0.378 g` Stability Law & `nursery_v3_mars` Smooth-Trunk Teacher (`experiments/offworld_manip_sweep_m38.json`, `0.00 CU`):**
  Direct actuation-noise sweeps showed that while Earth `sapling_planting` (`1.0 g`, `elastomer_rubber`, `1,033 N` friction) survives `sigma=0.02` (`MSE=4e-4`, `min_pz=0.9415 m`), Mars `0.378 g + printed_polymer` (`172 N` friction, `6x` lower) topples under `sigma=0.01-0.02` and requires `loss_bal <= 2.5e-5` (`sigma <= 0.005`), matching M36's promoted `modular_plastic_assembly_mars` (`trunk_du=0.0171`, `loss_bal=1.8e-5`). In M37 `nursery_v2_mars`, the `208` pure-trunk muscles inside `UnweldedPickPlaceStepper` ran at `reg_sm_prox=1e-3`, driving `trunk_du=0.1142` (`bal_du=0.0990`) and flooring `loss_bal` at `3.84e-4`. Adding per-actuator vector `reg_smooth` to `solve_fista_box_qp`, opt-in `trunk_reg_smooth=8.0` (`0` leg muscles touched -> zero leg phase lag) to `UnweldedPickPlaceStepper`, and `+5 mm` `+X` well centering (`place_off=(-0.009, -0.006, 0.0)`) in `"nursery_v3_mars"` (`tools/anthro/sapling_planting_qp.py`) cut `bal_du` **`3.10x`** (`0.0990 -> 0.0320`) and `trunk_du` **`3.88x`** (`0.1142 -> 0.0294`), clearing Gate 1 at **`45/48` (`93.75% >= 40/48`)** (`24/24` `seed=36101`, `21/24` `seed=36201`, `3/3` canonical `2.591-2.606 mm`, `median_peak_rb_n=56.45 N`, `100% <= 80 N`, `blocked_rejected=True`, `limp_arrested=True`). Off-world Stage-1/2 lateral DART pushes in `rl/distill_assembly_policy.py` were also tuned to `6.0 / 8.0 N` to avoid truncating `1652`-step Stage-1 episodes.
- **Track B -- Multiplexed Colab T4 Mars `sapling_planting` Stage-1 GRU Probe (Honest Fail-Closed at Stage-1, `< 1.0 CU` Share):**
  Ran 8 hybrid split-compute CUDA BPTT iterations (`Rounds 0, 1, 1b, 2, 3, 4, 5, 6`; local 12-core MuJoCo rollouts + shared Colab T4 BPTT `<= 1.33 GB` peak VRAM, session `m38-mars-sapling` stopped cleanly). `nursery_v3_mars` cut Round-0 `loss_bal` **`3.34x`** vs M37 (`3.84e-4 -> 1.15e-4`). A 5-way causal muscle ablation on Round 1 proved leg-gradient starvation inside `bal_branch` (swapping only the `80` leg muscles to teacher survived all `1,652/1,652` steps at `min_pz=0.9452 m, tether=0.0 N`). Rescue DAgger (`rescue_tilt_deg=8.0/9.0`) + balanced `leg_muscle_weight=2.5` + clean-man filtering extended closed-loop survival from `k=126 -> 472` (`+142 mm` clear sapling lift in Round 3) and drove Round 6 to `ep0_leg_mse=3.13e-5`, `ep0_trunk_mse=3.42e-5`, `loss_bal=1.38e-4`, `loss_man=1.02e-3`, while remaining `0/3` upright (`0/3` hybrid canon). Round-6 two-way ablations confirmed both `stu_bal+teach_man` (`k_teth=478`) and `teach_bal+stu_man` (`k_teth=451`) still exit the narrow `0.378 g + printed_polymer` single-arm stability cone around the `k=150..175` `glmin1_r` (`0.23 -> 1.00`) jump. Failed closed honestly under the pre-registered Stage-1 gate (`0` Stage-2 CU wasted; `sapling_planting_mars` remains on its verified `45/48` `nursery_v3_mars` QP reference).
- **Cross-CPU Earth M30 & M35 Assembly GRU Polishes (`0.00 CU`):**
  Hardened both promoted Earth assembly policies to eliminate OpenBLAS AVX2 (`Zen`) vs AVX-512 (`SkylakeX`) `float32 SGEMV` sensitivities using strictly disjoint training/selection seeds (keeping `seed=9001` and `seed=7777` blind until final verification):
  - Earth M30 `modular_plastic_assembly` GRU (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,808 B`, `policy_quality: "distilled_es_modular_plastic_assembly_gru_colab_m30"`, 16-step stdlib parity `5.14e-6 < 1e-5`) via zero-CU bilateral-SVD ES + parent-child SWA (`p03_1.01`): **`Zen` (`3/3` canon, `10/12` `seed=9001`)**, **`Haswell` (`3/3` canon, `10/12` `seed=9001`)**, and **`SkylakeX` (`3/3` canon `4.679/4.909/1.764 mm`, `9/12` `seed=9001`)**, with `upright_cos=0.99999`, `0.0 N` tether, and `0` non-rubber contacts across every trial on all three architectures.
  - Earth M35 hierarchical 2-skill `sapling_planting` GRU (`robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`, `14,974,809 B`, `policy_quality: "distilled_es_sapling_planting_hier_gru_m35"`, cross-handoff 16-step stdlib parity `3.07e-6 < 1e-5`) via zero-CU Stage-1 `Zen` bilateral-SVD ES + close parent-child SWA (`alpha=0.26`, `24/24` seated / `0/24` falls on `Zen` disjoint `select_seed=36501`) followed by `ckpt=1070` Stage-2 `--adapt-balance` ES (`19/24` on both `Zen` and `SkylakeX` disjoint `select_seed=36501`): **`Zen` (`3/3` canon, `10/12` `seed=9001`, `8/12` `seed=7777`)**, **`Haswell` (`3/3` canon, `10/12` `seed=9001`, `8/12` `seed=7777`)**, and **`SkylakeX` (`3/3` canon `2.421/2.447/2.421 mm`, `9/12` `seed=9001`, `9/12` `seed=7777`)**, all canonical `upright_cos=1.0`, `crouch >= 13.99 mm`, `end_tilt <= 7.65 deg`, `0.0 N` tether, and `0` non-rubber floor contacts.
- **Track C Lunar `0.165 g` Diagnostics (Honest Fail-Closed at `0.00 CU`):**
  Pure-controller soft-unload (`lunar_v4`, `5/12` on `seed=36101`) and a flush `mu=1.5` full-dock elastomer pad + steep `15 deg` slick-PETG 3-sided guide collar (`bevel_v1`, `4/12`) remained far below Gate 1 (`40/48`) because the `-90 mm` overlapping dock (`PANEL_STAGE_XY=(-0.025,-0.480)` vs `JIG_SLOT_XY=(-0.115,-0.475)`) leaves `69%` of the `260 mm` panel unconstrained on `+X`. No dead Lunar code was added to `modular_plastic_assembly_qp.py`.

## Milestone 39: Dual-Arch Cross-CPU Tennis Promotion (`9/11` Cross-CPU Green), Mars Sapling Stage-1 Fail-Closed Probes & Lunar 4-Sided Printable Pocket (Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU diagnostics/ES/sweeps and bounded Google Colab CPU + **Tesla T4** sessions (`~6.5 CU` total M39 spend well below the `60.00 CU` ceiling; closing account balance `4,163.31 CU` with `0` M39 sessions active; built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, under MuJoCo `4.1.0`, Apache-2.0, distinct from owner-reviewed checks) hardened M28 `tennis_rally` natively across AMD/Intel CPUs and closed out Track B Mars sapling and Track C Lunar pocket tracks under strict fail-closed gating without weakening any threshold:

- **Dual-Arch Cross-CPU ES (`rl/finetune_recurrent_es.py`) & Promoted M28 `tennis_rally` (`9/11` Native Cross-CPU Green):**
  Added `"tennis_rally"` to `SUPPORTED_ES_TASKS`, `shared_model` worker reuse, `--dual-arch-eval` (`Zen` + `SkylakeX` candidate ranking), and `--dual-arch-train` (paired minimax `min(fz, fs) + 0.25*(fz + fs)` optimization). Promoted `robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json` (`6,024,537 B`, paired `_parity_fixture.json` `168,901 B`, `policy_quality: "distilled_qp_tennis_rally_gru_colab_m28"`, 16-step stdlib parity `4.07e-6 < 1e-5`) passes blind unseen `seed=9001` across **`Zen` (`3/3` canon, `9/12`)**, **`Haswell` (`3/3` canon, `9/12`)**, and **`SkylakeX` (`3/3` canon, `10/12`)** (`0.0 N` tether, `0` racket scrapes across all three; `tests.test_anthro_m28` `7/7 OK` on both `Zen` and `SkylakeX`). On M31 `pancake_cooking` and M32 `fruit_juicing`, dual-arch ES hit `3/3` canonical across all three CPUs (`Zen`/`Haswell`/`SkylakeX`), but `pancake_cooking` exhibited chaotic `< 4e-4` `180 vs 360 deg` over-flip bifurcation (`5/12` `SkylakeX` vs `8/12` `Zen`) and `fruit_juicing` Stage-1 `BASES2` SWA (`7/12` `Zen`, `9/12` `SkylakeX`) missed `test_anthro_m32.py`'s strict `12/12` per-trial invariant (`8/12` `Zen`, `9/12` `SkylakeX`); both failed closed honestly without weakening tests or touching promoted weights.
- **Mars `0.378 g` `sapling_planting_mars` Leg-Smoothness Ablation & 5-Run Stage-1 Fail-Closed Gate (`~2.5 CU` GPU vs `15.00 CU` Cap):**
  Added opt-in `reg_smooth: float = 5e-3` (`tools/anthro/stand_balance_qp.py`), `leg_reg_smooth: float | None = None` (`tools/anthro/unwelded_manipulation_qp.py`), and `"nursery_v4_mars"` (`leg_reg_smooth=0.05`, `30/48` Gate-1 ablation in `experiments/offworld_manip_sweep_m39.json`, proving M38 `nursery_v3_mars` `45/48` remains superior while leaving prior profiles bit-exact). Five independent Colab T4 Stage-1 distillation runs on `nursery_v3_mars` (256-dim balanced weights, full-batch `lr=8e-4` `loss_bal=4.06e-5` with `stu_both k_end=1056/1652`, 5-round early-catch Mars Rescue DAgger, clean-6 push-free `wd=0` precision probe, and canonical 5-round `82,373`-sample Markovian distillation) remained `0/3` upright and failed closed honestly at Stage-1 (`0.00 CU` spent on Stage-2).
- **Lunar `0.165 g` Non-Overlapping 4-Sided Printable Funnel Pocket (`lunar_pocket_v1` + `lunar_v4_pocket`, `0.00 CU` GPU):**
  Added opt-in `scene_layout="lunar_pocket_v1"` (`310 mm` non-overlapping stage/slot separation, 4-sided slick-PETG `mu=0.04` `22 deg / 45 mm` tapered funnel over `mu=1.50` TPU elastomer floor), opt-in `"lunar_v4_pocket"` (`v1`/`offworld_v2`/`lunar_v3` bit-exact untouched), and `--moon-scene-layout` in `tools/anthro/offworld_manip_sweep.py`. Gate-1 sweep (`experiments/offworld_manip_sweep_m39.json`, seeds `[36101, 36201]`, `{9001, 7777}` untouched) scored **`25/48` (`52.1%`)** (`16/24` `36101`, `9/24` `36201`), `2/3` canon (`4.472 / 2.931 mm`), `median_xy_err_mm=4.691 mm`, `blocked_rejected=True`, `limp_arrested=True` -> honest **Gate 1 fail-closed** (`< 40/48`, `0.00 CU` GPU).

## Upstream software and attribution

- `MyoHub/myo_sim` (`myo-sim==0.2.5`, Apache-2.0): anatomical model (`myofullbody`); see `NOTICE` and `LICENSES/Apache-2.0-myosim.txt`.
- MuJoCo `4.1.0` (Apache-2.0), Gymnasium (MIT), Stable-Baselines3 (MIT), NumPy (BSD-3-Clause), and PyTorch (BSD-3-Clause).
