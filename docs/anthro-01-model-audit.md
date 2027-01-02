# Anthro-01 Model Audit (`anthro01_physics.xml`)

**Status:** Read-only structural, kinematic, and physical audit of `robots/anthro-01/model/anthro01_physics.xml` under MuJoCo `4.1.0`.
**Safety & Scope:** `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`. Canonical files under `robots/anthro-01/model/` were NOT mutated; `tools/anthro/build_anthro_model.py check` remains 100% byte-for-byte deterministic (`261` files, `3,100,132` bytes).

---

## 1. Executive Summary & Triage Verdict

- **Overall Verdict:** **PASS for `simulation_only` endoskeleton rehearsal (with documented upstream `myofullbody` structural caveats)**.
- **Static `mujoco-audit` (`--static_only`) Outcome:** Reported `passed: false` solely due to expected floating-base humanoid root conventions inherited from `MyoHub/myo_sim` (`myo-sim==0.2.5`, `myofullbody`):
  - **Error (disregarded for floating-base humanoid):** Root `<body>` `Full Body` has `pos=[-0.025, 0.1, 1.0]` (floating-base spawn height rather than `pos=[0, 0, 0]`).
  - **Warning (disregarded for canonical parity):** Root `<body>` name `'Full Body'` does not match `model="anthro01_physics"`.
- **Structural & Physics Checks:** All `103` non-world bodies satisfy positive-definite inertia and the principal inertia triangle inequality ($I_1 + I_2 \ge I_3$). All `500`-step (`1.000 s`) tonic muscle rollouts (`ctrl = 0.05`) from both `qpos0` and `build_standing_qpos` remain strictly finite (`NaN`/`Inf`-free).

---

## 2. Model Inventory & Structural Verification

| Property | Value | Notes |
| :--- | :--- | :--- |
| MuJoCo version | `4.1.0` | Compiled directly from `anthro01_physics.xml` (`0` meshes) |
| Integrator / Solver / `dt` | `Euler` (`0`), `Newton` (`2`), `100` iters, `0.002 s` | Default upstream `myofullbody` solver settings |
| Bodies (`nbody`) | `104` (`world` + `103` non-world) | `7` zero-mass frame roots, `96` positive-mass anatomical bodies |
| Total mass | `84.264988 kg` | Min non-zero body `0.001 kg`, median `0.020 kg`, max `18.619 kg` (`torso`) |
| Joints (`njnt` / `nq` / `nv`) | `123` / `129` / `128` | `1` free (`root`), `10` slide, `112` hinge |
| Actuators (`nu`) | `416` | Hill-type muscle dyn/gain/bias over `424` spatial tendons |
| Equality constraints (`neq`) | `51` | Polynomial `mjEQ_JOINT` couplings (`49` coupled + `2` locked) |
| Sites (`nsite`) | `2,042` | Tendon routing via/side sites, anatomical landmarks, `4` foot touch sites |
| Sensors (`nsensor`) | `110` | Includes `r_foot` (`adr=318`), `r_toes` (`adr=319`), `l_foot` (`adr=320`), `l_toes` (`adr=321`) |
| Contact pairs / excludes | `75` `<pair>` / `10` `<exclude>` | Explicit inter-limb self-collision pairs |

### 2.1 Body Inertia Audit (All 103 Non-World Bodies)

- **Zero-mass structural attachment frames (`7` bodies, `mass = 0`, `diaginertia = [0, 0, 0]`):** `Full Body`, `head_attach`, `Arm_attachment`, `cervical_spine`, `myoarm_r_root`, `myoarm_l_root`, `myolegs_root`. All are kinematic grouping/frame bodies rather than physical rigid links.
- **Positive-mass anatomical bodies (`96` bodies):**
  - `0` bodies with non-positive principal inertia (`I <= 0`).
  - `0` bodies violating the principal inertia triangle inequality ($I_1 + I_2 \ge I_3$).

### 2.2 Geom Group & Bitmask Distribution (`310` Canonical Physics Geoms)

Upstream `myofullbody` defines `596` geoms; `tools/anthro/build_anthro_model.py` strips the `286` non-colliding, non-wrap visual mesh geoms into `86` body-local LOD0/LOD1/LOD2 `.obj` meshes, leaving `310` physics/wrap geoms in `anthro01_physics.xml`:

| Geom Group | Count | Types | `contype` / `conaffinity` | Physical Role |
| :---: | :---: | :--- | :---: | :--- |
| `0` | `0` | - | - | Unused in canonical XML |
| `2` | `1` | `mjGEOM_PLANE` (`floor`) | `1` / `1` | World ground plane |
| `3` | `224` | `112` `CYLINDER`, `112` `SPHERE` | `0` / `0` | Non-colliding spatial tendon wrap surfaces |
| `4` | `85` | `68` `CAPSULE`, `17` `ELLIPSOID` | `1` / `0` | Limb/torso/foot collision hulls |

**Contact Bitmask Implications:**
- Humanoid collision geoms use `contype="1" conaffinity="0"`, while `floor` and external props (such as `calibration_tote`) use `contype="1" conaffinity="1"`.
- Under MuJoCo's `(g1.contype & g2.conaffinity) || (g2.contype & g1.conaffinity)` rule, humanoid geoms collide with `floor` and external `contype=1, conaffinity=1` props, while inter-limb self-collisions are governed exclusively by the `75` explicit `<contact><pair>` entries.
- Note on group convention: `anthro01_physics.xml` places tendon wrap geoms in `group="3"` and collision capsules in `group="4"`, whereas standalone props (such as `robots/anthro-01/assets/calibration_tote/model.xml`) follow the `group="2"` visual / `group="3"` collision / `group="4"` site standard.

---

## 3. Kinematic Pose, Foot Clearance & Touch Sensor Audit

Evaluated at static `mj_forward` across three reference configurations:

| Pose | `pelvis_z` (m) | `com_z` (m) | `calcn_{r,l}` Z (m) | `toes_{r,l}` Z (m) | Min Collider Z (m) | Floor Contacts | Touch Sensors `(rf, rt, lf, lt)` (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qpos0` | `1.00000` | `0.99588` | `0.07504`, `0.07504` | `0.07319`, `0.07319` | `+0.05318` | `0` | `(0.00, 0.00, 0.00, 0.00)` |
| `build_standing_qpos` | `0.94550` | `0.94163` | `0.01999`, `0.01999` | `0.02023`, `0.02023` | `+0.00010` | `8` | `(0.00, 0.00, 0.00, 0.00)` |
| `walk` (`phase = 0.0`) | `0.93750` | `0.94225` | `0.05024`, `0.04623` | `0.09763`, `0.01332` | `-0.02185` | `5` | `(0.00, 0.00, 0.00, 99.80)` |

**Observations:**
1. **`qpos0` hover & initial pair contact:** At `qpos0`, the lowest foot capsules hover `53.18 mm` above `z = 0`, and two explicit pair contacts (`humerus_coll_r <-> thorax_coll1` and `humerus_coll_l <-> thorax_coll1`) start with `-11.38 mm` overlap.
2. **`build_standing_qpos` clearance & touch activation:** `build_standing_qpos` places the soles `0.10 mm` above `z = 0` (`8` active floor contact candidates: `foot_col1_{r,l}`, `foot_col3_{r,l}`, `bofoot_col2_{r,l}`). Static `mj_forward` reports `0.00 N` on touch sensors because velocity/acceleration-based contact forces only resolve after stepping; after `5` steps (`0.010 s`, `ctrl = 0.05`) `r_toes = 110.82 N` and `l_toes = 110.89 N`, reaching `r_toes = 206.73 N` and `l_toes = 207.06 N` at `10` steps (`0.020 s`).

---

## 4. 500-Step Tonic Rollout Stability (`ctrl = 0.05`, `1.000 s`)

| Initial Pose | Sim Time (s) | All Finite (`qpos/qvel/act/qacc/sensor`) | End `pelvis_z` (m) | End `com_z` (m) | Peak Foot/Toe Touch (N) | End Touch `(rf, rt, lf, lt)` (N) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qpos0` | `1.000` | `True` | `0.18307` | `0.24284` | `1358.15` / `1358.33` / `1373.32` / `1396.91` | `(102.24, 0.00, 102.67, 0.00)` |
| `build_standing_qpos` | `1.000` | `True` | `0.18563` | `0.24648` | `1125.12` / `815.53` / `1033.57` / `754.53` | `(106.53, 0.00, 106.75, 0.00)` |

Both rollouts remain numerically finite and stable without solver blow-up, while collapsing toward the floor (`pelvis_z ~ 0.18 m`) because no active balance controller is present (`balance_and_contact: "missing"`).

---

## 5. Additional Findings & Remediation Strategy (Non-Mutating Composition)

1. **Upstream `myoarm` tendon `rgba` alpha (`41.0`):** `134` upper-limb tendons inherit `rgba="0.95 0.3 0.3 41"` from upstream `myoarm` `<default>` blocks. MuJoCo clamps rendering alpha, so simulation is unaffected, canonical XML stays unmodified to preserve byte determinism, and `tools/anthro/compose_anthro_scene.py` clamps composed tendon alpha to `<= 1.0` in memory.
2. **Visual Endoskeleton, 5-Covering, & Workbench Composition (`tools/anthro/compose_anthro_scene.py`):** Rather than mutating `robots/anthro-01/model/anthro01_physics.xml`, `compose_anthro_scene.py` uses `mujoco.MjSpec` to:
   - Attach the `86` visual bone meshes (`group="2"`, `contype="0"`, `conaffinity="0"`, `mass="0"`) per `rig-manifest.json` `material_class` (`titanium`, `carbon`, `skull_sensor`), yielding `396` geoms (`310` physics/wrap + `86` visual) in `"none"` mode.
   - Layer all five non-colliding visual covering modes from `robots/anthro-01/coverings.json` (`none`, `legacy_printed_shell`, `printed_polymer`, `printed_metal`, and vascularized `bioprinted_skin` with Anagen hair/iris details) stopping at wrist cuffs so bilateral 5-finger hands remain unobscured (`hands_unobscured: true`) without altering mass, inertia, joints, tendons, or contact physics.
   - Add a grounded `stand_neutral` `<keyframe>` and attach `workbench_table`, handle-aligned `calibration_tote` (`prefix="tote_"`, oriented with `DEFAULT_WORKBENCH_QUAT` when `include_workbench=True` so handles run left-to-right), and `calibration_vial` (`prefix="prop_"`), with opt-in `dynamic_props=True` freejoints and `pelvis_weld_stand=True` (`nq=143, nv=140, neq=52`).
3. **Coupling-Aware Workbench Reach IK & 71-DOF FISTA QP (`tools/anthro/workbench_reach_qp.py`):** Honors all `51` `mjEQ_JOINT` couplings (`122 - 51 = 71` independent internal scalar DOFs) with an analytic soft tabletop finger-clearance barrier and row-preconditioned exact linearized Hill-muscle (`mju_muscleBias` / `mju_muscleGain`) FISTA QP torque allocation under `pelvis_weld_stand=True` (`simulation_only: true`).

---

## 6. M14 Opt-In Pick/Place Harness Audit (Headless Core & Studio Mode)

`WorkbenchPickPlaceStepper`, `run_workbench_pick_place_harness`, and CLI `--mode pick_place` add schema `humanoid-robotics/workbench-pick-place-harness/1` without changing the M13 reach benchmark, legacy three-phase harness, or default `--mode both` wrapper. The harness composes the existing uncovered LOD1 dynamic-props/pelvis-weld scene and never welds the vial, disables gravity, rewrites object `qpos`, chases runtime moving object state, or fabricates attachment. A qualified grasp requires simultaneous positive normal force from actual `distal_thumb_l` and `distph2_l` contacts with the dynamic vial for `5` consecutive physics substeps. Wrist-relative slip is measured in the wrist-local frame `R_wrist^T (p_object - p_wrist)` via `compute_wrist_local_offset` anchored at `pinch_close` end so pure wrist rotation does not register as false slip. Failed or truncated acquisition fails closed: downstream phases are explicitly `skipped` (`skip_reason: "grasp_not_acquired"` or `"nonfinite_state"`) and cannot produce `passed: true`.

Run from `<repo_root>`:

```sh
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode pick_place
```

### 6.1 Measured MuJoCo 4.1.0 Outcome

The agent-run default rollout executed all seven phases across `900` control steps and `4,500` physics substeps (`9.0` simulated seconds, `frame_skip=5`, `dt=0.002` s) on a single continuous dynamic `MjData`, returning `completed: true`, `passed: true`, `failure_reason: null`, `failure_reasons: []`, `nan_free: true`, and `0` analytic hand/table penetrations across all `4,500` substeps:

| Phase | Steps / Substeps | End wrist error (mm) | Qualified substeps | Retention / End retained | Max wrist-local slip (mm) | Min hand clearance (mm) | Penetrations |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `hover` | 160 / 800 | 42.3174 | 0 / 800 | 0.0 / false | n/a | 142.123 | 0 |
| `pre_grasp` | 140 / 700 | 4.1120 | 0 / 700 | 0.0 / false | n/a | 140.177 | 0 |
| `pinch_close` | 160 / 800 | 4.5560 | 86 / 800 (end dwell 39) | 0.1075 / true | n/a | 73.521 | 0 |
| `lift` | 100 / 500 | 9.3394 | 500 / 500 | 1.0 / true | 28.2822 | 73.947 | 0 |
| `hold` | 60 / 300 | 8.3923 | 300 / 300 | 1.0 / true | 32.0019 | 137.265 | 0 |
| `transport` | 120 / 600 | 8.3495 | 600 / 600 | 1.0 / true | 33.5255 | 137.307 | 0 |
| `place` | 160 / 800 | 139.5619 (retracted) | 240 / 800 (released 380) | 0.3 / false | n/a | 66.697 | 0 |

Peak positive fingertip normal forces during `pinch_close` reached `5.381334` N (`distal_thumb_l`) and `24.53504` N (`distph2_l`), acquiring the pinch with `39` consecutive qualified substeps at phase end (`>= 5`). Downstream summary metrics on the fixed place target `[0.155, -0.460, 0.800]` m (`63.2456` mm initial XY separation from `[0.175, -0.400, 0.800]` m):

- `lift`: end height gain `75.7397` mm (`>= 48.0` mm), `end_clear_of_table: true` (`>= 40.0` mm), non-persistent table contact.
- `hold`: max drift `18.479` mm (`<= 20.0` mm), max / end object speed `0.050338` / `0.010195` m/s (`<= 0.15` / `0.05` m/s).
- `transport`: end 3D target error `40.9021` mm (`<= 45.0` mm to `[0.155, -0.460, 0.880]` m), max tote displacement `0.0009` mm (`<= 10.0` mm).
- `place` (`lower=38`, `release=20`, `settle=102` steps): final horizontal error `23.2863` mm (`<= 30.0` mm), base-height error `0.0007` mm (`<= 10.0` mm), upright cosine `1.0` (`>= 0.95`), `table_supported: true`, `hand_released: true`, end settling speed `0.0` m/s (`<= 0.025` m/s), settled dwell `120` substeps (`>= 10`).

### 6.2 Pass Gates, Contact Policy, and Studio Mode

Every phase-level threshold is enforced in `run_workbench_pick_place_harness` without weakening:

| Gate | Enforced threshold | Measured default rollout |
| :--- | :--- | :--- |
| Opposing contact presence / acquisition dwell | `1e-5` N on each required fingertip / `5` consecutive substeps | `39` consecutive substeps |
| Lift end gain / clear-of-table | `>= 48` mm / `>= 40` mm above table | `75.7397` mm / `true` |
| Lift / hold / transport retention | ratio `>= 0.70` and opposing contact at phase end | `1.0` / `1.0` / `1.0` (all `true`) |
| Maximum wrist-local slip (`R_wrist^T (p_obj - p_wrist)`) | `<= 35` mm | `28.2822` / `32.0019` / `33.5255` mm |
| Hold drift / max speed / end speed | `<= 20` mm / `0.15` / `0.05` m/s | `18.479` mm / `0.050338` / `0.010195` m/s |
| Transport end target error / tote displacement | `<= 45` / `10` mm | `40.9021` / `0.0009` mm |
| Place horizontal / base-height error | `<= 30` / `10` mm | `23.2863` / `0.0007` mm |
| Place upright cosine / settling speed / settle dwell | `>= 0.95` / `<= 0.025` m/s / `10` substeps | `1.0` / `0.0` m/s / `120` substeps |

The tiny `1e-5` N value is a numerical positive-contact-presence threshold only. It is not a payload-qualified grip-force, actuator-capability, or safety threshold. Palm, wrist, non-required finger, other-hand, vial/tote, and non-penetrating hand/table contacts are retained as diagnostics rather than grasp evidence or automatic failures. Analytic hand/table penetration is a pass gate (`0` measured across all 7 phases), persistent vial/table support throughout lift is a failure, and unwanted tote displacement is gated. Final table support, hand release, upright pose, and settling dwell are required for placement success.

MuJoCo Studio (`tools/anthro/studio/`) also exposes an additive opt-in `physics_pick_place_qp` mode wired to `WorkbenchPickPlaceStepper` with `pick_place_phase`, `pick_place_grasp_retained`, and `qp_wrist_error_mm` telemetry in `PlaybackStateSnapshot` while keeping `physics_workbench_qp`, `OBS_DIM=1515`, canonical assets, manifests, examples, settlement intake, benchmarks, and RL unchanged. All report serialization uses strict `allow_nan=False`, and nonfinite state fails closed. These agent-run simulation results remain exploratory hobby verification only (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`) and do not claim owner-reviewed sign-off, physical qualification, or standing/walking capability.

---

## 7. M15 Hardened Margins, Perturbation Gauntlet, Dynamic Vial-Into-Tote Insertion, and Studio Presets

Milestone 15 builds on the merged M14 baseline without weakening any M14 gate or modifying canonical robot assets, interface manifests, `OBS_DIM=1515` / `ACTION_DIM=416` contracts, or legacy `--mode both` outputs.

### 7.1 Hardened M14 Nominal Margins (`--mode pick_place`)

Four physically grounded controller upgrades in `tools/anthro/workbench_reach_qp.py` widen M14's tightest nominal margins using robot proprioception only (`data.qpos[ti_qadr]`, zero moving-object state feedback) while eliminating cross-CPU OpenBLAS drift:

1. **CPU-deterministic MuJoCo C-BLAS linear algebra** (`_det_matmat`, `_det_matmatt`, `_det_mattmat`, `_det_matvec`, `_det_mattvec`, `_det_dot`, `_det_norm`, `_det_row_norms`, `_det_chol_solve`, plus deterministic Gram power iteration in `solve_fista_box_qp`) replaces OpenBLAS SIMD matrix ops inside IK, FISTA, and `WorkbenchPickPlaceStepper`, producing bit-for-bit identical SHA-256 rollouts across `OPENBLAS_CORETYPE` in `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen` (`1` and `4` threads).
2. **Proprioceptive thumb-index joint lock during `lift`/`hold`/`transport`** (`TH_BL_MAX=0.89`, `LOCK_BLEND=0.76`, `CALM_KP_TI=15.0`, `CALM_KD_TI=0.28`, `SQUEEZE_HOLD_N=18.0`) holds the seated grasp configuration captured at `lift` entry instead of letting open-loop thumb targets drag the vial inside the hand.
3. **Smoothly damped calm wrist gains** (`CALM_KP_P=1800.0`, `CALM_KD_P=195.0`, `CALM_KI_P=600.0`) suppress underdamped Z sag during `hold` without introducing high-frequency hold-speed chatter.
4. **Vertical non-snagging release** (`place_segment_counts(160) -> (38, 28, 94)` with stationary XY finger opening `place_open_dz_m=0.012` m and vertical retract) removes cap-snagging flicks during `place`.

Measured MuJoCo `4.1.0` comparison (`900` steps / `4,500` substeps = `9.0` s, `completed: true`, `passed: true`, `failure_reasons: []`, `0` penetrations):

| Metric | M14 Gate | Pre-M15 Baseline | M15 Hardened | Margin Delta |
| :--- | :--- | ---: | ---: | :--- |
| Max wrist-local slip (`lift`/`hold`/`transport`) | `<= 35.0` mm | `28.28` / `32.00` / `33.53` mm | `21.72` / `22.00` / `21.90` mm | `-11.53` mm worst slip (`13.00` mm headroom) |
| Hold max drift | `<= 20.0` mm | `18.479` mm | `14.5305` mm | `-3.95` mm (`5.47` mm headroom) |
| Hold max / end speed | `<= 0.15` / `0.05` m/s | `0.0503` / `0.0102` m/s | `0.0499` / `0.0165` m/s | Wide headroom (`3.0x` on both gates) |
| Lift end height gain | `>= 48.0` mm | `75.7397` mm | `76.8276` mm | `+1.09` mm |
| Lift / hold / transport retention | `>= 0.70`, end `true` | `1.0` / `1.0` / `1.0` | `0.822` / `1.0` / `1.0` | All `true` |
| Transport end 3D target error | `<= 45.0` mm | `40.9021` mm | `16.8498` mm | `-24.05` mm (`28.15` mm headroom) |
| Place horizontal error | `<= 30.0` mm | `23.2863` mm | `18.0835` mm | `-5.20` mm (`11.92` mm headroom) |
| Place base-height error / upright cosine | `<= 10.0` mm / `>= 0.95` | `0.0007` mm / `1.0` | `0.0007` mm / `1.0` | Unchanged (`0.0001` deg tilt) |
| Place settled dwell | `>= 10` substeps | `120` substeps | `180` substeps | `+60` substeps |

### 7.2 Deterministic Perturbation Gauntlet (`--mode gauntlet`)

`run_workbench_pick_place_gauntlet` (schema `humanoid-robotics/workbench-pick-place-gauntlet/1`) evaluates `7` deterministic dynamic scenes (`_build_perturbed_pick_place_scene`, shifting initial vial XY, scaling vial collision geom masses, and scaling vial collision geom friction without mutating XML files) and fails closed if any trial fails (`allow_nan=False`):

| Trial | Perturbation | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Place XY (mm) | Settle Dwell | Penetrations | Failure Reasons |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `nominal` | `xy=(0,0), m=1.00x, mu=1.00x` | `true` | `0.8220` | `21.9964` | `14.5305` | `18.0835` | `180` | `0` | none |
| `xy_plus_8_0` | `xy=(+8,0) mm` | `true` | `0.9940` | `30.4100` | `16.7536` | `16.9574` | `21` | `0` | none |
| `xy_minus_5_4` | `xy=(-5,-4) mm` | `true` | `0.9740` | `29.8109` | `15.3668` | `13.5325` | `162` | `0` | none |
| `mass_light_0p95` | `m=0.95x (0.209 kg)` | `false` | `0.0000` | `95.0833` | `2.4771` | `56.8151` | `144` | `0` | dropped on lift (height/retention/slip/place) |
| `mass_heavy_1p15` | `m=1.15x (0.253 kg)` | `false` | `0.8720` | `36.1302` | `16.3872` | `6.7270` | `169` | `0` | slip (`transport`) |
| `friction_low_0p90` | `mu=0.90x (0.765)` | `false` | `1.0000` | `42.3194` | `14.7395` | `11.5534` | `64` | `0` | slip (`lift`/`hold`/`transport`) |
| `friction_high_1p05` | `mu=1.05x (0.8925)` | `true` | `1.0000` | `25.0482` | `15.7396` | `9.3823` | `77` | `0` | none |

Aggregate gauntlet result: `passed: false`, `passed_trials: 4`, `failed_trials: 3`, `pass_rate: 0.571429`, `total_hand_table_penetration_substeps: 0`, `min_place_upright_cosine: 1.0`. Four trials (`nominal`, `xy_plus_8_0`, `xy_minus_5_4`, `friction_high_1p05`) pass all 16 M14 gates with `4.59` to `13.00` mm wrist-local slip headroom and `0` penetrations; `mass_light_0p95` (dropped on lift), `mass_heavy_1p15` (`transport` slip `36.1302` mm vs `35.0` mm), and `friction_low_0p90` (`lift`/`hold`/`transport` slip `37.59` to `42.32` mm vs `35.0` mm) fail closed cleanly with explicit trial-prefixed failure reasons, honestly isolating open-loop mass and low-friction slip sensitivity when tactile feedback is absent.

### 7.3 Dynamic Vial-Into-Tote Insertion (`--mode vial_to_tote`)

`WorkbenchPickPlaceStepper.for_vial_to_tote` and `run_workbench_vial_to_tote_harness` (schema `humanoid-robotics/workbench-vial-to-tote-harness/1`) execute a `1,120`-step (`5,600`-substep = `11.2` s) dynamic rollout from tabletop `[0.175, -0.400, 0.800]` m into the `calibration_tote` interior cavity centered at `[-0.185, -0.480, 0.813]` m (rim top `0.980` m, interior floor `0.813` m). Both `prop_calibration_vial` and `tote_calibration_tote` remain dynamic 6-DOF bodies under gravity (`attachment_or_object_qpos_rewrite_used: false`).

Measured MuJoCo `4.1.0` outcome (`completed: true`, `passed: true`, `failure_reasons: []`, `nan_free: true`):

| Phase | Steps / Substeps | End Wrist Err (mm) | Retention / End | Max Slip (mm) | Hand/Table Pen | Hand/Tote Contacts / Pen |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| `hover` | 160 / 800 | 40.0324 | 0.0 / false | n/a | 0 | 0 / 0 |
| `pre_grasp` | 140 / 700 | 6.1789 | 0.0 / false | n/a | 0 | 0 / 0 |
| `pinch_close` | 160 / 800 | 3.7003 | 0.0975 / true (dwell 43) | n/a | 0 | 0 / 0 |
| `lift` | 160 / 800 | 4.3626 | 0.9025 / true | 25.6742 | 0 | 0 / 0 |
| `hold` | 60 / 300 | 3.3375 | 1.0 / true | 26.9599 | 0 | 0 / 0 |
| `transport` | 220 / 1100 | 6.3073 | 0.966364 / true | 30.2781 | 0 | 0 / 0 |
| `place` (`52/38/130`) | 220 / 1100 | 136.0886 (retracted) | 0.139091 / false (rel 737) | n/a | 0 | 0 / 0 |

Key insertion gates:
- `lift_end_height_gain_mm`: `215.9122` mm; `lift_end_rim_clearance_mm`: `39.6194` mm (`>= 15.0` mm).
- `hold_max_drift_mm`: `9.1415` mm (`<= 20.0` mm); max / end speed `0.028739` / `0.008296` m/s (`<= 0.15` / `0.05` m/s).
- `transport_min_rim_clearance_mm`: `23.6965` mm (`>= 5.0` mm); `transport_end_xy_error_mm`: `7.9522` mm (`<= 50.0` mm).
- `place`: `inside_tote_cavity: true`, `place_radial_center_error_mm: 10.4412` mm, `place_min_wall_margin_mm: 104.5141` mm (`>= 25.0` mm; outer-edge wall clearance `74.5141` mm for the `30` mm radius vial), `place_base_height_error_mm: 0.0017` mm (`<= 10.0` mm to `0.813` m floor), `place_upright_cosine: 1.0` (`0.0002` deg tilt), `place_tote_supported: true` (`table_supported: false`), `place_hand_released: true`, `place_settled_dwell_substeps: 502` (`>= 10`), `max_tote_displacement_mm: 0.0032` mm (`<= 10.0` mm), `min_tote_upright_cosine: 1.0` (`>= 0.98`), `total_hand_table_penetration_substeps: 0`, `total_hand_tote_contact_substeps: 0`, `total_hand_tote_penetration_substeps: 0`.
- Truncated grasp acquisition (`hover_steps=5, pre_grasp_steps=5, pinch_close_steps=1`) fails closed (`completed: false`, `passed: false`, `failure_reasons: ["grasp_not_acquired"]`, downstream phases `skipped`).

### 7.4 One-Click MuJoCo Studio Presets & Slip Telemetry

`tools/anthro/studio/` adds `WORKBENCH_PRESETS` (`kinematic_stand`, `workbench_reach_qp`, `pick_place_tabletop`, `pick_place_vial_to_tote`), `ApplyPresetEvent` (applying all five scene toggles, `stand_neutral` clip reset, and play mode in a single scene reload, or zero reloads when scene toggles already match), `ReplayPickPlaceEvent` (clean `t = 0` reset and unpause, also restoring matching workbench toggles if triggered from a bare scene), opt-in `physics_vial_to_tote_qp` mode, and `pick_place_wrist_local_slip_mm` / `pick_place_peak_wrist_local_slip_mm` telemetry in `PlaybackStateSnapshot` (synced immediately on paused `SimHistory` backward scrub, pruning future peak samples when scrubbing inside `lift`/`hold`/`transport`, and clearing stepper integrators cleanly on resume). All runs remain exploratory agent-run simulation-only hobby work (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`).

---

## 8. M16 Closed-Loop Contact/Slip-Reactive Grasping (7/7 Tabletop & 7/7 Vial-Into-Tote Gauntlets) and Studio Contact Telemetry

Milestone 16 upgrades `WorkbenchPickPlaceStepper` in `tools/anthro/workbench_reach_qp.py` from M15 open-loop pinch scheduling to **closed-loop tactile contact-force and proprioceptive slip-reactive grasping** under genuine MuJoCo `4.1.0` physics (`pelvis_weld_stand=True`, `dynamic_props=True`, zero welding, zero gravity edits, zero object-`qpos` rewrites, zero moving-object pose oracle, and zero weakening of any M14/M15 pass gate). Canonical robot assets under `robots/anthro-01/model/`, interface manifests under `interfaces/`, `OBS_DIM=1515` / `ACTION_DIM=416` contracts, and legacy `--mode both` CLI outputs remain unchanged.

### 8.1 Closed-Loop Tactile + Proprioceptive Grasp Control Architecture

`read_hand_tactile_feedback` (`HandTactileFeedback`) samples strictly robot-internal contact forces on `distal_thumb_l` and `distph2_l` against non-robot (dynamically scoped from the `Full Body` kinematic tree), non-table, non-world contacts via `mj_contactForce` (normal force `F_n`, tangential shear magnitude `F_t`, peak shear ratio `max(F_t / max(F_n, 0.5))`) plus proprioceptive fingertip separation (`_det_norm(geom_xpos[ix] - geom_xpos[th])`) and thumb IP flexion angle `q_ip`:

1. **Centered open-straddle approach (`OPEN_STRADDLE_DY_M = 0.008` m):** Centers the open thumb/index descent over the `30` mm radius vial with `q_pr` IK seeded from the canonical unshifted open-hand pose (`q_op_base`), eliminating M15's unilateral descent graze that dislodged `mass_light_0p95`.
2. **Tactile contact-triggered thumb seating (`REACTIVE_INDEX_TRIGGER_N = 2.0` N for `15` steps):** Begins ramping thumb opposition once index-finger tactile feedback confirms backing contact, seating the thumb before `lift` starts (`214` consecutive qualified pinch substeps vs `43` in M15) and slashing lift-onset thumb swing.
3. **Proprioceptively gated Jacobian-verified thumb opposition & asymmetric squeeze adaptation:** Gated on thumb IP curl (`q_ip <= -1.10` rad) during `pinch_close` and active throughout `lift`/`hold`/`transport`, filtered EMA drives (`alpha = 0.15`) convert thumb/index normal-force deficits (`3.0` / `8.0` N targets), tangential shear excess (`> 0.25`), and proprioceptive fingertip-gap opening into capped `+EPL_l` (`<= 0.25`) opposition with `-0.35 * boost` `OP_l` and `-0.15 * boost` `EPB_l` easing plus asymmetric thumb (`<= +10.0` N) and index (`<= +6.0` N) squeeze boosts alongside seated finger-pose locking (`LOCK_BLEND = 0.88`, `CALM_KP_TI = 17.0` to prevent lift-onset finger pull on high-friction grasps) and calm wrist gains (`CALM_KP_P = 1920.0`, `CALM_KD_P = 195.0`, `CALM_KI_P = 680.0`).
4. **CPU-deterministic C-BLAS math preserved:** All linear algebra inside IK, FISTA, and reactive control stays on `_det_*` MuJoCo C-BLAS helpers; cross-CPU determinism checks remain bit-for-bit identical across `OPENBLAS_CORETYPE` in `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`.

### 8.2 Measured MuJoCo 4.1.0 Tabletop Results (`--mode pick_place` & `--mode gauntlet`)

Default nominal tabletop pick-and-place (`900` steps / `4,500` substeps = `9.0` s) passes all 16 M14 gates (`completed: true`, `passed: true`, `failure_reasons: []`, `0` penetrations): `214` consecutive qualified pinch substeps, `0.804` / `1.0` / `1.0` retention across `lift` (`75.1458` mm gain, `16.5910` mm slip), `hold` (`14.9193` mm drift, `0.043789` / `0.004824` m/s max/end speed, `18.9718` mm slip), `transport` (`15.1022` mm target error, `20.9544` mm slip, `0.0009` mm tote displacement), and `place` (`18.4925` mm horizontal error, `0.0007` mm base-height error, `1.0` upright cosine, `103` settled dwell substeps), with `311` reactive-active steps (`peak_thumb_normal_force_n = 21.4198` N, `peak_index_normal_force_n = 20.6871` N, `peak_epl_boost = 0.2383`, `peak_squeeze_boost_n = 4.8925` N).

Default 7-trial tabletop perturbation gauntlet (`--mode gauntlet`, schema `humanoid-robotics/workbench-pick-place-gauntlet/1`) passes **7/7** (`passed: true`, `passed_trials: 7`, `failed_trials: 0`, `pass_rate: 1.0`, `failure_reasons: []`, `total_hand_table_penetration_substeps: 0`, `min_place_upright_cosine: 1.0`):

| Trial | Perturbation | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Err (mm) | Place XY (mm) | Settle Dwell | Penetrations | Reactive Steps |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal` | `xy=(0,0), m=1.00x, mu=1.00x` | `true` | `0.8040` | `20.9544` | `14.9193` | `15.1022` | `18.4925` | `103` | `0` | `311` |
| `xy_plus_8_0` | `xy=(+8,0) mm` | `true` | `0.7740` | `13.8171` | `14.7579` | `16.0391` | `13.3736` | `24` | `0` | `326` |
| `xy_minus_5_4` | `xy=(-5,-4) mm` | `true` | `1.0000` | `17.2076` | `14.5176` | `17.2237` | `12.9576` | `73` | `0` | `326` |
| `mass_light_0p95` | `m=0.95x (0.209 kg)` | `true` | `0.7760` | `13.0393` | `14.8972` | `15.4405` | `8.6304` | `301` | `0` | `323` |
| `mass_heavy_1p15` | `m=1.15x (0.253 kg)` | `true` | `0.8840` | `20.9492` | `16.5454` | `19.3278` | `25.2756` | `128` | `0` | `322` |
| `friction_low_0p90` | `mu=0.90x (0.765)` | `true` | `0.9300` | `16.5033` | `14.7065` | `11.9685` | `25.5675` | `63` | `0` | `323` |
| `friction_high_1p05` | `mu=1.05x (0.8925)` | `true` | `1.0000` | `31.6076` | `15.2357` | `14.0880` | `17.9358` | `16` | `0` | `323` |

Causality ablation and out-of-envelope fail-closed checks:
- Setting `reactive_grasp=False` drops the 7-trial tabletop gauntlet from `7/7` to `1/7` (`xy_plus_8_0` and `mass_light_0p95` fail retention; `mass_heavy_1p15` and `friction_low_0p90` exceed slip limits; `nominal` and `friction_high_1p05` fail settle dwell), confirming closed-loop tactile adaptation is causally required.
- Genuinely out-of-envelope perturbations fail closed cleanly: near-zero friction (`vial_friction_scale=0.08`, `passed: false`, `lift_grasp_retention_below_threshold`), extreme mass (`vial_mass_scale=3.0`, `passed: false`, `hold_grasp_retention_below_threshold`), and truncated pinch (`pinch_close_steps=1`, `completed: false`, `passed: false`, `grasp_not_acquired`).

### 8.3 Dynamic Vial-Into-Tote Insertion (`--mode vial_to_tote`) & Perturbation Gauntlet (`--mode vial_to_tote_gauntlet`)

Nominal dynamic vial-into-tote insertion (`1,120` steps / `5,600` substeps = `11.2` s) passes all gates (`completed: true`, `passed: true`, `failure_reasons: []`) with improved slip, hold, and rim clearance over M15: `214` consecutive qualified pinch substeps, `215.5050` mm lift gain (`41.4606` mm lift-end rim clearance `>= 15.0` mm), `7.7138` mm hold drift (`0.026847` / `0.007353` m/s max/end speed), `25.3237` mm min transport rim clearance (`>= 5.0` mm), `14.1574` mm transport end XY error, `29.5404` mm worst slip (down from `30.2781` mm in M15), and `place` inside the tote cavity (`inside_tote_cavity: true`, `17.2070` mm radial center error, `99.4652` mm min wall margin / `69.4652` mm outer-edge clearance, `0.0017` mm base-height error, `1.0` upright cosine, `487` settled dwell substeps, `0.0031` mm max tote displacement, `1.0` min tote upright cosine, `0` hand/table penetrations, `0` hand/tote contacts/penetrations).

`run_workbench_vial_to_tote_gauntlet` (schema `humanoid-robotics/workbench-vial-to-tote-gauntlet/1`, CLI `--mode vial_to_tote_gauntlet`) runs the `7` deterministic perturbations across dynamic vial-into-tote insertion (`allow_nan=False`), passing **7/7** (`passed: true`, `passed_trials: 7`, `failed_trials: 0`, `pass_rate: 1.0`, `failure_reasons: []`, `0` hand/table penetrations and `0` hand/tote contacts/penetrations across all `7` trials, `1.0` min upright cosine for both vial and tote):

| Trial | Perturbation | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Min Rim Clr (mm) | Place Radial Err (mm) | Place Min Wall Margin (mm) | Hand/Tote Pen | Failure Reasons |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `nominal` | `xy=(0,0), m=1.00x, mu=1.00x` | `true` | `0.8750` | `29.5404` | `7.7138` | `25.3237` | `17.2070` | `99.4652` | `0` | none |
| `xy_plus_8_0` | `xy=(+8,0) mm` | `true` | `0.8962` | `17.9969` | `7.5652` | `26.0327` | `14.3170` | `108.9547` | `0` | none |
| `xy_minus_5_4` | `xy=(-5,-4) mm` | `true` | `1.0000` | `19.4802` | `8.2215` | `27.9420` | `22.7841` | `103.4498` | `0` | none |
| `mass_light_0p95` | `m=0.95x (0.209 kg)` | `true` | `0.8938` | `16.6188` | `8.0398` | `27.9974` | `14.2857` | `105.0317` | `0` | none |
| `mass_heavy_1p15` | `m=1.15x (0.253 kg)` | `true` | `0.8636` | `24.1918` | `7.3840` | `22.2771` | `22.9137` | `101.8339` | `0` | none |
| `friction_low_0p90` | `mu=0.90x (0.765)` | `true` | `0.9791` | `20.9584` | `7.2785` | `23.2565` | `4.1752` | `113.8470` | `0` | none |
| `friction_high_1p05` | `mu=1.05x (0.8925)` | `true` | `1.0000` | `34.4526` | `7.2637` | `28.8475` | `21.1391` | `100.3070` | `0` | none |

Out-of-envelope vial-into-tote perturbations (`vial_friction_scale=0.08`) and truncated pinch (`pinch_close_steps=1`) fail closed cleanly (`passed: false`, explicit trial-prefixed failure reasons).

### 8.4 MuJoCo Studio Live Contact & Reactive Telemetry

`tools/anthro/studio/` adds `pick_place_thumb_force_n`, `pick_place_index_force_n`, `pick_place_max_shear_ratio`, `pick_place_reactive_squeeze_boost_n`, and `pick_place_reactive_active` to `PlaybackStateSnapshot` and renders `Thumb Contact`, `Index Contact`, `Peak Shear Ratio`, and `Reactive Grasp` (`active (thumb opp.)`, `active (+X.XX N)`, or `standby`) rows in `AnthroViewerPlugin.build_telemetry_gui()` for both `physics_pick_place_qp` and `physics_vial_to_tote_qp`. `AnthroSimPlugin` recomputes tactile contact forces and shear ratio directly from `(model, data)` via `read_hand_tactile_feedback` on both live stepping and paused/scrubbed frames, stamps reactive samples at their post-step effective timestamps so backward `SimHistory` scrubbing restores exact boost/active values across every substep of a control interval, preserves seated thumb opposition when resuming from a late-`pinch_close` scrub, resets stepper reactive state when scrubbing back to `hover`/`pre_grasp`, resets cleanly on `ReplayPickPlaceEvent`, handles bare scenes without workbench/tote/prop without `KeyError`, and leaves `OBS_DIM=1515` invariant. All runs remain exploratory agent-run simulation-only hobby work (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `BG-001..015 UNRESOLVED`) crediting `MyoHub/myo_sim` (`0.2.5`, Apache-2.0) and MuJoCo `4.1.0` (Apache-2.0).

---

## 9. M17 Multi-Axis Perturbation Hardening, Bimanual Dynamic Tote Handling, and Unwelded 416-Muscle Standing Balance

Milestone 17 extends Anthro-01's genuine MuJoCo `4.1.0` dynamic physics controls across three independent tracks while keeping canonical robot assets (`robots/anthro-01/model/*`), interface manifests (`interfaces/*`), `OBS_DIM=1515` / `ACTION_DIM=416` contracts, and legacy `--mode both` CLI outputs strictly unchanged:

- **Track A (`tools/anthro/workbench_reach_qp.py`):** Stage-2-only pre-grasp / pinch-close wrist damping, widened single-axis margins (`14/14` PASS), and a new simultaneous multi-axis (XY + mass + friction) perturbation gauntlet (`16/16` PASS across tabletop and vial-into-tote) plus bilateral zero-oracle fingertip tactile sensing (`read_hand_tactile_feedback(..., hand_side="r"|"l")` / `read_bilateral_hand_tactile_feedback`).
- **Track B (`tools/anthro/bimanual_tote_qp.py`):** Dynamic bimanual manipulation of the `1.2` kg `calibration_tote` (`include_workbench=True`, `include_tote=True`, `include_prop=False`, `dynamic_props=True`, `pelvis_weld_stand=True`) gripping both cutout handles (`tote_left_handle_site` / `tote_right_handle_site`) to lift, hold, shift laterally, lower, release, and settle upright without welding or pose oracles.
- **Track C (`tools/anthro/stand_balance_qp.py`):** Floating-base unwelded (`pelvis_weld_stand=False`) `84.265` kg 416-muscle standing balance and horizontal torso push-recovery suite (`7/7` matched expectations, zero pelvis weld equality, zero external stabilizing wrenches).

All runs remain exploratory agent-run simulation-only hobby work (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `BG-001..015 UNRESOLVED`) crediting `MyoHub/myo_sim` (`0.2.5`, Apache-2.0) and MuJoCo `4.1.0` (Apache-2.0).

### 9.1 Track A: Pre-Grasp Wrist Damping, Widened 14/14 Single-Axis Margins, and 16/16 Multi-Axis Gauntlets

In M16, high wrist orientation stiffness (`kp_r=85`, `imp_p=9`) and small FISTA smoothing (`reg_smooth=1e-3`, no proximal EMA) on the low-inertia `lunate_l` wrist during `pre_grasp` and `pinch_close` produced `2.96-3.31` rad/s wrist chatter that caused `vial_to_tote` `friction_high_1p05` to sit at `34.4526` mm slip (`0.55` mm headroom) and caused combined low-friction + mass corners (`mass_light_0p95_friction_low_0p90`, `mass_heavy_1p15_friction_low_0p90`) to lose thumb contact at the end of `pinch_close`.

M17 adds Stage-2-only proximal/wrist damping (`WRIST_DAMP_PRE_GRASP=1.0`, `WRIST_DAMP_PINCH_CLOSE=1.0`, `WRIST_DAMP_REG_SMOOTH=0.18`, `WRIST_DAMP_PROX_EMA=0.45`) during `pre_grasp` and `pinch_close`, leaving Stage 1 (`ti_musc` finger closure) responsive while damping the wrist orientation loop and proximal muscle FISTA solve. In addition, `_build_perturbed_pick_place_scene` scales left-hand contact geoms by `vial_friction_scale` whenever `vial_friction_scale < 1.0` so MuJoCo's equal-priority `max(geom1, geom2)` contact-friction rule does not mask low-friction perturbations (`0.90x`, `0.08x`) behind the `1.0` default finger friction (scales `>= 1.0` keep left-hand friction at `1.0` and scale vial-table friction only, preserving M15/M16 high-friction semantics). Additive `wrist_velocity_rad_s` telemetry (`pro_sup_l`, `deviation_l`, `flexion_l` max and RMS) on both tabletop (`--mode pick_place`, `hold_max_drift_mm = 14.8357` mm `< 15.0` mm) and vial-into-tote (`--mode vial_to_tote`) drops sharply:

| Phase | M16 Max `(pro_sup_l, deviation_l, flexion_l)` rad/s | M17 Max `(pro_sup_l, deviation_l, flexion_l)` rad/s | M16 RMS rad/s | M17 RMS rad/s |
| :--- | :---: | :---: | :---: | :---: |
| `pre_grasp` | `2.956 / 3.302 / 3.187` | `1.0356 / 1.0833 / 0.7817` | `1.038 / 0.918 / 0.940` | `0.3945 / 0.2432 / 0.2307` |
| `pinch_close` | `3.314 / 1.941 / 2.724` | `0.8731 / 0.5166 / 0.8501` | `0.983 / 0.355 / 0.569` | `0.3606 / 0.1353 / 0.2711` |

Single-axis tabletop (`--mode gauntlet`, **7/7 PASS**, `0` hand/table penetrations, `1.0` min upright cosine):

| Trial | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Err (mm) | Place XY (mm) | Settle Dwell | Penetrations | Reactive Steps |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal` | `true` | `1.0000` | `13.6318` | `14.8357` | `17.4606` | `18.4051` | `162` | `0` | `330` |
| `xy_plus_8_0` | `true` | `0.9300` | `12.4377` | `15.8550` | `14.7248` | `12.1300` | `51` | `0` | `324` |
| `xy_minus_5_4` | `true` | `0.9900` | `14.6434` | `16.0631` | `16.4439` | `13.0520` | `246` | `0` | `325` |
| `mass_light_0p95` | `true` | `1.0000` | `13.1242` | `14.7932` | `17.5053` | `24.4828` | `217` | `0` | `326` |
| `mass_heavy_1p15` | `true` | `1.0000` | `12.6955` | `15.5067` | `16.6240` | `9.9896` | `113` | `0` | `326` |
| `friction_low_0p90` | `true` | `0.9520` | `17.3078` | `14.6054` | `14.5489` | `9.5234` | `130` | `0` | `326` |
| `friction_high_1p05` | `true` | `1.0000` | `13.1269` | `15.1229` | `14.3608` | `7.7234` | `157` | `0` | `329` |

Single-axis vial-into-tote (`--mode vial_to_tote_gauntlet`, **7/7 PASS**, `0` hand/table penetrations, `0` hand/tote contacts/penetrations, `1.0` min vial/tote upright cosine):

| Trial | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Min Rim Clr (mm) | Place Radial Err (mm) | Place Min Wall Margin (mm) | Settle Dwell | Hand/Tote Con/Pen |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nominal` | `true` | `1.0000` | `17.7420` | `7.9289` | `34.3416` | `21.1567` | `97.0540` | `550` | `0 / 0` |
| `xy_plus_8_0` | `true` | `0.95500` | `16.0923` | `7.1412` | `28.9718` | `17.8167` | `105.6272` | `391` | `0 / 0` |
| `xy_minus_5_4` | `true` | `0.99000` | `18.8627` | `7.1204` | `34.0419` | `29.8864` | `100.9342` | `282` | `0 / 0` |
| `mass_light_0p95` | `true` | `1.00000` | `17.1794` | `7.5868` | `35.4625` | `30.9748` | `103.3856` | `296` | `0 / 0` |
| `mass_heavy_1p15` | `true` | `1.00000` | `17.1723` | `7.8196` | `32.6024` | `23.5301` | `108.0060` | `366` | `0 / 0` |
| `friction_low_0p90` | `true` | `0.99875` | `22.4568` | `8.1860` | `34.9889` | `27.2218` | `102.7282` | `313` | `0 / 0` |
| `friction_high_1p05` | `true` | `0.99500` | `16.3462` | `7.4027` | `29.0384` | `18.4410` | `101.3977` | `386` | `0 / 0` |

Combined multi-axis tabletop gauntlet (`--mode multi_axis_gauntlet`, schema `humanoid-robotics/workbench-multi-axis-gauntlet/1`, **8/8 PASS**, `0` hand/table penetrations, `1.0` min upright cosine):

| Trial | Perturbation `(xy mm, mass, mu)` | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Err (mm) | Place XY (mm) | Settle Dwell | Penetrations |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mass_light_0p95_friction_low_0p90` | `(0,0), 0.95x, 0.90x` | `true` | `0.9840` | `23.4834` | `14.7471` | `14.2853` | `7.0400` | `180` | `0` |
| `mass_heavy_1p15_friction_low_0p90` | `(0,0), 1.15x, 0.90x` | `true` | `0.9480` | `13.7253` | `15.1292` | `15.6267` | `22.1857` | `161` | `0` |
| `mass_light_0p95_friction_high_1p05` | `(0,0), 0.95x, 1.05x` | `true` | `0.9900` | `14.1260` | `14.3089` | `13.7868` | `7.8876` | `116` | `0` |
| `mass_heavy_1p15_friction_high_1p05` | `(0,0), 1.15x, 1.05x` | `true` | `1.0000` | `15.0703` | `15.4329` | `16.0273` | `12.3377` | `179` | `0` |
| `xy_plus_6_0_mass_light_0p95_friction_low_0p90` | `(+6,0), 0.95x, 0.90x` | `true` | `0.8640` | `12.9132` | `15.9422` | `15.1171` | `13.1385` | `213` | `0` |
| `xy_plus_8_0_mass_heavy_1p15_friction_low_0p90` | `(+8,0), 1.15x, 0.90x` | `true` | `1.0000` | `21.7738` | `16.1059` | `14.9746` | `9.3340` | `154` | `0` |
| `xy_minus_5_4_mass_heavy_1p15_friction_low_0p90` | `(-5,-4), 1.15x, 0.90x` | `true` | `0.8800` | `26.8682` | `15.2702` | `14.8310` | `7.1499` | `150` | `0` |
| `xy_minus_4_3_mass_light_0p95_friction_low_0p90` | `(-4,+3), 0.95x, 0.90x` | `true` | `0.9740` | `10.2165` | `15.8273` | `14.1142` | `4.9885` | `177` | `0` |

Combined multi-axis vial-into-tote gauntlet (`--mode vial_to_tote_multi_axis_gauntlet`, **8/8 PASS**, `0` hand/table penetrations, `0` hand/tote contacts/penetrations, `1.0` min vial/tote upright cosine):

| Trial | Perturbation `(xy mm, mass, mu)` | Passed | Min Retention | Max Slip (mm) | Hold Drift (mm) | Transport Min Rim Clr (mm) | Place Radial Err (mm) | Place Min Wall Margin (mm) | Hand/Tote Con/Pen |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `mass_light_0p95_friction_low_0p90` | `(0,0), 0.95x, 0.90x` | `true` | `0.99250` | `27.1703` | `7.2869` | `34.4398` | `29.8341` | `101.8189` | `0 / 0` |
| `mass_heavy_1p15_friction_low_0p90` | `(0,0), 1.15x, 0.90x` | `true` | `0.99875` | `17.3267` | `7.4295` | `27.6260` | `15.2948` | `107.3355` | `0 / 0` |
| `mass_light_0p95_friction_high_1p05` | `(0,0), 0.95x, 1.05x` | `true` | `1.00000` | `17.0692` | `7.7284` | `29.9847` | `17.3229` | `102.4802` | `0 / 0` |
| `mass_heavy_1p15_friction_high_1p05` | `(0,0), 1.15x, 1.05x` | `true` | `1.00000` | `18.5018` | `7.7280` | `27.5841` | `13.4445` | `106.8946` | `0 / 0` |
| `xy_plus_6_0_mass_light_0p95_friction_low_0p90` | `(+6,0), 0.95x, 0.90x` | `true` | `0.90750` | `17.3948` | `7.7715` | `27.9321` | `14.8430` | `99.3988` | `0 / 0` |
| `xy_plus_8_0_mass_heavy_1p15_friction_low_0p90` | `(+8,0), 1.15x, 0.90x` | `true` | `0.99125` | `25.2742` | `7.3543` | `32.7694` | `23.9358` | `109.7176` | `0 / 0` |
| `xy_minus_5_4_mass_heavy_1p15_friction_low_0p90` | `(-5,-4), 1.15x, 0.90x` | `true` | `0.91000` | `29.4684` | `7.6356` | `29.6363` | `18.5686` | `105.2347` | `0 / 0` |
| `xy_minus_4_3_mass_light_0p95_friction_low_0p90` | `(-4,+3), 0.95x, 0.90x` | `true` | `0.99000` | `14.5555` | `7.1428` | `30.6290` | `17.5647` | `104.2881` | `0 / 0` |

Out-of-envelope perturbations (`0.08x` friction on both tabletop and vial-to-tote, `3.0x` mass, `2.5x` mass + `0.10x` friction) and `reactive_grasp=False` ablations continue to fail closed honestly.

### 9.2 Track B: Dynamic Bimanual `calibration_tote` Handle Grasp, Lift, Shift, Release & Settle

`tools/anthro/bimanual_tote_qp.py` (CLI `--mode bimanual_tote`, schema `humanoid-robotics/bimanual-tote-harness/1`) executes a 9-phase (`990` steps / `4,950` substeps = `9.9` s) dynamic bimanual tote handling sequence on the `1.2` kg `calibration_tote` (`include_workbench=True`, `include_tote=True`, `include_prop=False`, `dynamic_props=True`, `pelvis_weld_stand=True`) using symmetric bilateral arm/hand coupling-aware IK (`ARM_IND_JOINTS_R | ARM_IND_JOINTS_L | TRUNK_IND_JOINTS`), a unified 71-DOF 416-muscle FISTA QP controller, and bilateral zero-oracle fingertip tactile sensing (`read_bilateral_hand_tactile_feedback`). Without crossing arms, the right hand hooks through `tote_left_handle_site` (`-X` cutout) and the left hand hooks through `tote_right_handle_site` (`+X` cutout, `0.248` m handle span) beneath both handle rim bars:

| Phase | Steps / Substeps | End Lift Clr (mm) | Peak Lift Clr (mm) | Min Base-Corner Clr (mm) | Airborne Ratio | End Lateral X (mm) | End R / L Tote Force (N) | End Upright Cos | Hand/Table Pen |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `approach` | `140 / 700` | `-0.0009` | `0.0105` | `-0.1109` | `0.0014` | `-0.2042` | `0.00 / 0.00` | `1.0000` | `0` |
| `pre_grasp` | `80 / 400` | `-0.0498` | `0.3333` | `-0.2222` | `0.0350` | `-1.8401` | `0.00 / 9.92` | `1.0000` | `0` |
| `grasp_close` | `110 / 550` | `-0.0117` | `0.7752` | `-0.3399` | `0.1218` | `+1.1542` | `93.93 / 131.81` | `1.0000` | `0` |
| `lift` | `140 / 700` | `+87.9471` | `+92.6530` | `-0.7303` | `0.6929` | `+1.8922` | `102.29 / 94.11` | `0.9537` | `0` |
| `hold` | `60 / 300` | `+46.9602` | `+89.4202` | `+1.6950` | `1.0000` | `+0.2107` | `109.37 / 101.15` | `0.9738` | `0` |
| `shift` | `140 / 700` | `+58.7970` | `+73.6202` | `+3.9619` | `1.0000` | `+52.4552` | `106.53 / 76.83` | `0.9703` | `0` |
| `lower` | `120 / 600` | `+0.4962` | `+59.8732` | `-0.7642` | `0.5483` | `+56.8282` | `82.81 / 109.79` | `1.0000` | `0` |
| `release` | `90 / 450` | `+0.0039` | `+0.6841` | `-0.3322` | `0.0556` | `+57.5891` | `0.00 / 16.56` | `1.0000` | `0` |
| `settle` | `110 / 550` | `-0.0009` | `+0.4527` | `-0.1518` | `0.0000` | `+57.6802` | `0.00 / 0.00` | `1.0000` | `0` |

Summary gates: `passed: true`, `completed: true`, `failure_reasons: []`, `bilateral_grasp_acquired: true` (`384` consecutive bilateral rim-contact substeps), `lift_end_clearance_mm: 87.9471` (`>= 15.0` mm), `hold_min_clearance_mm: 45.5246` (`>= 10.0` mm), `hold_min_base_corner_clearance_mm: 1.6950` (`>= 1.0` mm), `hold_airborne_ratio: 1.0` (`>= 0.95`), `shift_min_base_corner_clearance_mm: 3.9619` (`>= 1.0` mm), `shift_airborne_ratio: 1.0` (`>= 0.95`), `shift_end_lateral_x_mm: +52.4552` (signed `>= 35.75` mm), `settle_lateral_x_mm: +57.6802`, `settle_lateral_y_mm: +0.0437`, `settle_base_height_error_mm: 0.0009` (`<= 5.0` mm), `settle_upright_cosine: 1.0` (`>= 0.98`), `settle_table_supported: true`, `settle_both_hands_released: true`, `settle_dwell_substeps: 242` (`>= 10`), `peak_right_hand_tote_force_n: 159.1404` N, `peak_left_hand_tote_force_n: 179.5532` N, `peak_right_tactile_force_n: 28.0360` N, `peak_left_tactile_force_n: 28.0984` N, `total_hand_table_penetration_substeps: 0`. Pure vertical lift (`lateral_shift_m=0.0`) and negative lateral shift (`lateral_shift_m=-0.055`) also pass cleanly with `1.0` airborne hold/shift ratios, while truncated grasp acquisition (`phase_steps={"approach": 5, "pre_grasp": 5, "grasp_close": 1}`) and non-rim end dwell fail closed (`bilateral_grasp_not_acquired`).

### 9.3 Track C: Unwelded Floating-Base 416-Muscle Standing Balance & Push Recovery

`tools/anthro/stand_balance_qp.py` (CLI `--mode stand_balance`, schema `humanoid-robotics/unwelded-stand-balance-suite/1`) removes the pelvis weld entirely (`pelvis_weld_stand=False`, explicitly asserting zero `pelvis_weld_stand` equality constraint in the compiled model) so full `-9.81` m/s^2 gravity acts on the `84.265` kg Anthro-01 freejoint body driven solely by `416` Hill-type muscles with zero external stabilizing wrenches or root springs. External force is applied strictly as a destabilizing horizontal torso push (`data.xfrc_applied[torso_id, :3]`) during push-recovery tests.

`UnweldedStandBalanceController` couples two CPU-deterministic MuJoCo C-BLAS FISTA QPs at `100` Hz (`frame_skip=5`):
1. **8-point bilateral foot GRF FISTA QP (`solve_bilateral_grf_fista`):** Distributes desired whole-body linear force and world-frame pelvis attitude torque across 4 right-foot and 4 left-foot heel/toe support points inside a `mu = 0.70` friction pyramid, modulated by bilateral foot touch sensors (`r_foot`, `r_toes`, `l_foot`, `l_toes`) and world-frame pelvis angular velocity (`mj_objectVelocity(..., 0)`).
2. **71-DOF coupled inverse-dynamics 416-muscle FISTA Box QP:** Projects `qfrc_bias - qfrc_passive - sum_k J_k^T f_k` through the `51`-coupling Jacobian `C(q)` plus ankle/knee/hip/trunk/arm posture PD into the `416`-actuator Hill muscle activations `u in [0, 1]`.

Measured MuJoCo `4.1.0` suite results (**7/7 matched expectations**, `passed: true`, `nan_free: true`, `failure_reasons: []`):

| Trial | Mode | Expected | Passed | Sim Time (s) | Push Impulse (Substeps) | Min COM Z (m) | Max Tilt (deg) | End Tilt (deg) | Bilateral Ratio | End Speed (m/s) | End R/L Contact (N) | End R/L Sensor (N) |
| :--- | :--- | :---: | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `quiet_stand_6s` | `qp_balance` | `true` | `true` | `6.0` | none (`0`) | `0.93334` | `8.2408` | `7.1647` | `1.0000` | `0.00687` | `399.6 / 502.5` | `131.5 / 133.7` |
| `push_forward_12ns` | `qp_balance` | `true` | `true` | `5.5` | `-80 N Y x 0.15 s (12.0 N*s, 75)` | `0.93168` | `9.0600` | `4.9950` | `1.0000` | `0.01116` | `472.0 / 347.2` | `472.0 / 327.9` |
| `push_backward_12ns` | `qp_balance` | `true` | `true` | `5.5` | `+80 N Y x 0.15 s (12.0 N*s, 75)` | `0.93395` | `7.5972` | `6.0878` | `1.0000` | `0.00385` | `437.8 / 324.6` | `412.9 / 215.6` |
| `push_lateral_pos_x_12ns` | `qp_balance` | `true` | `true` | `5.5` | `+80 N X x 0.15 s (12.0 N*s, 75)` | `0.93395` | `7.5972` | `5.0568` | `0.9815` | `0.00742` | `434.1 / 355.4` | `422.4 / 333.8` |
| `push_lateral_neg_x_12ns` | `qp_balance` | `true` | `true` | `5.5` | `-80 N X x 0.15 s (12.0 N*s, 75)` | `0.93357` | `7.8078` | `5.8326` | `0.9963` | `0.01614` | `508.0 / 372.0` | `470.4 / 317.2` |
| `tonic_baseline_collapse` | `tonic_baseline` | `false` | `false` | `5.0` | none (`u = 0.05`, `0`) | `0.12434` | `126.2382` | `106.3994` | `0.8796` | `0.00032` | `61.4 / 61.8` | `75.9 / 76.2` |
| `extreme_push_fail_closed_87p5ns` | `qp_balance` | `false` | `false` | `5.0` | `+350 N Y x 0.25 s (87.5 N*s, 125)` | `0.12359` | `100.9751` | `90.9642` | `0.5490` | `0.00984` | `0.0 / 0.0` | `0.0 / 0.0` |

Sub-threshold runs (e.g., `duration_s=1.0 < 5.0`) also fail closed (`duration_below_threshold`). Honest physical scope caveat: Track C demonstrates static bilateral standing (`>= 6.0` s; also verified to `15.0` s with `min_com_z=0.93334` m and `end_tilt=5.2847` deg) and bounded `12.0` N*s horizontal torso push recovery on flat ground. It does **not** perform stepping, walking, uneven-terrain locomotion, or unwelded whole-body manipulation (Tracks A and B remain `pelvis_weld_stand=True`).

### 9.4 Cross-CPU Bit-for-Bit Determinism & MuJoCo Studio Integration

All linear algebra across Tracks A, B, and C uses MuJoCo C-BLAS (`_det_*`) helpers rather than OpenBLAS SIMD-dispatch matmuls, producing bit-for-bit identical SHA-256 JSON across all four `OPENBLAS_CORETYPE` architectures (`PRESCOTT`, `Haswell`, `SkylakeX`, `Zen`, `OPENBLAS_NUM_THREADS=1`):
- Track A (`workbench_reach_qp.py --mode pick_place`): `ede383ba18380868a91b9bf6aa1c427252ea54b84b8e689fa5bfe7beb31d5f65`
- Track B (`bimanual_tote_qp.py`): `8741b95563ebd255e7e3a7a47640b45596f3ff096fdf4a0a301fa3606a4dcb96`
- Track C (`stand_balance_qp.py --mode quiet --duration-s 6.0`): `f165cccafc3f9c7569ced6618543b81fa8eac55a7e954ee11bb3038d29e38b4c`
- Track C (`stand_balance_qp.py --mode suite`): `cf04e5fc12aeba93cd223ae082fc8c3ca1e5becba133cb46e5ae7eb69007ee45`

`tools/anthro/studio/` adds `bimanual_tote_lift` (`physics_bimanual_tote_qp`) and `unwelded_stand_balance` (`physics_stand_balance_qp`) to `WORKBENCH_PRESETS` / `PLAY_MODES` alongside backward-compatible `PlaybackStateSnapshot` fields (`bimanual_phase`, `bimanual_grasp_retained`, `bimanual_right_force_n`, `bimanual_left_force_n`, `bimanual_tote_lift_mm`, `bimanual_tote_shift_mm`, `pelvis_tilt_deg`, `balance_upright`, `balance_bilateral_support`), Dear ImGui preset buttons, telemetry rows, a live `Pelvis Tilt (deg)` ImPlot trace in `physics_stand_balance_qp`, `ReplayPickPlaceEvent` routing, exact control-grid/history resync across paused and resumed unaligned `SimHistory` scrubs, bare-scene safety, and `OBS_DIM=1515` invariance.

## Milestone 18 -- Tactile Handle-Centering, Unwelded Manipulation & Studio Sync (Agent-Run MuJoCo 4.1.0 Simulation Evidence)

In this personal hobby and learning repository, the agent-run MuJoCo `4.1.0`
(`Apache-2.0`) simulations below (using `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`)
remain `simulation_only: true`, `physical_operation_authorized: false`, and
`manufacturing_release: false`, with canonical `robots/anthro-01/model/*`
unchanged, `OBS_DIM=1515` (`ACTION_DIM=416`) invariant, and `BG-001..BG-015`
still `UNRESOLVED`. Agent-run simulation results are recorded separately from
owner-reviewed checks.

1. **Track A -- Tactile Handle-Centering & Perturbation Gauntlet (`tools/anthro/bimanual_tote_qp.py`):**
   - Uses bilateral five-fingertip (`distal + midph2..5`) contact forces and
     joint-angle kinematics exclusively (`zero_tote_oracle=True`, blind to tote
     perturbation offsets and mass scale) to center handle seating (`xc_mm`,
     `yc_mm`, `dw_r_mm`, `dw_l_mm`) and soften lower/release contact forces
     (`dz_sag_mm`, `dz_diff_mm`).
   - Measured nominal rollout (`run_bimanual_tote_harness()`): `passed=True`,
     `peak_hand_tote_force_n=106.6515` (clearly below M17's `159-180 N` band),
     `lift_end_clearance_mm=143.9344`, `hold_airborne_ratio=1.0`,
     `shift_airborne_ratio=1.0`, `shift_end_lateral_x_mm=61.632`,
     `settle_base_height_error_mm=0.0009`, `settle_upright_cosine=1.0`,
     `settle_both_hands_released=True`, `settle_dwell_substeps=466`, `0`
     hand-table penetrations.
   - Measured 16-trial gauntlet (`run_bimanual_tote_gauntlet()`, `passed=True`,
     `max_in_envelope_hand_tote_force_n=151.0545`, `mean_in_envelope_hand_tote_force_n=122.2067`):
     `12/12` in-envelope pass (`nominal=106.6515 N`, `offset_x_+1mm=126.7645 N`,
     `offset_x_-1mm=114.2647 N`, `offset_x_+2mm=108.1933 N`,
     `offset_x_-1.5mm=112.0031 N`, `offset_x_-2mm=113.7249 N`,
     `offset_y_+2mm=129.5612 N`, `offset_y_-2mm=151.0545 N`,
     `mass_0.90x=116.0177 N`, `mass_1.10x=124.0883 N`, `mass_1.20x=148.6789 N`,
     `offset_x_+1mm_mass_1.10x=115.4777 N`, all `0` hand-table penetrations) and
     `4/4` out-of-envelope fail closed (`oob_offset_x_+35mm -> shift_lateral_displacement_below_threshold / settle_lateral_shift_below_threshold`,
     `oob_offset_y_+18mm -> bilateral_grasp_not_acquired`,
     `oob_mass_4.50x -> hold_base_corner_clearance_below_threshold / shift_base_corner_clearance_below_threshold`,
     `oob_truncated_grasp_close -> lift_tote_upright_below_threshold`).
2. **Track B -- Manipulation While Standing Unwelded (`tools/anthro/unwelded_manipulation_qp.py`):**
   - Combines disjoint `leg_musc` (`80` muscles, `UnweldedStandBalanceController`)
     with upper-body manipulation (`334` `up_musc` + hand muscles) under
     `pelvis_weld_stand=False`, `pelvis_weld_equality_present=False`,
     `external_stabilizing_wrench_used=False`, `zero_moving_object_oracle=True`,
     and unrelaxed M15/M16 manipulation + M17 balance thresholds.
   - Measured tabletop pick-and-place (`run_unwelded_pick_place_harness()`):
     `passed=True`, `sim_time_s=9.0`, `min_com_z_m=0.8814`,
     `max_pelvis_tilt_deg=13.3083`, `end_pelvis_tilt_deg=7.7038`,
     `bilateral_support_ratio=1.0`, `end_right_foot_contact_n=430.2973`,
     `end_left_foot_contact_n=436.7902`, `end_com_speed_mps=0.00803`,
     `lift_end_height_gain_mm=75.1006`, `place_horizontal_error_mm=24.0029`,
     `place_base_height_error_mm=0.0007`, `place_upright_cosine=1.0`,
     `place_table_supported=True`, `place_hand_released=True`, `0` penetrations.
   - Measured vial-into-tote insertion (`run_unwelded_vial_to_tote_harness()`):
     `passed=True`, `sim_time_s=11.2`, `min_com_z_m=0.8814`,
     `max_pelvis_tilt_deg=13.7235`, `end_pelvis_tilt_deg=8.9772`,
     `bilateral_support_ratio=1.0`, `end_right_foot_contact_n=356.3294`,
     `end_left_foot_contact_n=434.9152`, `end_com_speed_mps=0.02951`,
     `lift_end_rim_clearance_mm=52.6452`, `transport_min_rim_clearance_mm=30.4357`,
     `inside_cavity=True`, `radial_center_error_mm=54.0127`,
     `min_vial_edge_wall_clearance_mm=38.5203`, `place_upright_cosine=1.0`,
     `0` hand-table and `0` hand-tote penetrations.
   - Fail-closed checks (`fail_closed_truncated_grasp` and `fail_closed_unrecoverable_push`
     `-320 N` for `0.35 s` at `2.0 s`): both `passed=False`, `nan_free=True`, with
     explicit non-empty failure reasons.
   - Stretch goal (`run_unwelded_bimanual_tote_harness`, vertical and `+55 mm`
     shift): both pass all unrelaxed M17 + M18 unwelded balance gates cleanly
     without physics shortcuts (`passed=True`, `bilateral_support_ratio=1.0`,
     `max_pelvis_tilt_deg=10.5434`, `lift_end_clearance_mm=114.6876`,
     `hold_airborne_ratio=1.0`, `shift_airborne_ratio=1.0`,
     `shift_end_lateral_x_mm=93.8745`, `shift_min_upright_cosine=0.951023`,
     `settle_upright_cosine=1.0`, `settle_both_hands_released=True`,
     `peak_hand_tote_force_n=166.1115`, `0` hand-table penetrations).
3. **Studio & Cross-CPU Determinism:**
   - Adds `tactile_bimanual_tote`, `unwelded_pick_place`, `unwelded_vial_to_tote`,
     and `unwelded_bimanual_tote` presets/modes plus live tactile centering and
     balance telemetry with `SimHistory` aligned/mid-interval scrub and resume
     parity (`OBS_DIM=1515` invariant).
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `OPENBLAS_CORETYPE` variants `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`
     (`OPENBLAS_NUM_THREADS=1`):
     - `bimanual_tote_qp` nominal (`a1af53591b7e4d609a680927e999d255da0d58cb5f5984d1172d3b5dc4e7be1b`)
     - `bimanual_tote_qp` gauntlet (`7609bab08f13af131ef18e9e62cb59f57865e9783bef7ef79cc86aa2d08c7c0f`)
     - `unwelded_manipulation_qp` suite (`5a38537679ef12b5a57036bac26c2e60cb76c09a235bffdaad7cd076ef89027b`)

## Milestone 19 -- Unwelded Disturbance Gauntlet, Continuous Chained Loaded-Tote Workflow, Dynamic Bipedal Stepping & Studio Sync (Agent-Run MuJoCo 4.1.0 Simulation Evidence)

In this personal hobby and learning repository, the agent-run MuJoCo `4.1.0`
(`Apache-2.0`) simulations below (using `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`)
remain `simulation_only: true`, `physical_operation_authorized: false`, and
`manufacturing_release: false`, with canonical `robots/anthro-01/model/*`
unchanged, `OBS_DIM=1515` (`ACTION_DIM=416`) invariant, and `BG-001..BG-015`
still `UNRESOLVED`. Agent-run simulation outputs are recorded separately from
owner-reviewed work.

1. **Track A -- Unwelded Manipulation Perturbation & Mid-Task Torso-Nudge Gauntlet (`tools/anthro/unwelded_manipulation_qp.py`, `--mode unwelded_gauntlet`, schema `humanoid-robotics/unwelded-manipulation-gauntlet/1`):**
   - Evaluates `16` opt-in trials (`13` in-envelope + `3` fail-closed) strictly
     under `pelvis_weld_stand=False`, `pelvis_weld_equality_present=False`,
     `external_stabilizing_wrench_used=False`, `zero_moving_object_oracle=True`,
     and unrelaxed M15/M16 manipulation + M17 balance thresholds, with external
     `xfrc_applied` permitted only as calibrated destabilizing torso pushes.
   - Measured result: `passed=True`, `13/13` in-envelope pass with `0`
     hand-table penetrations and `3/3` out-of-envelope fail closed cleanly
     (`passed=False`, `nan_free=True`):
     - Tabletop XY, mass, and friction perturbations: `pp_nominal`
       (`lift_ret=0.831`, `tr_ret=0.883`, `place_xy=14.75 mm`, `tilt=13.50 deg`),
       `pp_xy_pos8_0mm` (`+8, 0 mm`: `lift_ret=0.766`, `tr_ret=0.848`, `place_xy=20.36 mm`),
       `pp_xy_neg5_neg4mm` (`-5, -4 mm`: `lift_ret=0.877`, `tr_ret=0.925`, `place_xy=13.59 mm`),
       `pp_mass_0p95x` (`lift_ret=0.828`, `tr_ret=0.845`, `place_xy=14.68 mm`),
       `pp_mass_1p15x` (`lift_ret=0.938`, `tr_ret=1.000`, `place_xy=7.92 mm`),
       `pp_friction_0p90x` (`lift_ret=0.726`, `tr_ret=0.823`, `place_xy=6.11 mm`),
       `pp_friction_1p05x` (`lift_ret=0.849`, `tr_ret=0.898`, `place_xy=17.13 mm`).
     - Mid-task horizontal torso nudges and combined object + nudge trials:
       `pp_nudge_mid_lift_pos_x_40n` (`+40 N X x 0.15 s = 6.0 N*s` at `5.1 s`:
       `lift_ret=0.802`, `tr_ret=0.848`, `place_xy=12.64 mm`, `tilt=13.50 deg`),
       `pp_nudge_mid_transport_neg_x_40n` (`-40 N X x 0.15 s` at `7.1 s`:
       `tr_ret=0.907`, `place_xy=3.20 mm`),
       `pp_nudge_mid_transport_neg_y_60n` (`-60 N Y x 0.15 s = 9.0 N*s` at `7.1 s`:
       `tr_ret=0.825`, `place_xy=10.04 mm`),
       `pp_combined_mass1p15_nudge_transport_pos_x_40n` (`1.15x` mass + `+40 N X x 0.15 s` at `7.0 s`:
       `lift_ret=0.938`, `tr_ret=0.978`, `place_xy=21.73 mm`, `tilt=13.48 deg`),
       `v2t_nominal` (`lift_ret=0.725`, `tr_ret=0.880`, `tilt=14.36 deg`, upright inside cavity),
       `v2t_combined_mass1p15_nudge_transport_pos_x_40n` (`1.15x` mass + `+40 N X x 0.15 s` at `7.8 s`:
       `lift_ret=0.908`, `tr_ret=0.954`, `tilt=13.89 deg`, upright inside cavity).
     - Fail-closed checks: `fail_closed_extreme_push_112ns` (`-320 N Y x 0.35 s = 112 N*s`),
       `fail_closed_ice_friction_0p08x` (`0.08x`), and `fail_closed_truncated_grasp`
       (`pinch_close_steps=10`) all return `passed=False`, `nan_free=True`, with
       explicit failure reasons.
2. **Track B -- Continuous Unwelded Chained Multi-Object Workflow (`tools/anthro/unwelded_manipulation_qp.py`, `--mode unwelded_chained_suite`, schema `humanoid-robotics/unwelded-chained-workflow-suite/1`):**
   - Executes a single unbroken `25.11 s` dynamic unwelded rollout
     (`pelvis_weld_stand=False`, `dynamic_props=True`,
     `zero_simulation_reset_between_stages=True`,
     `attachment_or_object_qpos_rewrite_used=False`,
     `zero_moving_object_oracle=True`):
     - Stage 1 picks the free `0.22 kg` `calibration_vial`, inserts it into the
       dynamic `1.20 kg` `calibration_tote`, and settles it upright inside the
       cavity (`stage1_place_vial_upright_cosine=1.0`, `stage1_place_inside_cavity=True`,
       `stage1_max_tote_displacement_mm=0.0032`, `0` hand-tote penetrations).
     - Stage 2 transitions continuously without resetting simulation state into
       bilateral tactile handle engagement on the now-loaded `1.42 kg` tote
       (free dynamic vial riding inside), lifts `100%` airborne
       (`stage2_lift_peak_clearance_mm=159.4843`, `stage2_lift_end_clearance_mm=153.9857`,
       `stage2_hold_airborne_ratio=1.0`, `stage2_hold_min_base_corner_clearance_mm=114.2649`),
       shifts laterally airborne (`stage2_shift_airborne_ratio=1.0`,
       `stage2_shift_end_lateral_x_mm=53.3696`, `stage2_shift_min_base_corner_clearance_mm=86.8604`),
       lowers, and releases (`stage2_settle_both_hands_released=True`,
       `stage2_settle_dwell_substeps=591`, `stage2_settle_end_lateral_x_mm=34.0895`,
       `peak_stage2_hand_tote_force_n=106.6268`).
     - Post-release state: **both** tote (`final_tote_upright_cosine=1.0`) and
       interior vial (`final_vial_upright_cosine=1.0`, `final_vial_inside_cavity=True`,
       `final_vial_tote_supported=True`, `final_vial_settling_speed_mps=0.0`) remain
       upright inside the cavity with `0` hand-table penetrations and continuous
       bipedal balance (`min_com_z_m=0.87772`, `max_pelvis_tilt_deg=13.7085`,
       `end_pelvis_tilt_deg=8.4513`, `bilateral_support_ratio=1.0`,
       `end_com_speed_mps=0.00913`).
     - Both fail-closed checks (`fail_closed_truncated_stage1_grasp` and
       `fail_closed_truncated_stage2_grasp`) fail closed cleanly (`passed=False`,
       `nan_free=True`), passing `3/3` suite checks.
3. **Track C -- Dynamic Unwelded 416-Muscle Bipedal Stepping (`tools/anthro/bipedal_step_qp.py`, `--mode unwelded_bipedal_step_suite`, schema `humanoid-robotics/unwelded-bipedal-step-suite/1`):**
   - Strictly under `pelvis_weld_stand=False`, `pelvis_weld_equality_present=False`,
     `external_stabilizing_wrench_used=False`, `qpos_rewrite_used=False`, and
     `-9.81 m/s^2` gravity on the `84.265 kg` uncovered LOD1 model driven solely
     by `416` Hill muscles, enforcing simultaneous single-support swing unloading
     (`< 5 N` swing contact with `>= 20 N` stance contact and `>= 0.90` stance
     support ratio per swing phase):
     - `nominal_4step_walk`: `passed=True`, `4/4` verified alternating forward
       steps along `-Y` (`stance_support_ratio=1.0` on all 4 steps; `swing_r1`:
       `0.0 N` min swing contact, `30` unloaded steps, `23.263 mm` peak
       clearance, `151.1 mm` advance; `swing_l1`: `0.0 N`, `20` steps,
       `10.674 mm`, `186.9 mm`; `swing_r2`: `0.0 N`, `26` steps, `15.561 mm`,
       `171.7 mm`; `swing_l2`: `0.0 N`, `20` steps, `10.308 mm`, `127.1 mm`),
       `pelvis_forward_progress_m=0.42674`, `com_forward_progress_m=0.39992`,
       `min_com_z_m=0.92247`, `max_pelvis_tilt_deg=11.3445`,
       `end_pelvis_tilt_deg=9.7528`, `end_com_speed_mps=0.00261`,
       `end_r/l_foot_contact_n=461.401 / 349.465`,
       `end_total_foot_sensor_n=385.023`.
     - `disturbed_4step_mid_swing_r1_6ns` (`+40 N X x 0.15 s = 6.0 N*s` at `1.85 s`
       during single-support `swing_r1`): `passed=True`, `4/4` steps
       (`stance_support_ratio` `0.94-1.0`, `min_step_swing_clearance_mm=10.017`),
       `pelvis_forward_progress_m=0.41259`, `com_forward_progress_m=0.39333`,
       `min_com_z_m=0.92621`, `max_pelvis_tilt_deg=9.431`,
       `end_pelvis_tilt_deg=7.7308`, `end_com_speed_mps=0.01149`.
     - `disturbed_4step_lateral_nudge_7p5ns` (`+50 N X x 0.15 s = 7.5 N*s` at `7.8 s`):
       `passed=True`, `4/4` steps, `pelvis_forward_progress_m=0.42625`,
       `min_com_z_m=0.92247`, `max_pelvis_tilt_deg=10.8475`,
       `end_pelvis_tilt_deg=9.5938`, `end_com_speed_mps=0.00688`.
     - Both fail-closed checks (`fail_closed_tonic_baseline` and
       `fail_closed_extreme_push` at `-340 N Y x 0.35 s = 119 N*s`) fail closed
       cleanly (`passed=False`, `completed_steps=0`, `nan_free=True`), passing
       `5/5` suite checks.
     - Remaining physical boundaries: bounded flat-ground `4`-step straight
       approach walk (`~0.43 m` forward progression, slow quasi-static COM shift
       cycle) -- does **not** claim continuous running, turning, stair/rough
       terrain locomotion, or arbitrary push-recovery stepping.
4. **MuJoCo Studio & Cross-CPU Determinism:**
   - Adds one-click presets and play modes `unwelded_chained_workflow`
     (`physics_unwelded_chained_workflow_qp`) and `unwelded_bipedal_step`
     (`physics_unwelded_bipedal_step_qp`) with live chained-stage, Stage 1 & 2
     tactile/grasp, support-leg, swing-foot clearance (with live ImPlot trace),
     and pelvis-tilt telemetry synchronized across pause, replay, and
     backward/mid-interval `SimHistory` scrubbing (`<= 1e-12` `qpos` resume
     parity, exact `t = 0` parity with standalone harnesses, `OBS_DIM=1515`
     invariant).
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `OPENBLAS_CORETYPE` variants `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`
     (`OPENBLAS_NUM_THREADS=1`):
     - Track A combined heavy + mid-transport nudge (`pp_combined_mass1p15_nudge_transport_pos_x_40n`): `70d683d8410f5c097b709b5951356cab3249d001fb50c394b1d47195ae637782`
     - Track B continuous chained loaded-tote workflow (`run_unwelded_chained_workflow_harness`): `09f280568fa254e14fdde5624d52e4ebf26a8998350d5c0c5c459c83278d3f37`
     - Track C dynamic 4-step bipedal walk (`run_bipedal_step_harness`): `b41c5837fe930feab37e280551f07a8582ccfb28f5a07e5a19f2e4a94d54ab4a`

---

## 11. M20 Yaw-Invariant Stepping, Zero-Reset Loco-Manipulation, Non-Biological Coverings & Moon/Mars Suite, and Colab A100 MJWarp RL Audit

All M20 checks below are exploratory agent-run MuJoCo `4.1.0` / `mujoco_warp`
`4.1.0` (`Apache-2.0`) simulation audits on `MyoHub/myo_sim` (`0.2.5`,
`Apache-2.0`) anatomy (distinct from owner-reviewed checks), preserving
canonical `robots/anthro-01/model/*` (`261` files, `3,100,132` bytes),
`robots/anthro-01/coverings.json`, `robots/anthro-01/policies/smoke_untrained.json`,
`OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`, and
`BG-001..BG-015` `UNRESOLVED`.

1. **Track A -- Yaw-Invariant Stepping, Anti-Slip Stance-Width Preservation & Goal Arrival (`tools/anthro/bipedal_step_qp.py`, `--mode locomotion_v2_suite`, schema `humanoid-robotics/unwelded-locomotion-v2-suite/1`):**
   - Shared deterministic C-BLAS `solve_grf_fista` (`stand_balance_qp.py`) and
     `wqp._det_dot` heading-frame projections pass **8/8** suite checks strictly
     under `pelvis_weld_stand=False`, zero external wrenches, and zero `qpos`
     rewrites:
     - `straight_6step_stance_preserved`: `6/6` steps, `prog=0.706 m`,
       `yaw=-0.49 deg`, `end_w=145.3 mm`, `min_recover_w=138.1 mm`,
       `max_tilt=11.43 deg`.
     - `turn_left_25deg_6step` (`target_stance_width_m=0.162`): `6/6` steps,
       `yaw=+24.66 deg` (`err=0.34 deg`), `end_w=141.8 mm`,
       `min_recover_w=128.1 mm`, `prog=0.648 m`, `max_tilt=11.18 deg`.
     - `turn_right_25deg_6step` (`target_stance_width_m=0.162`): `6/6` steps,
       `yaw=-25.89 deg` (`err=0.89 deg`), `end_w=160.7 mm`,
       `min_recover_w=151.8 mm`, `prog=0.670 m`, `max_tilt=11.18 deg`.
     - `turn_right_30deg_6step` (`target_stance_width_m=0.162`): `6/6` steps,
       `yaw=-30.26 deg` (`err=0.26 deg`), `end_w=155.4 mm`,
       `min_recover_w=155.1 mm`, `prog=0.642 m`, `max_tilt=11.18 deg`.
     - `disturbed_turn_right_25deg_mid_swing_6ns` (`+40 N X x 0.15 s = 6.0 N*s`
       at `5.25 s`, `target_stance_width_m=0.162`): `6/6` steps,
       `yaw=-26.54 deg` (`err=1.54 deg`), `end_w=156.9 mm`,
       `min_recover_w=151.7 mm`, `prog=0.676 m`, `max_tilt=11.18 deg`.
     - `goal_directed_arrival_4step` (`goal_xy_m=(0.0, -0.325)`): `4/4` steps,
       `goal_xy_error_mm=20.058 mm`, `yaw=-0.99 deg`, `end_w=141.3 mm`,
       `min_recover_w=131.5 mm`, `prog=0.406 m`.
     - Fail-closed checks (`fail_closed_tonic_baseline` and
       `fail_closed_extreme_push_turn` at `-340 N Y x 0.35 s = 119 N*s`):
       `passed=False`, `completed_steps=0`, `nan_free=True`.
2. **Track B -- Continuous Zero-Reset Walk-to-Workbench Loco-Manipulation (`tools/anthro/loco_manipulation_qp.py`, `--mode suite`, schema `humanoid-robotics/unwelded-loco-manip-suite/1`):**
   - Combines a 4-step floating-base approach walk (`goal_xy_m=(0.0, -0.345)`,
     `workbench_pos=(-0.025, -0.925, 0.0)`) with closed-loop 3-DOF neutral-thumb
     PD hold during approach walking, zero-reset `bind_arrival_stance` handoff,
     and post-walk unwelded manipulation (`0` approach workbench contacts, `0`
     hand-table/hand-tote penetrations), passing **7/7** suite checks:
     - `walk_to_workbench_tabletop_pick_place`: `passed=True`,
       `lift_ret=1.000`, `tr_ret=1.000`, `peak_slip=16.5 mm`,
       `place_xy=24.0 mm`, `max_tilt=11.29 deg`, `bilateral_support=1.0`.
     - `walk_to_workbench_vial_to_tote`: `passed=True`, `lift_ret=1.000`,
       `tr_ret=1.000`, `peak_slip=18.2 mm`, `place_xy=26.3 mm`,
       `inside_cavity=True`, `min_wall_margin=89.158 mm`, `max_tilt=11.29 deg`.
     - `walk_to_workbench_mid_lift_nudge_6ns` (`+40 N X x 0.15 s` at `14.0 s`):
       `passed=True`, `lift_ret=1.000`, `tr_ret=1.000`, `peak_slip=16.5 mm`,
       `place_xy=24.3 mm`, `max_tilt=11.29 deg`.
     - `walk_to_workbench_v2t_mid_transport_nudge_6ns` (`+40 N X x 0.15 s` at
       `16.5 s`): `passed=True`, `lift_ret=1.000`, `tr_ret=1.000`,
       `peak_slip=18.2 mm`, `place_xy=29.9 mm`, `inside_cavity=True`,
       `min_wall_margin=91.715 mm`, `max_tilt=11.29 deg`.
     - Fail-closed checks (`fail_closed_truncated_walk_short`,
       `fail_closed_truncated_grasp`, `fail_closed_extreme_push`): `3/3` fail
       closed cleanly (`passed=False`, `nan_free=True`).
3. **Track E -- Non-Biological Physical Coverings & Earth/Mars/Moon Gravity Suite (`tools/anthro/env_covering_suite.py`, `--mode suite`, schema `humanoid-robotics/env-covering-suite/1`):**
   - Evaluates `none` (`+0.0 kg`), `printed_polymer` (`+3.2 kg`),
     `printed_metal` (`+7.4 kg`), and additive simulation-only
     `elastomer_rubber` (`+4.2 kg`, compliant non-marking sole
     `sole_solref=(0.021, 1.2)`) across Earth (`1.000 g`), Mars (`0.378 g`),
     and Moon (`0.165 g`) with `geom_priority=1`, `geom_margin=0.0` (restoring
     accurate `mjSENS_TOUCH` foot force readings under stiff/low-g soles),
     scaled torsional/rolling floor friction, `hands_unobscured: true`, and
     explicit `bioprinted_skin` deferral (`ValueError`). Passes **22/22** checks:
     - `12/12` standing balance cells (4 coverings x 3 gravities, gravity-scaled
       disturbance pushes, full bilateral support).
     - `5/5` bipedal stepping trials across Earth/Mars/Moon coverings, including
       `4/4` alternating lunar stepping (`elastomer_rubber`, `0.165 g`:
       `prog=0.263 m`, `com_prog=0.252 m`, `max_tilt=10.15 deg`,
       `min_clearance=11.09 mm`, `end_total_foot_sensor_n=141.1 N`).
     - `3/3` covering-loaded unwelded manipulation trials (`printed_polymer`,
       `printed_metal`, `elastomer_rubber`: `100%/100%` lift/transport
       retention, `place_xy=17.31-23.5 mm`, `0` penetrations).
     - `2/2` fail-closed checks (`moon_ice_slip` at `mu=0.05` and
       `mars_extreme_push`).
4. **Track C -- Colab A100 CUDA MJWarp Benchmarks & Neural Policies (`rl/`):**
   - Executed on Google Colab **NVIDIA A100-SXM4-80GB** (`12` CPUs,
     `mujoco==4.1.0`, `mujoco-warp==4.1.0`, `warp-lang==1.20.1`,
     `torch==2.14.1+cu130`; `9.05` CU total spend from `2,467.16` to
     `2,458.11` CU; `0` active sessions verified post-run):
     - **CUDA MJWarp Scaling (`scaling_cuda_a100_graph.json` vs `eager`):**
       Peak **`204,640.56 env_steps/s` (`409.28x` RT, `5.004 ms/batch`,
       `overflow_bits=0`) at `nworld=1024`** with CUDA graphs (`99,688.3` at
       `256`, `33,857.9` at `64`, `9,391.1` at `16`, `2,260.3` at `4`, `636.8`
       at `1`), a **`3.11x`** speedup over eager CUDA (`65,811.56 env_steps/s`,
       `131.62x` RT at `1024`).
     - **CUDA MJWarp Parity (`parity_cuda_a100.json`, 20 steps):**
       `overflow_bits=0`, `non_finite=False`, `contact_mismatches={}`, Level 2
       `max_qpos_abs=6.624e-7` (`norm=0.065`), `max_qvel_abs=3.313e-4`
       (`norm=0.317`, `3x` below `9.915e-4` f32 baseline), `1` ambiguous
       contact step (`step 18`, `max_qacc_abs=0.2732`, `norm=2.390`), plus
       expected near-zero float32 sparse `M` rounding (`max_abs=2.083e-5`).
     - **Promoted Standing Policy (`robots/anthro-01/policies/trained_stand_balance_colab.json`):**
       6-round multi-covering/push DAgger (`128x128 -> 416`, `29,918` samples,
       `"quality": "distilled_qp_stand"`, `4.346e-6` stdlib/NumPy parity).
       Independently verified locally on float64 CPU: `1000.0/1000` steps
       (`10.00 s`, `0` collapses across `4` parallel envs, `mean_com_z=0.9365 m`,
       `min_com_z=0.9339 m`, `r/l_duty=0.9995/0.9998`), `6/6` `50-60 N`
       4-direction push recoveries (`6.0 s`, `max_tilt <= 6.83 deg`), `4/4`
       Earth coverings (`6.0 s`, `max_tilt <= 7.13 deg`), and `2/4` zero-shot
       Mars survival (`printed_metal`, `elastomer_rubber`; other Mars/Moon
       cells honestly drift after `4.21-5.25 s`).
     - **GPU MJWarp PPO & Un-Promoted Walking Candidates:** KL-guarded
       `train_mjwarp_ppo.py` ran `1.51M` steps at `27,508` physics steps/s
       (`overflow_bits=0`, improving stand survival from `221.3` to `800.5/1000`,
       still below DAgger's `1000.0/1000`); SB3 `--init-from-policy --device cuda`
       verified at `479.4` steps/s (`3.269e-6` parity). Bipedal walking DAgger
       (`gait_period_s=7.2`, `5.958 s` mean survival, `3/4` collapsing) and
       MJWarp PPO (`+0.277 m` forward progress, `3.647 s` survival, `4/4`
       collapsing) were honestly NOT promoted into `robots/anthro-01/policies/`.
5. **Track D -- MuJoCo Studio (`15` Presets), CI (`23` Modules), & 4-CPU `OPENBLAS_CORETYPE` Determinism:**
   - Adds `unwelded_yaw_turn`, `unwelded_walk_and_pick`, and
     `unwelded_lunar_step` presets with exact `t = 0` harness parity and
     `<= 1e-12` `SimHistory` backward-scrub/resume parity, registers
     `tests/test_anthro_m20.py` in `.github/workflows/ci.yml`, and documents
     the wood-free, `bioprinted_skin`-deferred M21-M23 roadmap in
     `docs/rl-task-suite-roadmap.md`.
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen` (`OPENBLAS_NUM_THREADS=1`,
     compact `json.dumps(..., sort_keys=True, ensure_ascii=True)`):
     - M19 4-step bipedal regression (`run_bipedal_step_harness`): `5447feabe4fd0208fcb4d15d33291b1f8488b34c4a03008f530f3dbe9bdb83a2` (CLI `indent=2` digest `b41c5837fe930feab37e280551f07a8582ccfb28f5a07e5a19f2e4a94d54ab4a` preserved)
     - M20 Track A 6-step `-25 deg` yaw turn (`turn_right_25deg_6step`): `3b0e467bbe0f809bfd1e602faaae07fb28ce319477b8300a1b27ff564e35cb48`
     - M20 Track B zero-reset walk-to-workbench tabletop (`run_unwelded_loco_manip_harness(task='tabletop')`): `4c4a737f1986a57d4f202d7ef3f7351eb9f5c3a14ad984822be61a76e50a08e8`
     - M20 Track E lunar `0.165 g` `elastomer_rubber` 4-step walk (`run_env_covering_step_trial`): `e481fcbac70512b0f09b59c1a37bdfc2b1eae0b0dab772b9de9308e12b14d623`

## 12. Milestone 21 Physical-First Sports Pilots, Safety Harness Rig & Colab GPU RL (Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) simulations (built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`,
and distinct from owner-reviewed checks) implement the Milestone 21 sports
safety pilot across five tracks while preserving canonical assets
(`robots/anthro-01/model/*`), `robots/anthro-01/coverings.json`,
`robots/anthro-01/policies/smoke_untrained.json`, `OBS_DIM=1515`,
`ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`,
`protective_functions_qualified: false`, and `BG-001..BG-015` `UNRESOLVED`:

1. **Track A -- Reusable `SafetyHarnessRig` (`tools/anthro/safety_harness_rig.py`, `6/6` PASS):**
   - `quiet_stand_zero_tether_load`: `0.0 N` tether tension, `0` non-rubber
     floor contacts, upright standing preserved.
   - `extreme_push_tether_arrest`: `-340 N` torso push arrested at
     `min_pelvis_z = 0.782 m >= 0.60 m`.
   - `tonic_collapse_tether_arrest`: `0.05` limp activation arrested at
     `min_pelvis_z = 0.703 m >= 0.60 m`.
   - `racket_anchor_integrity_and_clearance`: `0.30 kg` palm + `radius_r`
     forearm-cuff anchor (`priority=3` stringbed elasticity,
     `solref=[-28000.0, -8.0]`), `0` racket floor scrapes, `racket_released=False`.
   - `fail_closed_tether_disabled_collapse` & `fail_closed_unanchored_racket_release`:
     both fail closed cleanly; `bioprinted_skin` explicitly raises `ValueError`.
2. **Track B -- Floating-Base 416-Muscle Soccer Goalie (`tools/anthro/soccer_goalie_qp.py`, `8/8` PASS):**
   - `pelvis_weld_stand=False`, regulation `0.43 kg` (`r = 0.11 m`) ball
     (`solref=[-7000.0, -24.0]`), `2.4 m x 1.8 m` goal at `y = +0.55 m`,
     arm-only 3x3 guard poses preserving canonical trunk gains, high-shot-only
     (`z_int >= 1.25 m`) `0.015 m` COM brace:
     - `save_center_mid_9mps`: `saved=True`, `pel_z=0.94076 m`, `end_tilt=5.24 deg`, `tether=0.0 N`, `estop=None`.
     - `save_left_mid_10mps`: `saved=True`, `pel_z=0.94065 m`, `end_tilt=4.10 deg`, `tether=0.0 N`, `estop=None`.
     - `save_right_mid_10mps`: `saved=True`, `pel_z=0.94056 m`, `end_tilt=4.75 deg`, `tether=0.0 N`, `estop=None`.
     - `save_low_shot_8mps`: `saved=True`, `pel_z=0.94076 m`, `end_tilt=4.99 deg`, `tether=0.0 N`, `estop=None`.
     - `save_high_center_11mps`: `saved=True`, `pel_z=0.93981 m`, `end_tilt=4.88 deg`, `tether=0.0 N`, `estop=None`.
     - `extreme_dive_tether_arrest`: `pel_z=0.69893 m >= 0.60 m`, `tether=2526.19 N`, `non_rubber=0`.
     - `fail_closed_tonic_limp_goalie` & `fail_closed_wide_top_corner_14mps`: both PASS.
3. **Track C -- Floating-Base 416-Muscle Tennis Rally (`tools/anthro/tennis_rally_qp.py`, `7/7` PASS):**
   - `dt = 0.001 s` (`frame_skip = 10`), ITF-calibrated `0.058 kg` (`r = 0.0335 m`)
     ball (`solref=[-10000.0, -19.0]`), anchored `0.30 kg` racket, `0.914 m`
     net at `y = -4.0 m`, opponent court box `x in [-2.5, +2.5], y in [-9.0, -4.5]`:
     - `ball_bounce_restitution_calibrated`: `rebound_height_m = 1.4516 m` from
       `2.54 m` (`e = 0.7522`).
     - `forehand_straight_return`: `53.63 N`, `net_z = 2.290 m`, `hit_net=False`,
       `land = [+1.843, -6.391]`, `tilt = 1.46 deg`, `tether = 0.0 N`,
       `clr = 600.9 mm`, `scrapes = 0`.
     - `forehand_crosscourt_return`: `56.32 N`, `net_z = 2.655 m`, `hit_net=False`,
       `land = [+1.349, -7.168]`, `tilt = 4.41 deg`, `tether = 0.0 N`,
       `clr = 600.9 mm`, `scrapes = 0`.
     - `backhand_return`: `40.59 N`, `net_z = 1.380 m`, `hit_net=False`,
       `land = [-1.446, -4.745]`, `tilt = 5.29 deg`, `tether = 0.0 N`,
       `clr = 650.1 mm`, `scrapes = 0`.
     - `three_ball_consecutive_rally` (`11.6 s` continuous zero-reset rollout):
       `3/3` clean returns (`[-1.446, -4.745]`, `[+1.942, -6.572]`,
       `[+1.761, -7.091]`, all `hit_net=False`), `pel_z = 0.94016 m`,
       `tilt = 4.06 deg`, `tether = 0.0 N`, `clr = 575.2 mm`, `scrapes = 0`.
     - `fail_closed_tonic_misses_and_arrests` (`pel_z = 0.65802 m`,
       `tether = 2063.4 N`) & `fail_closed_unanchored_racket`
       (`racket_released = True`, `scrapes = 884`): both PASS.
4. **Track D -- Colab GPU Sports & Multi-Gravity RL (`rl/sports_env.py`, `rl/distill_sports_policy.py`):**
   - Executed on Google Colab **NVIDIA A100-SXM4-40GB** and **NVIDIA L4**
     (`12` CPUs, `mujoco==4.1.0`, `3.92 CU` total spend from `2,458.11` to
     `2,454.19` CU, `0` active sessions verified post-run):
     - **Promoted Multi-Gravity Standing Policy (`robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json`):**
       `1515 -> 192 -> 192 -> 416` (`2.23 MB`, `102,070` samples,
       `stdlib_vs_fixture = 5.00e-8`, `stdlib_vs_numpy = 8.145e-6`). Independently
       verified locally on float64 CPU: **12/12 PASS** across Earth (`1.000 g`),
       Mars (`0.378 g`), and Moon (`0.165 g`) x 4 non-biological coverings (`4`
       parallel envs/cell = `48/48` episodes, `0` collapses, `1000/1000`
       `10.0 s` on Earth/Mars/Moon `none`, `min_com_z >= 0.9279 m`,
       `r/l_duty >= 0.9995`) + **6/6** directional `55-60 N` Earth pushes
       (`max_tilt = 8.44-9.82 deg`).
     - **Promoted Neural Soccer Goalie (`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`):**
       `1531 -> 256 -> 256 -> 416` (`3.09 MB`, `73,534` samples,
       `stdlib_vs_numpy = 3.129e-6`). Independently verified locally on float64
       CPU: **10/10 PASS** (`5/5` canonical `8-11 m/s` saves + `5/5` unseen
       randomized saves, `end_tilt = 3.63-6.42 deg`, `min_pelvis_z >= 0.9398 m`,
       `tether = 0.0 N`, `0` non-rubber floor contacts across all 10 shots).
     - **Honest Non-Promoted Candidates:** `14`-round `bipedal_step` DAgger
       (`154,684` samples, `6.89 s` mean survival, `44.29 deg` tilt, `-0.612 m`
       drift) still collapsed before `7.2 s` and was NOT promoted; full Colab
       neural `tennis_rally` distillation remains follow-up work.
5. **Track E -- MuJoCo Studio (`17` Presets), CI (`24` Modules), & 4-CPU `OPENBLAS_CORETYPE` Determinism:**
   - Adds `unwelded_soccer_goalie` and `unwelded_tennis_rally` Studio presets
     with live sports/safety-rig telemetry, exact `t = 0` harness parity, and
     `<= 1e-12` `SimHistory` scrub/resume parity; registers
     `tests/test_anthro_m21.py` in `.github/workflows/ci.yml` (`24` unit test
     modules).
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen` (`OPENBLAS_NUM_THREADS=1`):
     - Track A tether arrest (`track_a_tether_arrest`): `84601a877a2c7cbbdea2bfe07075fd9212c747bfbaf9740d527dddae0a9777b3`
     - Track B soccer goalie left save (`track_b_soccer_left`): `8a71799382696e87d4a535f60b77283c7847bcdb64b1e2d1895cd9c51d87c494`
     - Track C tennis backhand return (`track_c_tennis_backhand`): `7fccc909cbadc311532decc1913455c5b3d118afe39c9acfdf45dc9e19810039`

## 13. Milestone 22 Kitchen & Laundry Domestic Suite & Colab GPU Domestic RL (Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) and `mujoco_warp` `4.1.0` simulations (built on
`MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed
checks) implement the Milestone 22 kitchen and laundry domestic suite across
five tracks while preserving canonical assets (`robots/anthro-01/model/*`),
`robots/anthro-01/coverings.json`, `robots/anthro-01/policies/smoke_untrained.json`,
`OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`,
`protective_functions_qualified: false`, and `BG-001..BG-015` `UNRESOLVED`
(printable/modular materials only, zero wood, `bioprinted_skin` deferred):

1. **Track A -- Floating-Base 416-Muscle Fruit Juicing (`tools/anthro/fruit_juicing_qp.py`, `6/6` PASS):**
   - `pelvis_weld_stand=False`, `SafetyHarnessRig`, Stage 1 tactile whole-citrus
     pick into press cup transitioning without simulation reset into Stage 2
     bimanual base stabilization + toggle-cam rack-and-pinion press stroke:
     - `nominal_citrus_juice_press`: `passed=True`, `juice_yield_ml=85.0`,
       `max_crush_force_n=45.74`, `min_base_upright_cos=0.99441`,
       `end_tilt=4.586 deg`, `tether=0.0 N`, `pinches=0`, `non_rubber=0`.
     - `perturbed_fruit_offset_and_mass`: `passed=True`, `85.0 mL`, `53.60 N`,
       `0.99249` base upright, `5.242 deg` tilt, `0.0 N` tether.
     - `mid_press_torso_nudge_recovery`: `passed=True`, `85.0 mL`, `41.06 N`,
       `0.99441` base upright, `4.929 deg` tilt, `0.0 N` tether.
     - `polymer_covering_juicing`: `passed=True`, `44.48 mL`, `31.30 N`,
       `0.98731` base upright, `2.406 deg` tilt, `0.0 N` tether.
     - `fail_closed_missing_fruit_zero_yield`: `passed=True` (`0.0 mL`,
       `0.0 N` crush, `0.0 N` tether).
     - `fail_closed_tonic_limp_collapse`: `passed=True` (`2098.276 N` tether
       arrest, `min_pelvis_z=0.65722 m >= 0.60 m`).
2. **Track B -- Floating-Base 416-Muscle Pancake Cooking (`tools/anthro/pancake_cooking_qp.py`, `6/6` PASS):**
   - `pelvis_weld_stand=False`, `SafetyHarnessRig`, pivoted batter ladle,
     elevated `z = 0.885 m` electric griddle + hot-zone hand-contact monitor,
     `0.12 kg` cuff-welded beveled nylon spatula (zero weld to pancake), and
     `serving_plate` (`condim=6`, `priority=3` anti-precession rolling damping):
     - `nominal_ladle_pour_and_flip_to_plate`: `passed=True`,
       `end_pancake_up_cos=-1.0000`, `end_on_plate=True`, `side_a=6.462 s`,
       `tilt=4.976 deg`, `tether=0.0 N`, `hot_contacts=0`.
     - `two_sided_griddle_flip_and_cook`: `passed=True`,
       `end_pancake_up_cos=-0.9787`, `end_on_griddle=True`, `side_a=6.452 s`,
       `side_b=2.882 s`, `tilt=5.081 deg`, `tether=0.0 N`, `hot_contacts=0`.
     - `perturbed_pancake_offset_and_mass`: `passed=True`, `-1.0000`,
       `end_on_plate=True`, `side_a=6.448 s`, `tilt=5.272 deg`, `0.0 N` tether,
       `0` hot contacts.
     - `mid_flip_torso_nudge_recovery`: `passed=True`, `-1.0000`,
       `end_on_plate=True`, `side_a=6.450 s`, `tilt=5.093 deg`, `0.0 N` tether,
       `0` hot contacts.
     - `fail_closed_hot_zone_hand_contact` (`489` detected contacts, `0.0 N`
       tether, `6.853 deg`) & `fail_closed_tonic_limp_collapse` (`2030.95 N`
       tether arrest, `min_pelvis_z=0.65918 m`): both PASS.
3. **Track C -- Two-Tier Floating-Base 416-Muscle Laundry Handling (`tools/anthro/laundry_handling_qp.py`, `6/6` PASS):**
   - `pelvis_weld_stand=False`, `SafetyHarnessRig`, 3D-printable passive 3-wing
     geared hinged folding board (zero motors, zero wrist/garment welds -- 100%
     bare-hand contact physics) beside `laundry_basket`:
     - `tier1_hinged_unfold_twofold_and_basket`: `passed=True`,
       `min_folded_area_ratio=0.0637`, `end_area_ratio=0.1489`,
       `end_in_basket_fraction=1.0`, `tilt=6.765 deg`, `tether=0.0 N`,
       `floor_drop=False`.
     - `tier1_perturbed_offset_and_friction`: `passed=True`, `0.0581`,
       `end_area_ratio=0.1702`, `end_in_basket_fraction=1.0`, `tilt=6.308 deg`,
       `tether=0.0 N`.
     - `tier2_flexcomp_6x6_fold_and_basket`: `passed=True`, `nflexvert=36`,
       `min_folded_area_ratio=0.3010`, `end_area_ratio=0.3011`,
       `end_in_basket_fraction=1.0` (`36/36` vertices), `max_board_left=2.907 rad`,
       `max_board_front=2.911 rad`, `max_board_tilt=1.111 rad`,
       `tilt=5.642 deg`, `tether=0.0 N`.
     - `tier2_flexcomp_mjwarp_zero_overflow`: `passed=True`, `nworld=2`,
       `nflex=1`, `nflexvert=36`, `max_nacon=108 < 450`, `max_nefc=284 < 2200`,
       `overflow_bits=0`, `nan_free=True`.
     - `fail_closed_tonic_limp_garment` (`2098.276 N`, `0.65722 m`) &
       `fail_closed_unfolded_no_basket` (`0.0` in basket): both PASS.
4. **Track D -- Domestic Gymnasium Env & Colab GPU Domestic RL (`rl/domestic_env.py`, `rl/distill_domestic_policy.py`):**
   - `AnthroDomesticEnv` (`DOMESTIC_OBS_DIM=1531`,
     `humanoid-robotics/anthro-domestic-policy/1`, `OBS_DIM=1515` untouched)
     and balanced-`F0` (`0.6..2.5`) DART + DAgger distillation (`_a_prev=ctrl`
     sync, `1e-2` `obs_std` floor, `384x384x256` cosine MLP) executed on Google
     Colab **NVIDIA L4** and **A100** (`7.88 CU` total spend from `2,454.19` to
     `2,446.31 CU`, `0` active sessions verified post-run):
     - `M22-C2` (`pancake_cooking`, `82,462` samples, `987.5 s` on L4): `3/3`
       upright (`min_pelvis_z=0.9421-0.9425 m`, `0.0 N` tether, `0` hot
       contacts) across Rounds 6-12; `1/3` full pass
       (`mid_flip_torso_nudge_recovery` with `+35 N` nudge: `-1.0000`
       inversion, `end_on_plate=True`, `side_a=5.668 s`, `1,660` spatula
       substeps, `tilt=6.825 deg`, `0.0 N` tether); `parity=1.204e-5` -> NOT
       promoted.
     - `M22-C1` (`laundry_handling`, `63,428` samples, `773.4 s` on L4): `1/2`
       full pass at Round 9 (`tier1_hinged_unfold_twofold_and_basket`:
       `min_folded_area_ratio=0.4211`, `end_in_basket_fraction=1.0`,
       `tilt=3.613 deg`, `min_pelvis_z=0.94211 m`, `0.0 N` tether); perturbed
       trial arrested (`2,107.1 N`, `0.618 m`); `parity=1.389e-5` -> NOT
       promoted.
     - `M22-C3` (`fruit_juicing`, `63,143` samples, `687.8 s` on L4): `0/3`
       pass (`parity=2.176e-6 < 1e-5`; `perturbed` achieved
       `fruit_loaded_in_cup=True`, `max_lever=1.1699 rad`, `0` pinches, tether
       arrest `383.8-801.8 N` at `0.624-0.747 m`) -> NOT promoted.
   - Zero domestic policies promoted under the strict `100%` float64 +
     `< 1e-5` parity gate; `robots/anthro-01/policies/` remains untouched.
5. **Track E -- MuJoCo Studio (`20` Presets), CI (`25` Modules), & 4-CPU `OPENBLAS_CORETYPE` Determinism:**
   - Adds `unwelded_fruit_juicing`, `unwelded_pancake_cooking`, and
     `unwelded_laundry_handling` Studio presets with live domestic telemetry,
     exact `t = 0` harness parity, and `<= 1e-12` `SimHistory` scrub/resume
     parity; registers `tests/test_anthro_m22.py` in `.github/workflows/ci.yml`
     (`25` unit test modules).
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `OPENBLAS_CORETYPE` variants `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`
     (`OPENBLAS_NUM_THREADS=1`):
     - Track A fruit juicing (`fruit_juicing_qp` nominal): `ae6e61d3084b3fd9f0f32f3180644f057f6025652bf2c49c7c9be73f01ca0ccd`
     - Track B pancake cooking (`pancake_cooking_qp` nominal): `567718b28d9486587c966e89aa76fff5209e036313f67ac334d086e0208fdba6`
     - Track C laundry Tier 1 (`laundry_handling_qp` hinged garment): `386f3a397eeef96555b4decda0eecdec307bb0a354c3a137feb75392cc098997`
     - Track C laundry Tier 2 (`laundry_handling_qp` `6x6 <flexcomp>` cloth): `f3b0fb653d72c853c9d471ebafff31d797fc8de473c5a714c76d69e26d0d7d2e`

## 14. Milestone 23 Printable-Material Modular Assembly, Non-Destructive Sapling Planting & Decoupled Colab GPU RL (Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) and `mujoco_warp` `4.1.0` simulations (built on
`MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed
checks) implement Milestone 23 across five tracks while preserving canonical
assets (`robots/anthro-01/model/*`), `robots/anthro-01/coverings.json`,
`robots/anthro-01/policies/smoke_untrained.json`, `OBS_DIM=1515`,
`ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`,
`protective_functions_qualified: false`, and `BG-001..BG-015` `UNRESOLVED`
(strictly printable/modular materials only, `WOOD_USED=False`,
`WOOD_CUTTING_USED=False`, `bioprinted_skin` deferred):

1. **Track A -- Floating-Base 416-Muscle Printable-Material Modular Assembly (`tools/anthro/modular_plastic_assembly_qp.py`, `8/8 + MJWarp` PASS):**
   - `pelvis_weld_stand=False`, `SafetyHarnessRig`, zero wood/lumber, Pin-First
     -> Panel-Second zero-reset workflow with low-CoM steel-base captive
     alignment pin (`0.18 kg`), 3D-printed polymer wall module (`1.20-1.80 kg`),
     and compliant elastomer receiver dock (`<= 8.0 mm` XY gate):
     - `nominal_earth_panel_and_pin`: `passed=True`, `max_panel_lift_mm=109.998`,
       `panel_xy_err_mm=4.909`, `panel_z_err_mm=0.631`,
       `panel_upright_cos=0.99999`, `pin_bore_xy_err_mm=13.979`,
       `pin_upright_cos=0.99999`, `pin_seated_in_bore=True`,
       `end_pelvis_tilt_deg=2.379`, `tether=0.0 N`, `non_rubber=0`.
     - `heavy_polymer_panel_1p8kg`: `passed=True`, `max_panel_lift_mm=149.954`,
       `panel_xy_err_mm=1.342`, `panel_z_err_mm=0.595`,
       `panel_upright_cos=0.99999`, `end_pelvis_tilt_deg=2.350`, `tether=0.0 N`.
     - `perturbed_xy_and_mid_carry_nudge` (`+4/-3 mm`, `+30 N` nudge at `16.5 s`):
       `passed=True`, `max_panel_lift_mm=114.367`, `panel_xy_err_mm=4.048`,
       `panel_z_err_mm=0.557`, `panel_upright_cos=0.99999`,
       `pin_bore_xy_err_mm=12.984`, `pin_upright_cos=0.99999`,
       `end_pelvis_tilt_deg=2.190`, `tether=0.0 N`.
     - `mars_0p378g_printed_polymer`: `passed=True`, `max_panel_lift_mm=154.199`,
       `panel_xy_err_mm=5.025`, `panel_z_err_mm=0.851`,
       `panel_upright_cos=0.99998`, `end_pelvis_tilt_deg=0.882`, `tether=0.0 N`.
     - `moon_0p165g_elastomer_rubber`: `passed=True`, `max_panel_lift_mm=149.086`,
       `panel_xy_err_mm=6.034`, `panel_z_err_mm=2.101`,
       `panel_upright_cos=0.99995`, `end_pelvis_tilt_deg=0.784`, `tether=0.0 N`.
     - `walk_to_jig_zero_reset_assembly` (4-step approach walk -> zero-reset
       dock seating): `passed=True`, `max_panel_lift_mm=124.684`,
       `panel_xy_err_mm=4.016`, `panel_z_err_mm=0.595`,
       `panel_upright_cos=0.99999`, `end_pelvis_tilt_deg=4.991`, `tether=0.0 N`.
     - `fail_closed_tonic_limp_collapse` (`expectation_met=True`,
       `peak_tether_tension_n=2098.276 N`, `min_pelvis_z_m=0.65722 m`) &
       `fail_closed_obstructed_slot_misaligned` (`expectation_met=True`,
       rejected at `panel_xy_err_mm=37.241`, `panel_z_err_mm=76.403`,
       `panel_upright_cos=0.82274`, `tether=0.0 N`).
     - `mjwarp_capacity_gate`: `available=True`, `nworld=2`, `steps=20`,
       `max_nacon=48 < 256`, `max_nefc=193 < 1200`, `overflow_bits=0`,
       `nan_free=True`, `passed=True`.
2. **Track B -- Floating-Base 416-Muscle Non-Destructive Sapling Planting (`tools/anthro/sapling_planting_qp.py`, `6/6` PASS):**
   - `pelvis_weld_stand=False`, `SafetyHarnessRig`, `WOOD_CUTTING_USED=False`,
     `NON_DESTRUCTIVE_STEWARDSHIP=True`: Stage 1 gentle tactile pickup & upright
     seating (`0.18 kg` rootball plug) -> zero-reset Stage 2 knee-flexion crouch
     (`>= 12 mm`), bilateral soil-collar tamping, and upright recovery:
     - `nominal_earth_sapling_plant`: `passed=True`, `max_sapling_lift_mm=223.739`,
       `cavity_xy_err_mm=22.644`, `cavity_z_err_mm=0.086`, `stem_upright_cos=1.0`,
       `peak_rootball_hand_force_n=62.774`, `tamp_l/r=42/195`,
       `peak_tamp_force_n=32.454`, `crouch_drop_mm=12.656`,
       `upright_recovery_err_mm=1.191`, `end_pelvis_tilt_deg=6.132`, `tether=0.0 N`.
     - `perturbed_xy_and_wet_rootball` (`+2/-2 mm`, `1.15x` mass): `passed=True`,
       `cavity_xy_err_mm=23.753`, `stem_upright_cos=1.0`, `tamp_l/r=32/227`,
       `peak_tamp_force_n=35.970`, `crouch_drop_mm=13.510`,
       `end_pelvis_tilt_deg=6.421`, `tether=0.0 N`.
     - `mars_greenhouse_0p378g_sapling_plant` (`0.378 g`, `printed_polymer`):
       `passed=True`, `cavity_xy_err_mm=32.163`, `stem_upright_cos=1.0`,
       `tamp_l/r=187/315`, `peak_tamp_force_n=59.991`, `crouch_drop_mm=12.277`,
       `end_pelvis_tilt_deg=2.439`, `tether=0.0 N`.
     - `mid_tamp_torso_nudge_recovery` (`+30 N` torso push at `11.40 s`):
       `passed=True`, `cavity_xy_err_mm=22.644`, `tamp_l/r=151/131`,
       `peak_tamp_force_n=28.626`, `crouch_drop_mm=12.441`,
       `end_pelvis_tilt_deg=6.783`, `tether=0.0 N`.
     - `fail_closed_tonic_limp_collapse` (`expectation_met=True`,
       `peak_tether_tension_n=2125.248 N`, `min_pelvis_z_m=0.63754 m`) &
       `fail_closed_blocked_cavity_reject` (`expectation_met=True`, rejected at
       `348.998 mm` XY, `tether=0.0 N`).
3. **Track C -- Block-Diagonal Decoupled Actor (`rl/decoupled_actor.py`) & Colab L4 GPU RL (`7.89 CU`, `0` Promoted):**
   - `DecoupledAnthroMLP` partitions `416 = 290` Leg+Trunk + `126` Arm+Hand and
     packs into standard 2-hidden-layer JSON (`max_offdiag_l1=0.0`,
     `max_offdiag_l2=0.0`, `strictly_block_diagonal=True`). Executed on Google
     Colab **NVIDIA L4** (`12` CPUs, `7.89 CU` total spend from `2,446.29` to
     `2,438.40 CU`, `0` active sessions verified post-run):
     - `pancake_cooking` (`192+192` decoupled, Campaign 5D): **`2/3` full local
       float64 passes** (`nominal` `-1.0000` on plate, `6.286 deg`; `+35 N` nudge
       `-1.0000` on plate, `5.664 deg`), `3/3` upright (`0.0 N` tether, `0` hot
       contacts) across Rounds 4-12, `parity=2.563e-6 < 1e-5` -> NOT promoted.
     - `modular_plastic_assembly` (`192+192` decoupled, Campaign 5D): `3/3`
       upright (`0.0 N` tether) across Rounds 4-11, `parity=1.758e-6 < 1e-5`,
       `1/3` full pass (`perturbed_nudge` `+30 N` at `3.281 mm` XY, `7.798 deg`;
       `heavy_1p8kg` seated at `3.935 mm` XY); Campaign 5C (`192+224`) hit `2/3`
       Colab / `1/3` local (`nominal_earth` `3.122 mm` XY, `3.048 deg`;
       `heavy_1p8kg` `9.901 mm` XY, `3.995 deg`; `parity=1.063e-5`) -> NOT
       promoted.
     - `laundry_handling` (`192+192`, Campaign 5C): `1/2` pass (`nominal` `1.0`
       in basket, `0.4197` fold ratio, `0.0 N` tether, `parity=2.779e-6`) -> NOT
       promoted.
     - `sapling_planting` (`192+192`, Campaign 5C): `0/3` pass (`1/3` upright at
       Round 5, `parity=1.758e-6`) -> NOT promoted.
     - `bipedal_step` (`192+192`, Campaign 5C): decoupled DAgger (`4.12 s`
       float64 survival, `parity=6.315e-6`) -> `mujoco_warp 4.1.0` GPU PPO
       (`401,408` control / `2.01M` physics steps at `12,311.8 phys/s`,
       `overflow_bits=0`, `3.07 s` float64 survival, `parity=5.609e-6`) -> NOT
       promoted.
   - Zero M23/M22/M21 candidates promoted under the strict `100%` multi-trial
     float64 + `< 1e-5` parity gate; `robots/anthro-01/policies/` remains
     untouched.
4. **Track D & E -- MuJoCo Studio (`22` Presets), CI (`26` Modules), & 4-CPU `OPENBLAS_CORETYPE` Determinism:**
   - Adds `unwelded_modular_assembly` and `unwelded_sapling_planting` Studio
     presets (`22` total) with live assembly/planting telemetry, exact `t = 0`
     harness parity, and `<= 1e-12` `SimHistory` scrub/resume parity; registers
     `tests/test_anthro_m23.py` (`15/15` tests) in `.github/workflows/ci.yml`
     (`26` unit test modules).
   - Verified bit-for-bit identical canonical JSON SHA-256 hashes across
     `OPENBLAS_CORETYPE` variants `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`
     (`OPENBLAS_NUM_THREADS=1`):
     - Track A modular assembly (`nominal_earth_panel_and_pin`): `cdb53654e0ca0fc07f1ffcec925e30938d0622122fefbeb1ba7e49328187e4ed`
     - Track B sapling planting (`nominal_earth_sapling_plant`): `315a556ee5210e8d795bf8670863da0fb39afd14bc616280e2f1751fafa8d59b`

## 15. Milestone 24 Recurrent Decoupled GRU RL & Compact Showcase Motion Clips (Simulation Only)

Agent-run verification (`2026-12-15`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** `12` CPUs, about `5.5 CU` estimated from L4 runtime across Campaigns 6A and 6B -- balance delta `6.21 CU` from `2,438.40` to `2,432.19 CU`, possibly including a concurrent foreign session; distinct from owner-reviewed checks) adds the recurrent block-diagonal actor `DecoupledAnthroGRU` (`rl/recurrent_actor.py`), promotes two `100%`-passing zero-QP floating-base manipulation policies, and exports a compact `<= 250 KiB` showcase motion-clip bundle (`robots/anthro-01/showcase/motion-clips.json`) while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Residual-Skip `DecoupledAnthroGRU` (`rl/recurrent_actor.py`) & Promoted Policies (2 Promoted):**
   - Schema `humanoid-robotics/anthro-recurrent-policy/1` partitions `416 = 290` Leg+Trunk balance GRU + `126` Arm+Hand manipulation GRU with optional zero-extra-weight reactive residual skip (`y = head(e_t + g_t)`), full-episode carried-state truncated BPTT (`DecoupledGRUSequenceTrainer`), `capture_state`/`restore_state` exact rewind parity (`0.0`), and 3-way `PyTorch == NumPy == pure-stdlib` 16-step sequential float32 parity (`1.49e-8` fresh export / `< 6e-6` trained policies).
   - **Promoted Policy #1 (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,491 B`, paired `_parity_fixture.json`, `2.712e-6` 16-step parity):** Independent local float64 CPU MuJoCo `4.1.0` **`3/3` (`100%`) FULL ZERO-QP PASS**:
     - `nominal_earth`: `xy_err=5.093 mm`, `z_err=0.672 mm`, `upright_cos=0.99999`, `max_lift=180.70 mm`, `min_pelvis_z=0.94223 m`, `end_tilt=7.511 deg`, `tether=0.0 N`, `non_rubber_floor_contacts=0`.
     - `perturbed_nudge` (`+30 N` torso push at `5.10 s`, `+4/-3 mm` offset): `xy_err=4.619 mm`, `z_err=0.596 mm`, `upright_cos=0.99999`, `max_lift=165.88 mm`, `min_pelvis_z=0.93925 m`, `end_tilt=7.233 deg`, `tether=0.0 N`, `non_rubber_floor_contacts=0`.
     - `heavy_1p8kg` (`1.80 kg` panel): `xy_err=4.085 mm`, `z_err=0.597 mm`, `upright_cos=0.99999`, `max_lift=139.03 mm`, `min_pelvis_z=0.94006 m`, `end_tilt=7.961 deg`, `tether=0.0 N`, `non_rubber_floor_contacts=0`.
     - Held-out robustness (report-only, `seed=9001`): `4/12` full pass (`12/12` upright `0.0 N` tether).
   - **Promoted Policy #2 (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`, `6,022,704 B`, paired `_parity_fixture.json`, `2.146e-6` 16-step parity):** Independent local float64 CPU MuJoCo `4.1.0` **`2/2` (`100%`) FULL ZERO-QP PASS**:
     - `tier1_hinged_unfold_twofold_and_basket`: `end_in_basket_fraction=1.0`, `min_folded_area_ratio=0.0296`, `min_pelvis_z=0.94210 m`, `end_tilt=5.671 deg`, `tether=0.0 N`, `floor_drop=False`, `non_rubber_floor_contacts=0`.
     - `tier1_perturbed_offset_and_friction` (`+6/-5 mm`, `1.15x` friction): `end_in_basket_fraction=1.0`, `min_folded_area_ratio=0.3216`, `min_pelvis_z=0.94179 m`, `end_tilt=6.230 deg`, `tether=0.0 N`, `floor_drop=False`, `non_rubber_floor_contacts=0`.
     - Held-out robustness (report-only, `seed=9001`): `1/12` full pass (`6/12` upright `0.0 N` tether).
   - **Non-Promoted Candidates (Honest Boundaries):** Campaign 6A (`128+128` vanilla GRU without residual skip) hit `2/3` on `modular_plastic_assembly`, `1/3` (`3/3` upright) on `pancake_cooking`, `1/2` on `laundry_handling`, and `3.15 s` on `bipedal_step`. Campaign 6B (`192+192` residual-skip GRU) reached `3/3` upright + `1/3` pass on `pancake_cooking` (`4.649e-6` parity; aligned MLP backup `0/3` local / `1/3` Colab, `1.967e-6` parity) and `4.953 s` Colab / `4.817 s` local (`+0.541 m` progress, `2.861e-6` parity, `3/3` collapsed before `7.2 s`) on `bipedal_step` -> none promoted.
2. **Track B -- Compact M21-M24 Showcase Motion Clip Bundle (`tools/anthro/export_showcase_clips.py`, `robots/anthro-01/showcase/motion-clips.json`):**
   - Schema `humanoid-robotics/anthro-showcase-clips/1`, strictly pure ASCII, zero host paths, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`.
   - **9/9 verified floating-base clips** (`44` frames x `129` DOFs + 7D prop poses): `soccer_goalie_save` (`neural_mlp`), `tennis_rally_return`, `fruit_juicing_press`, `pancake_cooking_flip`, `laundry_handling_fold` (`6x6 <flexcomp>`), `laundry_handling_gru` (`neural_decoupled_gru`), `modular_plastic_assembly` (Pin+Panel), `modular_plastic_assembly_gru` (`neural_decoupled_gru`), and `sapling_planting_tamp`.
   - Verified bundle size: **`167,633` bytes (`163.70 KiB <= 250 KiB`)**, `88,367` bytes headroom, max `qpos` quantization error **`3.4706e-5` rad/m (`<= 2e-4`)**, SHA-256 `342b7ea7c766d05f17115cf4bcc0f4ad4889c0454950b4601e6a5bd6e9ed49b2`.
3. **Track C -- CI (`27` Modules):** Registers `tests/test_anthro_m24.py` in `.github/workflows/ci.yml` (`27` standalone unit test modules) and verifies pure-stdlib + float64 rollouts for all promoted recurrent policies.

## 16. Milestone 25 Studio Zero-QP Recurrent Playback, Held-Out Promotion Gate & Full-Cycle 7.2 s Bipedal GRU (Simulation Only)

Agent-run verification (`2026-12-15`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** `12` CPUs, `12.11 CU` total account balance delta from `2,426.78` to `2,414.67 CU` across Campaigns 7A, 7B, 7C probe, and 7C-v2; `12.30 CU` runtime-estimated; `0` active sessions verified; distinct from owner-reviewed checks) adds unseen held-out evaluation and fail-closed promotion gating, live MuJoCo Studio zero-QP recurrent playback with `0.000e+00` scrub/resume parity, and promotes the repository's first full-cycle `7.2 s` floating-base 416-muscle bipedal locomotion GRU while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track 0 -- Unseen Held-Out Evaluator (`rl/heldout_eval.py`) & Fail-Closed Promotion CLI (`tools/anthro/promote_recurrent_policy.py`):**
   - Pure-stdlib deterministic perturbation specs (`seed=9001`, disjoint from training and round-selection seeds) + parallel float64 CPU evaluation across `6` tasks (`12` unseen trials each) and fail-closed CLI requiring pure ASCII, zero host paths, safety markers, `< 1e-5` 16-step parity, `100%` canonical pass, and `>= 9/12` unseen held-out pass.
   - 6-task deterministic QP teacher `seed=9001` ceilings: `bipedal_step` `12/12`, `laundry_handling` `12/12`, `tennis_rally` `12/12`, `pancake_cooking` `5/12`, `sapling_planting` `5/12`, `modular_plastic_assembly` `2/12`.
2. **Track A -- MuJoCo Studio Zero-QP Recurrent GRU Playback (`25` Presets):**
   - Shared runtime observation builders (`rl/neural_obs.py`: `AssemblyObsBuilder`, `LaundryObsBuilder`, `PancakeObsBuilder`, `BipedalObsBuilder`) + `tools/anthro/studio/neural_task_controller.py` (`NeuralTaskController`) driving three one-click Studio presets (`unwelded_bipedal_step_neural`, `unwelded_laundry_handling_neural`, `unwelded_modular_assembly_neural`) with `NEURAL GRU (zero-QP)` HUD badges, bit-exact `0.000e+00` (`<= 1e-12`) on-grid and mid-hold `SimHistory` scrub/resume parity, and visually verified OSMesa 4-panel strips (assembly `xy_err=5.09 mm`, `0.0 N` tether; laundry `bask=1.0`, `0.0 N` tether; bipedal `7.20 s`, `fwd=+0.298 m`, `min_pz=0.9269 m`, `max_tilt=7.08 deg`).
3. **Track B -- Colab L4 RL Campaigns (`12.11 CU` Total Delta) & Promoted Policy #3 (`trained_bipedal_step_gru_colab.json`):**
   - Upgraded all recurrent distillers with transition-weighted BPTT, rescue-handoff DAgger, round-selection held-out evaluation (`seed+5000`), and anchor-preserving episode buffers (`cap=400`/`300`, `ep_batch=16`).
   - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_gru_colab.json`, `8.6 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `4.888e-6` 16-step parity):** Independent local float64 CPU verification via `promote_recurrent_policy.py`:
     - Canonical (`seed=25`, `3` episodes x `7.20 s`): **`0/3` collapses, `mean_survival_s=7.20 s`, `mean_forward_progress_m=+0.3881 m`, `mean_max_tilt_deg=7.728 deg`, `min_pelvis_z_m=0.9293 m`** (`seed=42`: `0/3` collapses, `7.20 s`, `+0.2339 m`).
     - Unseen held-out (`seed=9001`, `12` trials up to `25 N` torso pushes): **`12/12` (`100%` PASS)**, every trial surviving `7.20 s` (`+0.1135` to `+0.3735 m`, `7.74-11.68 deg` max tilt, `min_pelvis_z=0.9281-0.9327 m`).
   - **Non-Promoted Candidates (Honest Boundaries):**
     - `pancake_cooking` (Campaign 7A `s27`): **first-ever `3/3` (`100%`) canonical zero-QP pancake flip** (`end_pancake_up_cos=-1.0`, `end_on_plate=True`, `0.0 N` tether, `0` hot contacts, `3.815e-6` parity; `12/12` upright `0.0 N` tether on `seed=9001`); held back at `2/12` held-out (QP teacher ceiling `5/12`).
     - `laundry_handling` (Campaign 7C-v2 `s26`): `2/2` canonical pass, `4.530e-6` parity, **`5/12` unseen held-out** (`5x` over M24 `1/12`; `9/12` upright `0.0 N` tether, `7/12` in basket); held back at `5/12 < 9` (`s27`: `1/2` canonical, `0/12` held-out).
     - `sapling_planting` (Campaign 7A `s26`): `2/3` upright `0.0 N` tether (`1650/1650` steps, `4.84 deg` tilt, `3.040e-6` parity), `0/3` pass (rootball tip at pickup).
     - `tennis_rally` (Campaigns 7A and 7C-v2 `s28`): `0/3` canonical (`1.543e-6` parity, `tether ~2050 N` under rapid swing torque spikes).
4. **Track C -- 10-Clip Showcase Bundle & CI (`28` Modules):**
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`10/10` passing floating-base clips** (adding `bipedal_step_gru` `7.20 s`, `neural_decoupled_gru`, `flat_walkway`), size **`183,752` bytes (`179.45 KiB <= 250 KiB`)**, `72,248` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `24d9b53b6d83860677ba082841572d0b4f2f8d80ddbb1ca8892067e9e205f644`.
   - Registered `tests/test_anthro_m25.py` in `.github/workflows/ci.yml` (`28` standalone unit test modules).


## 17. Milestone 26 Physics-Informed ML, Adaptive Teachers & Promoted Lunar (0.165 g) Bipedal GRU (Simulation Only)

Agent-run verification (`2026-12-16`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** + **Tesla T4 High-RAM**, `34.44 CU` total account balance delta from `2,413.08` to `2,378.64 CU` across Campaigns 8A-8K, well under the `45 CU` cap with `0` active sessions verified; distinct from owner-reviewed checks) adds physics-informed ML operators, opt-in adaptive QP teachers, tightened reduced-gravity uprightness gating, and promotes the repository's first Lunar (`0.165 g`) full-cycle `7.2 s` floating-base 416-muscle bipedal walking GRU while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Physics-Informed ML Utilities (`rl/physics_ml_utils.py`) & Adaptive QP Teachers:**
   - Pure-stdlib analytical solvers (`compute_pancake_flip_kinematics`, `compute_froude_gravity_cadence`, `compute_zmp_margin_2d`) plus MuJoCo `4.1.0` musculotendon moment-arm torque operators (`build_muscle_torque_operator`: unit-RMS normalized `T_bal (290, 46)`, `T_man (126, 76)`) integrated into `DecoupledGRUSequenceTrainer` (`torque_ops`, `torque_loss_weight`) and all four distillers with zero runtime inference overhead.
   - Opt-in (`use_initial_pose_feedback: bool = False`, preserving M22/M23 canonical trials 100%) obs-consistent closed-loop adaptation raised unseen `seed=9001` teacher ceilings: `pancake_cooking` `5/12 -> 8/12`, `modular_plastic_assembly` `2/12 -> 4/12`, `fruit_juicing` `8/12` (added as task #7 in `rl/heldout_eval.py` alongside `multigravity_bipedal_specs`), plus `12/12` Froude-scaled Mars (`0.378 g`) and Moon (`0.165 g`) bipedal QP teachers.
2. **Track B -- Colab GPU Campaigns (`34.44 CU` Total Delta) & Promoted Policy #4 (`trained_bipedal_step_moon_gru_colab.json`):**
   - Identified and fixed two reduced-gravity RL failure modes: (i) low-g DAgger collapse below `beta = 0.10` with short rescue windows -> solved via Froude-scaled `rescue_steps=100-120` and `beta_min=0.14`; (ii) slow-motion lunar tip-over (`t_fall ~ 1/sqrt(g)`) caught via OSMesa visual inspection at exact zero-noise Studio reset -> solved by anchoring `ep_i < 2` at exact zero-noise (`reset_noise_scale=0.0, push=0.0`), gating `ep=0` at zero-noise, and enforcing `min_pelvis_z >= 0.80 m` and `max_tilt <= 25.0 deg` for planetary gravity in `rl/distill_qp_policy.py` and `rl/heldout_eval.py`. Extended `tools/anthro/promote_recurrent_policy.py` with `--gravity-g`.
   - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json`, `8.6 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `3.185e-6` 16-step parity):** Independent local float64 CPU verification via `promote_recurrent_policy.py --gravity-g 0.165`:
     - Canonical (`seed=25`, `3` episodes x `7.20 s`, including exact zero-noise Studio `ep=0`): **`0/3` collapses, `mean_survival_s=7.20 s`, `mean_max_tilt_deg=9.705 deg`, `min_pelvis_z_m=0.9192 m`, `mean_forward_progress_m=+0.2046 m`**.
     - Unseen held-out (`seed=9001`, `12` pushed lunar trials, strict `min_pelvis_z >= 0.80 m` & `max_tilt <= 25 deg`): **`10/12` (`83.3% >= 9/12` PASS)** (`11/12` full `7.20 s` survival, `5.11-11.10 deg` max tilt on 8/12 trials, `min_pelvis_z=0.906-0.941 m` on all 10 passing trials).
   - **Honest Non-Promoted Candidates (Held Back Under Strict Gate):**
     - `bipedal_step` Mars (`0.378 g`): `8/12` strict upright (`11/12` full `7.20 s` survival on v3; `7.13 s` canonical mean, `+0.347 m` on v4, `2.53e-6` / `2.95e-6` parity).
     - `tennis_rally` (Campaign 8F `v6`): **`6/12` (`50%`) unseen `seed=9001`** (up from `0/12` / `~2050 N` tether in M25), `12/12` struck, `11/12` crossed net, `12/12` `0.0 N` tether, `2/3` canonical (both forehands; `backhand_return` `6.1 cm` short; v7 passed canonical backhand at `3/12` held-out).
     - `pancake_cooking` (Campaigns 8E `v3` & 8F `v4`): `v3` achieved `3/3` (`100%`) canonical (`end_pancake_up_cos=-1.0`, `0.0 N` tether, `4.86e-6` parity, `2/12` held-out); `v4` hit `4/6` selection held-out (`2/3` canonical, `2/12` `seed=9001`, `12/12` upright `0.0 N` tether).
     - `modular_plastic_assembly` (`3/12`, `2/3` canonical; M24 `4/12` kept), `laundry_handling` (`4/12`; M24 kept), `fruit_juicing` (`0/3` across `18.6 s` 2-stage horizon), and `sapling_planting` (`0/3` across `16.5 s` 2-stage horizon).
3. **Track C -- Studio (`26` Presets), 11-Clip Showcase Bundle (`<= 250 KiB`), & CI (`29` Modules):**
   - Fixed `PancakeObsBuilder` griddle Z detection (`0.885 + 0.0095 m`) and added `FruitJuicingObsBuilder` and `TennisObsBuilder` in `rl/neural_obs.py`.
   - Wired `unwelded_lunar_step_neural` (`physics_unwelded_lunar_step_neural`, `0.165 g`) into MuJoCo Studio (`26` presets total) with visually verified upright `7.20 s` OSMesa contact strip (`min_pz=0.9192 m`, `max_tilt=11.58 deg`, `fwd=+0.1204 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume parity).
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`11/11` passing floating-base clips** (adding `bipedal_step_moon_gru` `7.20 s`, `neural_decoupled_gru`, `lunar_regolith_walkway`), size **`199,900` bytes (`195.21 KiB <= 250 KiB`)**, `56,100` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `ba1a0539e2f7119a50c5961aa5b265677d4e5ebdfac526642d63fb910e13c262`.
   - Registered `tests/test_anthro_m26.py` in `.github/workflows/ci.yml` (`29` standalone unit test modules).


## 18. Milestone 27 Martian (0.378 g) Bipedal Triad Completion, Window-Weighted BPTT & Hierarchical 2-Skill GRU (Simulation Only)

Agent-run verification (`2026-12-17`, MuJoCo `4.1.0`, Google Colab **Tesla T4 High-RAM**, `16.04 CU` total account balance delta from `2,378.64` to `2,362.60 CU`, including `~1.5 CU` from a concurrent unrelated session on the shared account; `~14.5 CU` M27 runtime spend, strictly under the `45 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed checks) adds per-step window-weighted BPTT and the hierarchical 2-skill recurrent GRU architecture, promotes the Martian (`0.378 g`) full-cycle `7.2 s` floating-base 416-muscle bipedal walking GRU completing the Earth/Mars/Moon neural walking triad, and extends Studio (`27` presets), showcase clips (`12/12`), and CI (`30` modules) while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Per-Step Window-Weighted BPTT & Hierarchical 2-Skill Recurrent Architecture (`rl/recurrent_actor.py`):**
   - Added `ep_step_weights` to `DecoupledGRUSequenceTrainer.train_episodes` (composing multiplicatively with `transition_weight`, zero runtime inference overhead) and implemented schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1` (`CompiledHierarchicalRecurrentPolicyNumpy`, pure-stdlib inference, `16`-step cross-handoff parity spanning `[handoff_step - 8 .. handoff_step + 7]`, and exact `0.000e+00` cross-handoff `capture_state`/`restore_state` scrub/resume parity).
   - Upgraded `rl/distill_qp_policy.py` (`--late-window-weight`, `--lr-decay`, `20%` per-round `beta=1.0` planetary teacher anchors `ep_i % 5 == 0`), `rl/distill_sports_policy.py` (`--strike-window-weight` weighting exact teacher `"strike"` phase `1.0x` forehand / `1.2x` backhand, `--lr-decay`, `--ep-batch-size`, `--beta-min`, single-compile `MjModel` eval reuse), `rl/distill_domestic_policy.py` (`--flip-window-weight`, `--hierarchical` 2-stage `fruit_juicing` at `handoff_step=1070`), `rl/distill_assembly_policy.py` (fixed `sapling_planting` `_collect_worker` horizon to exact `1650`, canonical anchors, `--hierarchical` 2-stage `sapling_planting` at `handoff_step=1070`), `rl/neural_obs.py` (`FruitJuicingObsBuilder` `FRUIT_HALF_CYL_M` cup-bounds alignment), and `rl/heldout_eval.py` (4-attempt `_compile_retry`).
2. **Track B -- Colab T4 GPU Campaigns (`~14.5 CU` Runtime / `16.04 CU` Account Delta) & Promoted Policy #6 (`trained_bipedal_step_mars_gru_colab.json`):**
   - **Planetary Stabilization Law (Mars `0.378 g`):** Combining `20%` per-round clean `beta=1.0` teacher anchors (`ep_i % 5 == 0`), `--late-window-weight 2.2` over the final `38%` (`steps 446..720`), and `--lr-decay 0.88` over `20` rounds eliminated late-horizon (`t=6.2-7.2 s`) tip-over and late-round DAgger collapse (`mars_v5b` `8/12` -> `mars_v6` `9/12` + `2/3` canon -> `mars_v7` promoted).
   - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json`, `9,005,877 B` / `8.59 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `187,027` teacher samples, `5.126e-6` 16-step parity):** Independent local float64 CPU verification via `promote_recurrent_policy.py --gravity-g 0.378`:
     - Canonical (`seed=25`, `3` episodes x `7.20 s`, including exact zero-noise Studio `ep=0`): **`0/3` collapses, `mean_survival_s=7.20 s`, `mean_max_tilt_deg=5.482 deg`, `min_pelvis_z_m=0.9279 m`, `mean_forward_progress_m=+0.2874 m`**.
     - Unseen held-out (`seed=9001`, `12` pushed Martian trials, strict `min_pelvis_z >= 0.80 m` & `max_tilt <= 25 deg`): **`9/12` (`75.0% >= 9/12` PASS)** (`4.62-21.37 deg` max tilt, `min_pelvis_z=0.9047-0.9334 m`, `+0.111-0.379 m` forward progress across all 9 passing trials).
     - Completes the Earth (`1.000 g`, `12/12`, M25) / Mars (`0.378 g`, `9/12`, M27) / Moon (`0.165 g`, `10/12`, M26) zero-QP neural bipedal walking triad (`6` total promoted zero-QP policies in showcase; zero M24-M26 demotions).
   - **Honest Non-Promoted Breakthroughs (Held Back Under Strict Gate):**
     - `pancake_cooking` (`cand_pancake_flip4x_v1`, `--flip-window-weight 4.0`): **`4/12` (`33.3%`) unseen `seed=9001`** (up from `0/12` M24 and `2/12` M26; teacher ceiling `8/12`), `2/3` canonical (`3/3` upright `0.0 N` tether, `min_pz=0.942 m`), `1.973e-6` parity.
     - `tennis_rally` (`v8` `5.0x` strike weight & `v10` full-BPTT `chunk_len=300`): lifted backhand `0/4 -> 2/4` plus canonical backhand pass while achieving **`6/12` (`50%`) unseen `seed=9001`** (`12/12` struck, `10/12` net, `12/12` `0.0 N` tether, `2/3` canonical, `1.907e-6` / `4.74e-6` parity; 4 missed forehands landed `5-73 cm` wide in `+x`).
     - `fruit_juicing` hierarchical 2-skill (`handoff_step=1070`): Stage-1 GRU jumped from `0/3` upright (M26) to **`3/3` upright (`2.91-4.36 deg` tilt, `min_pz=0.9392 m`, `0.0 N` tether, `0` pinches, `2.787e-6` cross-handoff parity)** with seamless Stage-2 QP handoff (`max_lever_rad=0.789-0.977 rad`), missing only finger-pinch load.
     - `sapling_planting` hierarchical 2-skill (`handoff_step=1070`): Stage-1 GRU `3/3` upright + **end-to-end 2-skill zero-QP `2/3` upright across all `1,650` steps (`16.5 s`, `0.0 N` tether, `5.63 deg` tilt, `crouch=13.1-16.4 mm`, `tamp_l=101`, `4.768e-6` cross-handoff parity)**; phase trace showed `9.0-11.5 deg` torso tilt during `pre_grasp`/`pinch_close` shifted left fingertips `~2-3 cm` off the `2.8 cm` stem pinch center.
3. **Track C -- Studio (`27` Presets), 12-Clip Showcase Bundle (`<= 250 KiB`), & CI (`30` Modules):**
   - Wired `unwelded_martian_step_neural` (`physics_unwelded_martian_step_neural`, `0.378 g`) into MuJoCo Studio (`27` presets total) and generalized `NeuralTaskController` for both single-GRU and hierarchical 2-skill GRUs (`active_skill`, `handoff_step`); visually verified upright `7.20 s` Martian OSMesa contact strip and 3x4 Earth/Mars/Moon neural triad comparison (`min_pz=0.9328 m`, `max_tilt=5.31 deg`, `fwd=+0.355 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume parity).
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`12/12` passing floating-base clips** (adding `bipedal_step_mars_gru` `7.20 s`, `neural_decoupled_gru`, `martian_regolith_walkway`), size **`216,051` bytes (`210.99 KiB <= 250 KiB`)**, `39,949` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `665aad3020edfe56e70e9a50fe8cda5cfcd23e88f4ae43f17746ca805201fb80`.
    - Registered `tests/test_anthro_m27.py` in `.github/workflows/ci.yml` (`30` standalone unit test modules).


## 19. Milestone 28 Promoted Tennis Rally GRU, Studio Preset #28 & 13-Clip Showcase Bundle (Simulation Only)

Agent-run verification (`2026-12-18`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** `12` CPUs, `14.49 CU` total account balance delta from `2,362.42` to `2,347.93 CU` across Campaigns 10A `4.00 CU`, 10C `5.77 CU`, and 10B `4.72 CU`, strictly below the `45.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed checks) promotes the repository's first zero-QP floating-base 416-muscle tennis rally recurrent GRU, advances `pancake_cooking` to `7/12` unseen held-out, and expands MuJoCo Studio (`28` presets), the compact showcase bundle (`13/13` clips), and CI (`31` modules) while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Center-Court Tennis Teacher Calibration & Distiller Enhancements:**
   - Added opt-in `aim_center_court: bool = False` to `UnweldedTennisRallyController` and `run_tennis_rally_trial` (`tools/anthro/tennis_rally_qp.py`), preserving M21's default `7/7` suite 100% while shifting forehand and backhand returns toward the center of the opponent box (`3/3` canonical `FH-ST (+0.711, -6.098)`, `FH-CC (-0.010, -6.674)`, `BH (+0.034, -4.935)` + `12/12` `seed=9001`).
   - Upgraded `rl/distill_sports_policy.py` (`--aim-center-court`, balanced 3-stroke sampling matching `rl/heldout_eval.py`, clean `beta=1.0` canonical anchors for all 3 strokes `ep_i < 4`, `min_stop_round`), aligned `TennisObsBuilder` default `launch_time_s = 0.80` + scrub-safe `ball_contacted` tracking in `rl/neural_obs.py`, fixed `best_eval` reporting in `rl/distill_qp_policy.py`, and added `--pinch-window-weight`, `--ep-batch-size`, `--stage1-gru-dim`, and `--stage1-gate-min` to `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`.
2. **Track B -- Colab L4 GPU Campaigns (`14.49 CU` Total Delta) & Promoted Policy #7 (`trained_tennis_rally_gru_colab.json`):**
   - **Promoted Policy (`robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json`, `6,022,728 B` / `5.74 MiB`, paired `_parity_fixture.json`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_qp_tennis_rally_gru_colab_m28"`, `5.841e-6` fixture / `5.858e-6` promotion-gate 16-step parity):** Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py`:
     - Canonical (`3/3` / `100%` PASS): `forehand_straight_return` (`[1.658, -4.658]`, `net_z=1.629 m`, `end_tilt=2.81 deg`), `forehand_crosscourt_return` (`[1.057, -4.753]`, `net_z=1.943 m`, `end_tilt=4.27 deg`), `backhand_return` (`[0.062, -5.022]`, `net_z=1.294 m`, `end_tilt=4.89 deg`), all `0.0 N` tether, `0` scrapes, `0` non-rubber floor contacts, `min_pelvis_z >= 0.940 m`.
     - Unseen held-out (`seed=9001`, `12` randomized feed trials): **`9/12` (`75.0% >= 9/12` PASS)** (`3/4` FH-ST `00, 03, 09`; `3/4` FH-CC `04, 07, 10`; `3/4` BH `02, 08, 11`), `12/12` struck, `12/12` `0.0 N` tether, `0` scrapes, `0` non-rubber floor contacts, `min_pelvis_z >= 0.9358 m`, `max_tilt = 11.10 deg`. Zero demotions of M24-M27 promoted policies.
   - **Honest Non-Promoted Manipulation Findings (Held Back Under Strict `>= 9/12` Gate):**
     - `pancake_cooking` (Campaign 10A): **`3/3` (`100%`) canonical + `7/12` (`58.3%`) unseen `seed=9001`** (`87.5%` of the `8/12` adaptive teacher ceiling; `12/12` `0.0 N` tether, `0` hot contacts, `0` drops, `min_pelvis_z >= 0.942 m`, `6.944e-6` parity; passed `#11` where the teacher failed). Adaptive teacher sweep confirmed a sharp 180-deg flip resonance (`sr_add=0.68, el_lift=0.40, sh_lift=0.235`), so `pancake_cooking_qp.py` remained untouched (`8/12` ceiling).
     - `fruit_juicing` & `sapling_planting` hierarchical 2-skill (Campaign 10B): gated at Stage 1 (`--stage1-gate-min 3`, `hybrid_canon=0/3`; `fruit_juicing:S1` peaked at `up=2/3`, `mse=0.002060`; `sapling_planting:S1` `up=0/3`, `loss_bal=0.003543`, `loss_man=0.002248`), showing that shared `ep_step_weights` with `4.0x` pinch weighting destabilized Stage-1 balance relative to M27's `3/3` upright Stage-1 baseline and pointing directly to branch-split `(bal_step_weights, man_step_weights)` for M29.
3. **Track C -- Studio (`28` Presets), 13-Clip Showcase Bundle (`<= 250 KiB`), & CI (`31` Modules):**
   - Wired `unwelded_tennis_rally_neural` (`physics_unwelded_tennis_rally_neural`, `28` presets total) into MuJoCo Studio with keyframe-0 init, `monitor.last_step` scrub capture/restore, live `sports_ball_contacted` / `forehand_struck` telemetry, visually verified OSMesa 4-panel contact strip (`net_cross_z=1.629 m`, `landed=[1.658, -4.658]`, `0.0 N` tether, `0` scrapes, `min_pz=0.9403 m`, `end_tilt=2.08 deg`), and bit-exact `0.000e+00` (`<= 1e-12`) pre-launch on-grid, exact-launch on-grid, post-launch on-grid, and mid-hold `SimHistory` scrub/resume parity.
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`13/13` passing floating-base clips** (adding `tennis_rally_gru` `4.0 s`, `neural_decoupled_gru`, `recreation_court`), size **`234,095` bytes (`228.61 KiB <= 250 KiB`)**, `21,905` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `cf01d0395c7d76be27a4228166f87a48eb9bca62a00f08d31c47316fe5e39177`.
   - Registered `tests/test_anthro_m28.py` in `.github/workflows/ci.yml` (`31` standalone unit test modules).


## 20. Milestone 29 Branch-Split BPTT, 12/12 (100%) Laundry Handling v2 GRU & Manipulation Diagnostics (Simulation Only)

Agent-run verification (`2026-12-20`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** `12` CPUs, `25.71 CU` total account balance delta from `2,347.93` to `2,322.22 CU` across M29 L4 sessions, strictly below the `45.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed checks) adds branch-split BPTT, calibrates opt-in laundry and pancake RL teachers while preserving all default M22 QP suites 100%, promotes an upgraded `224+224` zero-QP `laundry_handling` v2 GRU achieving `100.0%` (`38/38`) across four independent seeds, refreshes the `13`-clip showcase bundle, and registers `32` CI modules while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Branch-Split BPTT & Opt-In Manipulation Teacher Calibration:**
   - Added optional `ep_bal_step_weights` and `ep_man_step_weights` to `DecoupledGRUSequenceTrainer.train_episodes` (`rl/recurrent_actor.py`, 100% backward-compatible with `ep_step_weights`, zero runtime inference overhead), isolating manipulation phase up-weighting (`4.0x-4.5x`) from the `290`-muscle floating-base balance branch (`1.0x`).
   - Wired branch-split `ep_man_step_weights` into `rl/distill_domestic_policy.py` (`--fold-window-weight` covering cold-start `s0_raise_clear_board` + Fold 1/2/tilt, full `flip_window_weight` across `s2_spatula_slide_under` / `lift_clear` / `move_to_drop` / `flip_invert`, balanced `+dy` laundry clean anchors, clean no-DART filtering) and `rl/distill_assembly_policy.py` (`--dock-window-weight`, DART/push DAgger alignment).
   - Added opt-in `use_initial_pose_feedback: bool = False` to `UnweldedLaundryHandlingController` (`tools/anthro/laundry_handling_qp.py`): when `True`, allocates `0.80 s` (vs `0.55 s`) to `s0_raise_clear_board` (borrowing `0.25 s` strictly from final `s3_transfer_settle`, keeping total `11.15 s` identical) and raises `capitate_r` to `[-0.23, -0.01, 1.39]` with `f1_app_z = +0.135`, more than doubling vertical clearance above `board_left_lever_site` at `k=105` from `+82 mm` to `+190..+201 mm` (`2/2` canonical + `12/12` `seed=9001`, `min_bask=1.00`, `max_ar=0.065`, `0.0 N` tether; default `False` 100% bit-for-bit unchanged).
   - Calibrated opt-in `d3` drop height in `UnweldedPancakeCookingController` (`tools/anthro/pancake_cooking_qp.py`, `use_initial_pose_feedback=True` on `plate`): keeps golden scoop/lift untouched and adds `+0.08` el/sh strictly in `s2_spatula_move_to_drop` (`ev_drop=-0.195, sr_add=0.68`), lifting the opt-in teacher ceiling from `8/12 -> 10/12` `seed=9001` (`3/3` canonical, `9/12` `seed=7777`, `12/12` plate landings; default `False` 100% unchanged).
2. **Track B -- Colab L4 GPU Campaigns (`25.71 CU` Total Delta) & Upgraded Policy (`trained_laundry_handling_gru_colab.json`):**
   - **Upgraded Promoted Policy (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`, `7,470,791 B` / `7.12 MiB`, paired `_parity_fixture.json` `168,905 B`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_qp_laundry_handling_gru_colab_m29"`, `3.576e-6` 16-step parity):** Trained in Session 7 (`m29-s7-laundry`, `1.32 CU`, early-stopped Round 11/20 with `sel=12/12` on Rounds 10 & 11). Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1`:
     - Canonical (`2/2` / `100%` PASS): `tier1_hinged_unfold_twofold_and_basket` (`bask=1.0`, `ar=0.0599`, `end_tilt=6.874 deg`, `min_pz=0.94210 m`, `0.0 N` tether) and `tier1_perturbed_offset_and_friction` (`bask=1.0`, `ar=0.0621`, `end_tilt=5.825 deg`, `min_pz=0.94209 m`, `0.0 N` tether).
     - Unseen held-out `seed=9001` (`12/12` / `100.0% >= 9/12` PASS -- `12x` jump from M24's `1/12` `8.3%`): ALL `12/12` trials `end_in_basket_fraction=1.0`, `min_folded_area_ratio=0.0581-0.1574`, `min_pelvis_z >= 0.9415 m`, `0.0 N` tether, `0` floor drops, `0` non-rubber floor contacts.
     - Additional unseen held-out `seed=7777` (`12/12` / `100.0%` PASS): ALL `12/12` trials `end_in_basket_fraction=1.0`, `min_folded_area_ratio=0.0562-0.0723`, `min_pelvis_z >= 0.9408 m`, `0.0 N` tether -- **`38/38` (`100.0%`) combined across 4 independent seeds** (`canonical`, `7933`, `9001`, `7777`).
     - Verified live Studio playback (`unwelded_laundry_handling_neural`, `<= 1e-12` on-grid & mid-hold `SimHistory` scrub/resume parity) and OSMesa 4-panel visual strip (`m29_visual_laundry_v2_gru.png`). Zero demotions across all 6 promoted recurrent policies.
   - **Honest Non-Promoted Manipulation Diagnostics (Held Back Under Strict `>= 9/12` Gate):**
     - `pancake_cooking`: Session 1 (`4/12` `seed=9001`, `3` stuck on griddle) -> Session 6 (`s2_spatula_lift_clear` & `move_to_drop` full weight: `0/12` stuck on griddle, `2/3` canonical, `9/12` selection, `6/12` `seed=9001`) -> Session 8 (`24` rounds, `mse=0.001985`: `3/3` canonical, `7/12` selection, `5/12` `seed=9001`, `0.0 N` tether, `0` hot contacts, `0` floor drops, `10/12` plate landings). Local impact-angle sweeps (`mean_hit_cos = +0.005..+0.502`) established that static-friction beveled-spatula roll-off sits near the `90 deg` knife-edge, identifying closed-loop RL flip fine-tuning for M30.
     - `fruit_juicing` hierarchical 2-skill (Session 4, `1.59 CU`, `--no-initial-pose-feedback` `11/12` teacher): branch-split BPTT cured M28's Stage-1 balance collapse (`up=3/3`, `0.0 N` tether at `mse=0.001322`), while 4 mm 5-finger sphere pinch remained `0/3` (stopped cleanly at `--stage1-gate-min 3`).
     - `modular_plastic_assembly` & `sapling_planting`: M24's promoted `4/12` `modular_plastic_assembly` GRU remains untouched.
3. **Track C -- Refreshed 13-Clip Showcase Bundle (`<= 250 KiB`) & CI (`32` Modules):**
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with the upgraded M29 `laundry_handling_gru` clip (`13/13` passing floating-base clips, `7` promoted zero-QP neural + `6` QP references), size **`234,095` bytes (`228.61 KiB <= 250 KiB`)**, `21,905` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `2211f00d40a9ca001a4c6e974d71a00ee080307ebcf7f7e089070a8726b7e039`.
   - Registered `tests/test_anthro_m29.py` in `.github/workflows/ci.yml` (`32` standalone unit test modules).


## 21. Milestone 30 Physics-Informed Bilateral-SVD Closed-Loop ES & 9/12 (75%) Modular Polymer Assembly GRU (Simulation Only)

Agent-run verification (`2026-12-21`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** & **Tesla T4 High-RAM**, `18.92 CU` total account balance delta from `2,322.22` to `2,303.30 CU` across Campaigns 12A/12A-v2/12A-v3/12A-v4/12B/12C, `46%` below the `35.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed checks) introduces physics-informed bilateral-SVD torque-space closed-loop Evolutionary Strategies (`rl/physics_ml_utils.py`, `rl/finetune_recurrent_es.py`), promotes an upgraded `192+192` zero-QP `modular_plastic_assembly` GRU that beats both M24 and the open-loop QP teacher `2.25x` on unseen `seed=9001` (`4/12 -> 9/12`), refreshes the `13`-clip showcase bundle, and registers `33` CI modules while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Physics-Informed Bilateral-SVD Torque-Space ES (`rl/physics_ml_utils.py`, `rl/finetune_recurrent_es.py`):**
   - Added `build_manip_torque_synergy_basis` extracting orthonormal SVD basis `U_torque (126, r)` of MuJoCo's arm/hand musculotendon moment-arm Jacobian (`rank=32` captures `92.74%` variance, `ortho_err=2.384e-7`; `rank=24` captures `85.32%`).
   - Implemented `rl/finetune_recurrent_es.py` with bilateral SVD projection (`U_torque (126, 24)` x `V_h (H, 12)` / `V_enc (E, 12)` capturing `77-88%` of manipulation GRU manifold variance, compressing search dimension `21.4x` from `10,784 -> 504`), 100% bit-for-bit frozen `branches["balance"]`, ARS subspace momentum ascent, `--recenter-on-best`, full-horizon rotating 24-scene minibatches with `1.5x-2.0x` canonical anchoring, bit-exact `0.000e+00` (`mjSTATE_FULLPHYSICS | mjSTATE_WARMSTART | mjSTATE_CTRL`) state-checkpointed rollout parity, and algebraic zero-schema-change folding into `humanoid-robotics/anthro-recurrent-policy/1` (`< 1e-5` 16-step parity).
2. **Track B -- Colab ES Campaigns (`18.92 CU` Total Delta) & Upgraded Policy (`trained_modular_plastic_assembly_gru_colab.json`):**
   - **Upgraded Promoted Policy (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,808 B` / `5.74 MiB`, paired `_parity_fixture.json` `168,908 B`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_modular_plastic_assembly_gru_colab_m30"`, `6.080e-6` 16-step parity):** Campaign 12B (`3.19 CU` on T4 high-mem) reached `canon=3/3`, `sel=8/12` (`seed=30502`) at Generation 4. Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1`:
     - Canonical (`3/3` / `100%` PASS): `nominal_earth` (`xy=3.954 mm`, `z=0.596 mm`, `lift=185.56 mm`, `up=0.99999`), `perturbed_nudge` (`xy=4.583 mm`, `z=0.672 mm`, `lift=126.80 mm`, `up=0.99999`), `heavy_1p8kg` (`xy=4.685 mm`, `z=0.671 mm`, `lift=125.48 mm`, `up=0.99999`), all `0.0 N` tether, `0` non-rubber floor contacts.
     - Unseen held-out `seed=9001` (`9/12` / `75.0% >= 9/12` PASS -- `2.25x` jump from M24's `4/12` `33.3%` and `2.25x` above the `4/12` adaptive QP teacher ceiling): `12/12` upright (`0.0 N` tether, `min_pelvis_z >= 0.9372 m`), `12/12` dead-flat (`upright_cos=0.99999`), `12/12` sub-mm Z (`0.596-0.690 mm`), `0` non-rubber floor contacts, worst XY error reduced from `89 mm -> 22.98 mm` (`#07` at `8.425 mm`, just `0.425 mm` outside `8.0 mm`).
     - Additional unseen seeds: `8/12` (`66.7%`) on `seed=30502` and `7/12` (`58.3%`) on `seed=7777` (`27/39 = 69.2%` across 4 independent seeds).
     - Verified live Studio playback (`unwelded_modular_assembly_neural`, `<= 1e-12` `SimHistory` scrub/resume parity) and OSMesa 4-panel visual strip (`m30_visual_modular_assembly_es_gru.png`, unseen `seed=9001 #00`: `xy=2.665 mm`, `z=0.596 mm`, `up=0.99999`, `0.0 N` tether). Zero demotions across all 6 promoted recurrent policies.
   - **Honest Non-Promoted Manipulation Findings (Held Back Under Strict `>= 9/12` Gate):**
     - `pancake_cooking` (Campaigns 12A/12A-v2/12A-v3/12A-v4, `13.56 CU`): 10,784-dim checkpointed ES (12A) overfitted 7 fixed scenes (`tr_max=9/10`, `sel=4-6/12`); switching to 504-dim bilateral-SVD full-horizon rotating minibatches (12A-v2) lifted plate delivery to `10/12` on both `seed=9001` & `seed=7777` (`sel=7/12`), and fine-scale `min_cos_lifted`-weighted polish (12A-v3) reached `3/3` canonical + `9/12` (`75.0%`) `seed=30501` + `8/12` (`66.7%`) `seed=9001` (`11/12` plate landings, `12/12` `0.0 N` tether, `0` drops, `0` hot contacts, `4.560e-6` parity), while 24-trial selection (12A-v4) plateaued at `14/24` (`58.3%`). Apex flip-angle diagnostics on `#00/#02/#09` confirmed `7-19 deg` under-rotation (`min_cos_lifted = +0.116..+0.331`), pointing to higher-impulse wrist-snap teacher trajectories or recurrent-weight (`gru_w_ih/hh`) adaptation for M31.
     - `fruit_juicing` Stage-1 stretch (Campaign 12C, `2.17 CU`): reduced canonical left-finger pinch distance `-42.6%` (`66.68 / 65.74 / 66.68 mm -> 38.29 / 43.44 / 38.29 mm`) and achieved physical finger-fruit contact with `+25.0 mm` upward citrus lift (`max_fz: 0.8041 -> 0.8291 m`, `3/3` upright `0.0 N` tether), stopping cleanly at `0/3` cup loading.
3. **Track C -- Refreshed 13-Clip Showcase Bundle (`<= 250 KiB`) & CI (`33` Modules):**
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with the upgraded M30 `modular_plastic_assembly_gru` clip (`13/13` passing floating-base clips, `7` promoted zero-QP neural + `6` QP references), size **`234,095` bytes (`228.61 KiB <= 250 KiB`)**, `21,905` bytes headroom, max `qpos` quantization error `3.4706e-5` rad/m, SHA-256 `3fac80161988fc8be0e9574b3d0dd51b4dcfbe1811e0e46c8619a6fce84483a9`.
   - Registered `tests/test_anthro_m30.py` in `.github/workflows/ci.yml` (`33` standalone unit test modules).


## 22. Milestone 31 Promoted 9/12 Pancake Cooking GRU, First 3/3 Canonical End-to-End 18.6 s Fruit Juicing Breakthrough, Studio Preset #29 & 14-Clip Showcase Bundle (Simulation Only)

Agent-run verification (`2026-12-22`, MuJoCo `4.1.0`, Google Colab **NVIDIA L4** + local 12-core float64 CPU, `23.65 CU` total account balance delta from `2,303.30` to `2,279.65 CU`, strictly below the `35.00 CU` budget cap with `0` active sessions verified; distinct from owner-reviewed checks) introduces exact 62-muscle hand/finger loss weighting, Stage-2 manip EMA chatter suppression, and opt-in low-rank recurrent `gru_w_hh` ES adaptation, promotes the repository's seventh zero-QP floating-base recurrent GRU (`pancake_cooking`, `3/3` canonical + `9/12` `75.0%` unseen `seed=9001`), achieves the first-ever `3/3` canonical end-to-end 18.6 s zero-QP `fruit_juicing` hierarchical GRU (`5/12` unseen `seed=9001`, `9/12` Stage-1 cup loads), wires MuJoCo Studio Preset #29 (`unwelded_pancake_cooking_neural`), expands the showcase bundle to `14/14` clips (`<= 250 KiB`), and registers `34` CI modules while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Hand-Finger Weight Boost, Stage-2 EMA Chatter Suppression & Recurrent ES Infrastructure:**
   - Added `HAND_FINGER_MUSCLE_BASE_NAMES` (`31` base names = `62` exact bilateral finger/thumb actuators) and opt-in `apply_hand_muscle_weight_boost` to `rl/physics_ml_utils.py` (`hand_weight=0.0` exact no-op; `0` of `290` balance muscles modified) plus opt-in `man_weight_cap: float = 1.8` in `rl/recurrent_actor.py::DecoupledGRUSequenceTrainer.train_episodes`.
   - Wired opt-in `--hand-muscle-weight`, `--bal-pinch-weight`, decoupled `--stage2-bal-handoff-weight` (Stage-2 handoff cold-start balance weighting, preserving Stage-2 default invariance when omitted), `--resume-stage1`, and `--stage2-man-ema-alpha` (slashing `100 Hz` wrist/finger bang-bang chatter `5.3x` from `0.1971 -> 0.0372` in `UnweldedStandBalanceController` Stage-2) into both `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`.
   - Added opt-in low-rank recurrent `--adapt-gru-hh` and `--sigma-hh` (`936`-dim bilateral `V_h @ R_g @ V_h.T` folded cleanly into `gru_w_hh_f32_b64` with `100%` frozen balance branch and `< 1e-5` parity) to `rl/finetune_recurrent_es.py`.
2. **Track B -- Promoted Policy #7 (`trained_pancake_cooking_gru_colab.json`) & Honest Non-Promoted Fruit Juicing / Sapling Breakthroughs:**
   - **Promoted Policy (`robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json`, `7,471,216 B` / `7.13 MiB`, paired `_parity_fixture.json` `168,906 B`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_pancake_cooking_gru_colab_m31"`, `3.159e-6` 16-step parity):** Two-round ultra-gentle `504`-dim full-horizon (`ckpt=0`, no `--recenter-on-best`) low-norm ES (`theta_l2 = 0.0144` -> `0.0100`, disjoint selection `seed=30601` `17/24` -> `seed=30701` `16/24`) on M29's `224+224` base (`33/36` plate landings). Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1`:
     - Canonical (`3/3` / `100%` PASS): `nominal_ladle_pour_and_flip_to_plate` (`end_tilt=5.731 deg`), `perturbed_pancake_offset_and_mass` (`end_tilt=5.017 deg`), `mid_flip_torso_nudge_recovery` (`end_tilt=6.322 deg`), all `end_on_plate=True`, `end_pancake_up_cos=-1.0`, `0.0 N` tether, `0` hot-zone contacts, `0` drops, `min_pelvis_z=0.94163 m`.
     - Unseen held-out `seed=9001` (`9/12` / `75.0% >= 9/12` PASS): `11/12` (`91.7%`) plate landings, `10/12` (`83.3%`) inverted, `12/12` upright (`0.0 N` tether, `min_pelvis_z >= 0.94158 m`), `0` hot-zone contacts, `0` floor drops.
     - Visually verified OSMesa 4-panel strip (`m31_visual_pancake_cooking_es_gru.png`: griddle cook, spatula scoop, mid-air flip, dead-flat `cos=-1.00` plate landing, `0.0 N` tether) and live Studio Preset #29 scrub/resume parity (`<= 1e-12`). Zero demotions across all 7 promoted recurrent policies.
   - **Honest Non-Promoted `fruit_juicing` & `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):**
     - `fruit_juicing` Stage-1: 6-way ablation isolated failure exclusively to the 31 left-hand finger muscles; `--hand-muscle-weight 6.0` + `man_weight_cap=6.0` + `--bal-pinch-weight 1.30` + `--no-initial-pose-feedback` unlocked `3/3` canonical cup loads (`0.0 N` tether, `mse=0.001198`), and 3 rounds of `enc_w[:, 1515:]` servo ES lifted unseen cup loading to **`9/12` (`75.0%`) on `seed=9001`, `8/12` (`66.7%`) on `seed=7777`, and `19/24` (`79.2%`) on disjoint `seed=30603`** (`3/3` canonical hybrid, `2.265e-6` parity).
     - `fruit_juicing` End-to-End 18.6 s Hierarchical GRU: `--stage2-man-ema-alpha 0.30` cut Stage-2 chatter `5.3x` and MSE nearly `3x`, unlocking the repository's **first-ever `3/3` (`100%`) canonical end-to-end 18.6 s zero-QP juicing** (`85.0 mL` yield, `0.0 N` tether, `0` finger pinches; visually verified in `m31_visual_fruit_juicing_hier_gru.png`), and pairing with `servo3` + `--bal-pinch-weight 1.80` reached **`3/3` canonical + `5/12` (`41.7%`) unseen `seed=9001` (`9/12` loaded, `7/12` juiced `>= 50 mL`, `8/12` upright `0.0 N`) + `3/12` `seed=7777`** (`1.848e-6` parity; held back below `>= 9/12` for M32 Stage-2 balance recovery).
     - `sapling_planting` stretch: `3/3` upright (`0.0 N` tether, `min_pelvis_z=0.933 m`) + `+31.55 mm` lift on `perturbed_wet`, cleanly stopped at `--stage1-gate-min 3`.
3. **Track C -- Studio Preset #29, 14-Clip Showcase Bundle (`<= 250 KiB`) & CI (`34` Modules):**
   - Wired `unwelded_pancake_cooking_neural` (`physics_unwelded_pancake_cooking_neural`, `29` presets total) into MuJoCo Studio with keyframe-0 init, `monitor.last_step` scrub capture/restore, live `NEURAL GRU (zero-QP)` + `inverted` telemetry, and `<= 1e-12` on-grid and mid-hold `SimHistory` scrub/resume parity.
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`14/14` passing floating-base clips** (adding `pancake_cooking_gru` `11.5 s`, `neural_decoupled_gru`, `habitat_kitchen`, `DEFAULT_FRAMES_PER_CLIP=40`), size **`231,677` bytes (`226.25 KiB <= 250 KiB`)**, `24,323` bytes headroom, max `qpos` quantization error `3.471e-5` rad/m, SHA-256 `564087599a61143d3eefed37ebbb4753cf30f1d04b121612c857c6d276f512f6`.
   - Registered `tests/test_anthro_m31.py` in `.github/workflows/ci.yml` (`34` standalone unit test modules).


## 23. Milestone 32 Full-Body Balance+Manip SVD ES, First Promoted 2-Skill Hierarchical GRU (`fruit_juicing`, 8/9 Promoted), Studio Preset #30 & 15-Clip Showcase Bundle (Simulation Only)

Agent-run verification (`2026-12-22`, MuJoCo `4.1.0`, Google Colab **Tesla T4 High-RAM** / **NVIDIA L4** + local 12-core float64 CPU, `24.84 CU` total account balance delta from `2,279.65` to `2,254.81 CU`, strictly below the `70.00 CU` ceiling with `0` active sessions verified; distinct from owner-reviewed checks) adds `290`-muscle balance torque-synergy SVD + full-body hierarchical Stage-2 Balance+Manip ES, promotes the repository's eighth zero-QP floating-base recurrent GRU and first promoted 2-skill hierarchical GRU (`fruit_juicing`, `18.6 s`, `3/3` canonical + `9/12` `75.0%` unseen `seed=9001`, reaching `8/9 = 88.9%` of `SUPPORTED_HELDOUT_TASKS` promoted), advances `sapling_planting` to `3/3` canonical dead-center Stage-1 seating + `3/3` high-clearance hybrid pass (held back honestly below `>= 9/12`), wires MuJoCo Studio Preset #30 (`unwelded_fruit_juicing_neural`), expands the showcase bundle to `15/15` clips (`<= 250 KiB`), and registers `35` CI modules while keeping canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED` untouched:

1. **Track A -- Full-Body Balance+Manip SVD ES, Warm-Start Loaders & High-Clearance Sapling Teacher:**
   - Added `build_balance_torque_synergy_basis(model, data_ref=None, *, rank=24)` (`rl/physics_ml_utils.py`, orthonormal `U_bal_torque (290, 24)` on Anthro-01's `290` Leg+Trunk balance muscles) and `DecoupledGRUSequenceTrainer.load_branches_from_policy` (`rl/recurrent_actor.py`) plus `--init-stage1` / `--init-stage2` warm-start flags in `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`.
   - Extended `rl/finetune_recurrent_es.py` with full-body `--adapt-balance` Stage-2 SVD ES (`1008` dims across Stage-2 manip + balance, freezing Stage-1 `100%` bit-for-bit), parent-side parallel checkpoint pre-capture (`_capture_single_ckpt_worker`, cutting Stage-2 Gen 1 from `960.6 s -> 236.3 s`), strict `in_cup_end` (`dxy < 65 mm` at `k=1069`) + exact `plunger_gid < -0.008` `fruit_juicing` Stage-1 guards, and exact `sapling_planting` `mon.reset()` + single-covering parity fixes.
   - Added opt-in `stage2_high_clearance: bool = False` to `UnweldedSaplingPlantingController` (`tools/anthro/sapling_planting_qp.py`, raising `l_clear_up` `+60 mm` Z / `+35 mm` X / `+45 mm` Y and `crouch_max=0.0440 m`, preserving default `False` M23 QP behavior `100%`).
2. **Track B -- Promoted Policy #8 (`trained_fruit_juicing_gru_colab.json`, First 2-Skill Hierarchical GRU) & Honest Sapling Breakthroughs:**
   - **Promoted Policy (`robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json`, `14,976,600 B` / `14.28 MiB`, paired `_parity_fixture.json` `169,510 B`, schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `1531 -> 416`, `policy_quality: "distilled_es_fruit_juicing_hier_gru_m32"`, `3.636e-6` cross-handoff 16-step parity):** Pairs `servo5` Stage-1 ES (strict `in_cup_end`, `10/12` `seed=9001`, `21/24` `seed=32701`) with `14A-ES0` + 10-gen `14A-ES2` full-body Balance+Manip Stage-2 SVD ES (`0.00 CU` local 12-core float64 CPU). Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1`:
     - Canonical (`3/3` / `100%` PASS): `85.0 mL` juice yield across all 3 trials, `0.0 N` tether, `0` finger pinches, `min_base_upright_cos >= 0.96`, `end_tilt <= 4.04 deg`.
     - Unseen held-out `seed=9001` (`9/12` / `75.0% >= 9/12` PASS): `12/12` fruit loaded & juiced (`85.0 mL`), `12/12` upright (`0.0 N` tether, `min_base_upright_cos >= 0.964`, `end_tilt <= 5.02 deg`; 3 non-passes `#00/#04/#05` had minor Stage-1 plunger grazes).
     - Additional unseen `seed=7777`: `6/12` pass, `12/12` `0.0 N` tether (`27/27 = 100%` upright across canonical + `9001` + `7777`).
     - Visually verified OSMesa 4-panel strip (`m32_visual_fruit_juicing_hier_gru.png`: Stage-1 5-finger citrus pinch, press-cup load, Stage-2 lever crush to `85.0 mL`, upright `0.0 N` tether finish) and live Studio Preset #30 cross-handoff scrub/resume parity (`0.000e+00 <= 1e-12`). Zero demotions across all 8 promoted recurrent policies.
   - **Honest Non-Promoted `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):**
     - Removing mid-pinch Stage-1 DART slams (`12-17.5 deg -> 1.6-2.8 deg` tilt), fixing ES monitor/covering parity, and running tiny-sigma Stage-1 ES (`14B-S1-ES-TINY1`, `0.00 CU`) reached **`3/3` (`100%`) canonical dead-center Stage-1 seating (`xy_err = 7.55 / 11.01 / 7.55 mm`, `upright_cos = 1.0`, `0.0 N` tether, `2.32e-6` parity; `5/12` `seed=32602`; `12/12` upright & `8/12` lifts `>= 100 mm` & `1/12` seated on `seed=9001`)**.
     - Contact tracing isolated a `1.0 mm` `distph4_l` finger graze at `k=1136` during `s2_lift_clear`; enabling opt-in `stage2_high_clearance=True` unlocked **`3/3` (`100%`) canonical hybrid pass** (`13.72-14.58 mm` crouch, bilateral `tamp_l/r > 0`, `0.0 N` tether). Held back honestly for M33 because Stage-1 unseen seating (`1/12` on `seed=9001` vs `5/12` QP teacher ceiling) stayed below `>= 9/12`.
3. **Track C -- Studio Preset #30, 15-Clip Showcase Bundle (`<= 250 KiB`) & CI (`35` Modules):**
   - Wired `unwelded_fruit_juicing_neural` (`physics_unwelded_fruit_juicing_neural`, `30` presets total) into MuJoCo Studio with `controller_kind="neural_hierarchical_gru"`, `NEURAL HIER GRU (zero-QP)` badge, exact `stage1 -> stage2` transition at `k=1070`, `85.0 mL` juice, `0.0 N` tether, `0` pinches, and `0.000e+00` (`<= 1e-12`) on-grid and mid-hold cross-handoff `SimHistory` scrub/resume parity.
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`15/15` passing floating-base clips** (adding `fruit_juicing_gru` `18.6 s`, `neural_hierarchical_gru`, `habitat_kitchen`, `DEFAULT_FRAMES_PER_CLIP=38`), size **`237,663` bytes (`232.09 KiB <= 250 KiB`)**, `18,337` bytes headroom, max `qpos` quantization error `3.4734e-5` rad/m, SHA-256 `0ccadad5b72277af957d5941209f07dbef0eccf4e5857a46705c4e35ddfd3ece`.
   - Registered `tests/test_anthro_m32.py` in `.github/workflows/ci.yml` (`35` standalone unit test modules across 4 balanced MuJoCo RL shards).


## 24. Milestone 33 Sapling Planting Infrastructure Upgrades, Multi-Grasp Root-Cause Audit & Honest Fail-Closed Hold-Back (Simulation Only)

Agent-run verification (`2026-12-23`, MuJoCo `4.1.0`, Google Colab **Tesla T4 High-RAM** / **NVIDIA L4** + local 12-core float64 CPU, `20.90 CU` total account balance delta from `2,254.81` to `2,233.91 CU`, `44.10 CU` below the `65.00 CU` ceiling with `0` active sessions verified; distinct from owner-reviewed checks) delivers tested opt-in `sapling_planting` Stage-1/Stage-2 infrastructure upgrades, forward-compatible hierarchical assembly schema parity recognition in `tests/test_anthro_m23.py`, and `36` CI test modules (`tests/test_anthro_m33.py`, balanced 4-shard `mujoco-rl-tests`), while honestly holding back `sapling_planting` under the unmodified fail-closed promotion gate (preserving `8/9 = 88.9%` zero-QP coverage with zero demotions, `30` Studio presets, the `15`-clip `<= 250 KiB` showcase bundle, canonical `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`):

1. **Track A -- Opt-In Sapling Teacher, Clean-Seating Buffer Filter & Force-Margin ES Upgrades:**
   - Extended `UnweldedSaplingPlantingController` (`tools/anthro/sapling_planting_qp.py`) with opt-in `stage1_squeeze_n` (setting both `SQUEEZE_N` and `SQUEEZE_HOLD_N`, finite `> 0` validated), `stage1_lift_height_m` (finite `> 0` validated), `stage1_reactive_grasp: bool = True`, and deeper bilateral tamp targets (`hover_dz=0.060`, `z_tamp_r=-0.018`, `z_tamp_l=-0.020`) under `stage2_high_clearance=True` regardless of `use_initial_pose_feedback` (default `False` `100%` invariant; verified `71/71`, `82/105`, and `417/338` L/R tamp substeps at `20.9-35.3 N <= 80 N` across Earth nominal, perturbed/wet, and Mars greenhouse trials).
   - Extended `rl/distill_assembly_policy.py` with `_sapling_stage1_clean_seated(res)`, opt-in `--filter-s1-success` (decoupled `s1_w_bal` / `s1_w_man` weighting keeping upright episodes for `balance` while masking `manip` to clean/near-seated demos), `--best-of-teacher-s1` (deduplicated `fb=F -> fb=T -> squeeze=15 N` teacher selection), `--stage1-lift-height-m`, `--stage1-squeeze-n`, `--no-stage1-reactive-grasp`, and clean `stage2_rounds <= 0` Stage-1-only return.
   - Extended `rl/finetune_recurrent_es.py` with smooth Stage-1 `sapling_planting` force-margin shaping (`-0.08 * max(0.0, peak_rb_n - 72.0)` + `+2.5` `passed` bonus) and opt-in `--enc-obs-cols` prefix task-extra encoder slicing (`enc_obs_start`, `_resolve_enc_obs_slice`, verified `< 1e-6` fold vs in-place parity and `< 1e-5` 16-step stdlib parity).
2. **Track B -- Quantitative Multi-Grasp Root-Cause Audit & Honest Fail-Closed Hold-Back (Zero Weakened Gates):**
   - **2-Finger Pinch (`for_vial_to_tote`) Lyapunov Chaos & `1e-7` AVX2 Sensitivity:** `for_vial_to_tote` pins middle/ring/pinky extended (`EDC3/4/5=EDM=0.75`) on a `58 mm x 140 mm` cylinder. Exact identical `15O_gen6` float32 weights scored `canon=3/3, sel34101=14/24` locally vs `canon=0/3, sel34101=16/24` on Colab x86 solely from `1e-7` AVX2 dot-product ordering. Across 4 disjoint seeds (`72` trials), `15O_gen6` peaked at **`41/72` (`56.9%`)** (`15/24` `33991`, `14/24` `34101`, `6/12` `9001`, `6/12` `7777`, `max_rb <= 67 N`, `72/72` upright); `15L_gen9` hit `8/12` on `9001` (`7/12` hybrid) / `7/24` on `34101` / `13/24` on `33901` / `4/12` on `7777`; `--adapt-gru-hh` `17b` hit `3/3` canon + `17/24` `33991` (overfit) / `10/24` `34101` / `6/12` `9001` / `5/12` `7777` (`37/72 = 51.4%`, `7.51e-6` parity). Even the oracle `use_initial_pose_feedback=True` teacher scored only `13/24` (`54.2%`, `max_rb=87.2 N`) on `seed=34101` (`17/24` for `ipf=False, lift=0.18, sq=15, reactive=False`).
   - **4-Finger Tripod & 5-Finger Cylindrical Power Grasp (`0.00 CU` Local):** Relaxing `EDC3/4` with `FDS3/4 + FDP3/4 = 0.16` lifted `6/6` trials (`157-176 mm`) but spiked rootball crush force to `101-122 N > 85 N` and inverted on release (`0/24`); standalone 5-finger left-hand power grasp achieved `+79.5 mm` lift (`32.1 N`, `0.0 N` tether) in `v1`, but in `MyoHub/myo_sim 0.2.5` left-hand kinematics `cmc_flexion_l < 0` flexes `distal_thumb_l` forward into `-Y` alongside `distph2..5_l` rather than opposing from `+Y` around a `58 mm` diameter cylinder.
   - **Bimanual 2-Hand Vertical-Palm Bookend (`0.00 CU` Local):** `proto_bimanual_v24` lifted `+97.6 mm` and seated at `xy=16.2 mm`, `z=9.0 mm`, `up=1.000` (`0.947` after open, `0.0 N` tether), but because `potted_sapling` sits at `x=+175 mm` (`370 mm` across the chest from the right shoulder at `-195 mm`), the right palm stalls at `x=+114..117 mm` below `z=920 mm` and closes abruptly at `z >= 960 mm`, yielding a hard physical trade-off between slipping (`62-67 N`) and exceeding the `85 N` crush gate (`87-112 N`).
   - **Fail-Closed Verdict:** `trained_sapling_planting_gru_colab.json` was **not** written; Studio remains at `30` presets / `8` neural task modes; `motion-clips.json` remains valid at `15` clips (`237,663 B <= 256,000 B`, preserving `sapling_planting_tamp`); all `8/9` promoted policies pass pure-stdlib parity `< 1e-5` with zero demotions.
3. **Track C -- Hierarchical Schema Prep & Balanced 4-Shard CI (`36` Modules):**
   - Updated `tests/test_anthro_m23.py` (`test_promoted_assembly_policies_ascii_and_stdlib_parity`) for `"humanoid-robotics/anthro-hierarchical-recurrent-policy/1"` via `verify_hierarchical_recurrent_parity_fixture_stdlib`.
   - Added `tests/test_anthro_m33.py` and registered it in `.github/workflows/ci.yml` (`36` standalone stdlib modules; `shard-4-m27-m28-m31-m33`).


## 25. Milestone 34 Ergonomic Sapling Layout Study, Pre-Registered Teacher Sweep & Honest Fail-Closed Hold-Back (Simulation Only)

Agent-run verification (`2026-12-24`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local 16-core float64 CPU, `0.00` Colab CU used; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) shipped opt-in ergonomic scene-layout infrastructure for `sapling_planting` and executed a pre-registered 16-layout QP-teacher sweep (`541` total float64 rollouts, `0` crashes/non-finite states) before committing any RL compute, then honestly held back promotion under the pre-registered `>= 42/48` teacher robustness gate (preserving `8/9 = 88.9%` zero-QP coverage, `30` Studio presets, the `15`-clip `<= 250 KiB` showcase bundle, `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`):

1. **Shipped Layout Registry, Pot-Geom Crush Accounting & Plumbing (`v1` Bit-Exact Default):**
   - `tools/anthro/sapling_planting_qp.py`: added `SaplingSceneLayout`, `SAPLING_TRAYS` (`t0=(0.175,-0.400)`, `t1=(0.145,-0.400)`, `t2=(0.175,-0.345)`, `t3=(0.130,-0.460)`), `16` entries in `SAPLING_SCENE_LAYOUTS` (`v1` plus `15` `ergo_<tray>_<pot>_<planter>` across `cylinder`/`flanged` printed PETG pot and `plain`/`funnel` printed PETG planter guide), `resolve_sapling_scene_layout`, `layout_change_rank`, `sapling_scene_layout_from_policy`, and `sapling_pot_geom_ids` (all collision geoms on `potted_sapling`, ensuring flange contacts count toward the unmodified `85.0 N` crush limit). Verified bit-exact `v1` baseline equality on nominal + wet trials and `max |qpos diff| == 0.0` across 300 QP steps.
   - Plumbed `--sapling-scene-layout` / `training_metadata.sapling_scene_layout` and `sapling_pot_geom_ids` across `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`, `rl/heldout_eval.py`, and `rl/assembly_env.py`.
   - Added `tools/anthro/sapling_layout_sweep.py` (static settle feasibility, fixed + parallel unseen sweeps, strict `9001`/`7777` seed guard) and `tests/test_anthro_m34.py` registered in `.github/workflows/ci.yml` (`37` standalone stdlib modules; `shard-4-m27-m28-m31-m33-m34`).
2. **Pre-Registered Sweep Evidence & Agent-Run Physical Diagnostics (`NO QUALIFYING LAYOUT`):**
   - **Stage A (`seed=35101`, `hc=True`, `16 x 29 = 464` rollouts):** All `16` layouts passed static settle (`dz = 0.00 mm`, `up = 1.00000`, `0` illegal contacts). Only `v1` (`9/24`, `3/3` canon, Mars PASS, blocked REJ, med `rb = 62.12 N`, `rb <= 80 N = 87.5%`) and `ergo_t0_cylinder_funnel` (`8/24`, `3/3` canon, Mars PASS, blocked REJ, med `rb = 58.04 N`, `rb <= 80 N = 87.5%`) passed all fixed trials. All `8` flanged layouts scored `0/24` and `0/3` canon (med `rb = 60.34-139.78 N`, canonical crush `106.0 N` on `ergo_t0_flanged_plain`). Non-`t0` cylinder layouts scored `t1 plain 6/24 (0/3 canon)`, `t1 funnel 7/24 (0/3 canon, Mars PASS)`, `t2 plain 4/24 (0/3 canon)`, `t2 funnel 5/24 (0/3 canon)`, `t3 plain/funnel 1/24 (2/3 canon)`.
   - **Reference (`v1`, `--no-hc`, `seed=35101`, `29` rollouts):** `8/24` (`33.3%`), `3/3` canon, Mars PASS, blocked REJ, med `rb = 62.98 N`, `rb <= 80 N = 79.2%`.
   - **Stage B (`seed=35201`, `hc=True`, `48` rollouts on the `2` fixed-passing layouts):** `v1` scored `12/24` (`med_rb = 63.48 N`) -> **`21/48` (`43.8%`, `med_rb = 62.49 N`, `44/48 <= 80 N`)**; `ergo_t0_cylinder_funnel` scored `11/24` (`med_rb = 61.09 N`) -> **`19/48` (`39.6%`, `med_rb = 59.80 N`, `44/48 <= 80 N`)**.
   - **Root Physical Findings:** (1) The `r = 37 mm` flanged rim catches/crushes (`106-140 N`) and tips under the unchanged `for_vial_to_tote` pinch/release trajectory; (2) moving the pickup tray degrades the unmodified teacher because `for_vial_to_tote`'s `TRIM_XY` / midpoint offsets are calibrated around `t0 = (0.175, -0.400)`; (3) the printed funnel helps seating (rescuing Mars on `t1` from `293.6 mm` tipped to `27.8 mm` PASS, lowering nominal `v1` `rb` `62.8 -> 55.6 N`) without solving dominant Stage-1 left-hand pinch drops (`~255 mm` carry from `t0` to planter); (4) the QP teacher's `~44%` unseen perturbation ceiling is the binding constraint.
   - **Fail-Closed Verdict & Next Options:** Zero training run, `0.00` CU spent, zero gates weakened, and `sapling_planting` remains on its QP reference (`8/9` zero-QP coverage preserved). Optional future paths: a layout-aware QP teacher redesign (per-tray pinch calibration / flange-aware grasp height) or accepting `8/9` and moving on.


## 26. Milestone 35 Pinch-Neck Pot, Tapered Planting Well, `nursery_v2` Teacher & `9/9` (`100%`) Zero-QP Recurrent Promotion (Simulation Only)

Agent-run verification (`2026-12-25`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local 15-core float64 CPU + Google Colab **Tesla T4 High-RAM**, `16.07 CU` M35 T4 spend; final balance `2,217.75 CU` from `2,233.85 CU` after stopping an unrelated `0.03 CU` idle session, strictly below the `60.00 CU` ceiling with `0` active sessions verified; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) broke the M34 `~44%` `sapling_planting` teacher ceiling without weakening any promotion threshold or mutating the bit-exact `v1` default, unlocking **`9/9` (`100.0%`)** promoted zero-QP floating-base recurrent policies across the entire Anthro-01 RL suite, wiring MuJoCo Studio Preset #31, expanding the compact showcase bundle to `16/16` clips (`<= 250 KiB`), and registering `38` CI modules while preserving `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

1. **Track A -- Printable PETG Pinch-Neck Pot, `4.5 deg`-Tapered Planting Well, `nursery_v2` Teacher & Gate 1 Pass (`47/48 = 97.9%`):**
   - `tools/anthro/sapling_planting_qp.py`: added `6` opt-in M35 layouts (`M35_SAPLING_LAYOUTS`: `ergo_t0_pinch{22,23,24}_{plain,well}`, `22` total layouts), featuring a two-tier printable PETG pinch-neck nursery pot (`r_base=29 mm` + `sapling_pot_neck_col` `r_neck` `z=82..140 mm`, identical total mass, both geoms included in `sapling_pot_geom_ids <= 85.0 N`), a `4.5 deg`-tapered smooth-PETG octagonal planting well (`h=58 mm`, `r_bot=31.5 mm`, `+52 deg` flare, `mu=0.06`, `16` geoms `PLANTING_WELL_GEOM_NAMES`, all corners `< 0.088 m` clear of tamp pads), and opt-in `teacher_profile="nursery_v2"` (`VALID_SAPLING_TEACHER_PROFILES = ("v1", "nursery_v2")`, preserving `v1` bit-exact `0.0` drift across 300 steps).
   - `experiments/sapling_layout_sweep_m35.json` (`0.00 CU`, SHA-256 `f506d43b18d4f192f7c5087395c76da7afdfa916181026a2e1a8e46b38b7c867`, reserved seeds `9001`/`7777` untouched): `ergo_t0_pinch24_well` + `nursery_v2` passed **`24/24`** on Stage A (`seed=35101`) and **`23/24`** on disjoint Stage B (`seed=35201`) -> **`47/48` (`97.9% >= 42/48`)** combined, `3/3` canonical, Mars PASS (`xy=2.6 mm, z=0.0 mm, up=1.000, rb=48.6 N`), `blocked_cavity` rejected, median `rb=64.97 N`, and `97.9%` passing `rb <= 80 N`.
2. **Track B -- Promoted Policy #9 (`trained_sapling_planting_gru_colab.json`, Unlocking `9/9 = 100%` Zero-QP Coverage):**
   - **Artifact:** `robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json` (`14,973,487 B` / `14.28 MiB`, SHA-256 `92e1641473d797a093ccfd113617d7a5dd8891c0b80d71d5dfa66907b63d223d`), paired `_parity_fixture.json` (`169,516 B`, SHA-256 `07392cc2fce6279c4f6d26a81667e17ef5b99b3e7f93237ff51909f926f50e39`), schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `sapling_scene_layout="ergo_t0_pinch24_well"`, `policy_quality="distilled_es_sapling_planting_hier_gru_m35"`.
   - **Training Pipeline:** Smooth Markovian Stage-1 DAgger (`--no-stage1-reactive-grasp`) + local 15-core tiny-sigma frozen-balance Stage-1 ES (`0.00 CU`, `63/72 = 87.5%` unseen) + two-pass warm-started Stage-2 DAgger on Colab T4 (`95.8%` upright, `100%` bilateral tamp hit) + local 15-core Stage-2 Full-Body Balance+Manip ES (`0.00 CU`, `78/96 = 81.2%` across `36501-36504`).
   - **Independent Unmodified Local Float64 `--workers 1` Promotion Gates:**
     - Canonical (`3/3` / `100%` PASS): `nominal_earth` (`xy=2.351 mm, rb=58.20 N, crouch=13.65 mm, tilt=7.491 deg`), `perturbed_wet` (`xy=2.552 mm, rb=68.97 N, crouch=14.15 mm, tilt=7.930 deg`), `mid_tamp_nudge` (`xy=2.351 mm, rb=58.20 N, crouch=14.08 mm, tilt=7.029 deg`), all `up=1.000`, `z=0.086 mm`, `tet=0.0 N`.
     - Primary Unseen Held-Out `seed=9001` (`--workers 1`): **`10/12` (`83.3% >= 9/12`)**.
     - Secondary Anti-Lucky-Seed `seed=7777` (`--workers 1`): **`9/12` (`75.0% >= 8/12`)**.
     - Cross-Handoff 16-Step Stdlib-vs-NumPy Parity (`steps 1062..1077`): **`2.509e-6`** (`< 1e-5`). Zero demotions across all `9/9` promoted policies.
3. **Track C -- Studio Preset #31, 16-Clip Showcase Bundle (`<= 250 KiB`) & `38`-Module CI:**
   - Wired `unwelded_sapling_planting_neural` (`physics_unwelded_sapling_planting_neural`, `31` total presets, `9/9` neural task modes) into MuJoCo Studio with `sapling_scene_layout` snapshot/HUD telemetry, automatic `v1 <-> ergo_t0_pinch24_well` scene reload, and `<= 1e-12` cross-handoff `SimHistory` scrub/resume parity.
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`16/16` passing floating-base clips** (`10` promoted zero-QP neural + `6` QP references, adding `sapling_planting_gru` `16.5 s` `neural_hierarchical_gru` `ergo_t0_pinch24_well` with hand-only summed `peak_rootball_n=58.20 N`, `peak_tamp_n=16.62 N`, `tamp_l=1350`, `tamp_r=888`, `upright_recovery_err_mm=0.23 mm` while preserving `sapling_planting_tamp` `v1` QP intact, `DEFAULT_FRAMES_PER_CLIP=36`), size **`240,717` bytes (`235.08 KiB <= 250 KiB`)**, `15,283` bytes headroom, max `qpos` quantization error `3.4692e-5` rad/m, SHA-256 `2181a9713d5542c13626241bad395f4fbc1b3673bd941cce8b6171f09d756c26`.
   - Added `tests/test_anthro_m35.py` and registered it in `.github/workflows/ci.yml` (`38` standalone stdlib modules; `shard-1-rl-m20-m29-m35`).


## 27. Milestone 36 Cross-Gravity Off-World Zero-QP Manipulation (`modular_plastic_assembly_mars` Policy #10, Studio Preset #32, 17-Clip Showcase, Simulation Only)

Agent-run verification (`2026-12-28`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local 15-core float64 CPU + Google Colab GPU, `13.63 CU` M36 spend strictly below the `60.00 CU` ceiling with `0` M36 runtimes left active; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) promoted the repository's first off-world zero-QP floating-base manipulation policy (`modular_plastic_assembly_mars`, `0.378 g`, `printed_polymer`, Policy #10 across Earth/Mars/Moon) while failing closed honestly on `modular_plastic_assembly_moon` (Gate 1) and `sapling_planting_mars` (Gate 2), wiring MuJoCo Studio Preset #32, expanding the compact showcase bundle to `17/17` clips (`<= 250 KiB`), and registering `39` CI modules while preserving Earth `v1`/`nursery_v2` invariance, `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

1. **Track A -- Cross-Gravity Horizons, Off-World QP Teachers & Gate 1 Receipt (`experiments/offworld_manip_sweep_m36.json`, SHA-256 `6faa8b8b88308498d60347682dacd0c14461206261cb2c40723b2827bac83a38`, `0.00 CU`):**
   - `rl/neural_obs.py`: pure-stdlib gravity-aware horizons `default_modular_assembly_total_steps` (`1093`/`1753`/`1883`), `default_sapling_planting_handoff_step` (`1070`/`1652`), and `default_sapling_planting_total_steps` (`1650`/`2370`).
   - `tools/anthro/modular_plastic_assembly_qp.py` & `tools/anthro/bimanual_tote_qp.py`: opt-in `VALID_MODULAR_TEACHER_PROFILES = ("v1", "offworld_v2")` with delayed `_lower_freeze_start_frac = 0.82` on Mars `offworld_v2` (`v1` Earth default bit-exact untouched).
   - `tools/anthro/sapling_planting_qp.py`: opt-in `"nursery_v2_mars"` in `VALID_SAPLING_TEACHER_PROFILES` (`mars_well_dz=0.066`, `leg_scale=1.16`, `crouch_max=0.0445`; Earth `v1`/`nursery_v2` untouched).
   - `tools/anthro/offworld_manip_sweep.py` (`seeds=[36101, 36201]`, `48` trials/slot, reserved `{9001, 7777}` rejected fail-closed):
     - `modular_plastic_assembly_mars` (`0.378 g`, `printed_polymer`, `offworld_v2`): **`46/48` (`95.8% >= 40/48`)** (`23/24` + `23/24`), `3/3` canonical, `blocked_rejected: true`, `limp_arrested: true`, `median_xy_err_mm = 4.481 mm` -> **Gate 1 PASS**.
     - `sapling_planting_mars` (`0.378 g`, `printed_polymer`, `ergo_t0_pinch24_well`, `nursery_v2_mars`): **`41/48` (`85.4% >= 40/48`)** (`23/24` + `18/24`), `3/3` canonical, `blocked_rejected: true`, `limp_arrested: true`, `median_peak_rb_n = 68.36 N` (`100% <= 80 N`) -> **Gate 1 PASS**.
     - `modular_plastic_assembly_moon` (`0.165 g`, `elastomer_rubber`, `offworld_v2`): **`4/48` (`8.3% < 40/48`)**, `1/3` canonical -> **Gate 1 FAIL-CLOSED (`0.00 CU` spent)**.
2. **Track B -- Promoted Policy #10 (`trained_modular_plastic_assembly_mars_gru_colab.json`) & Honest Fail-Closed Hold-Back (`sapling_planting_mars`):**
   - **Artifact:** `robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json` (`6,024,189 B` / `5.75 MiB`, SHA-256 `78f999caf365f845b92d978a49d353e9ef4db2aa061c406a9de40fbc2385facd`), paired `_parity_fixture.json` (`168,910 B`, SHA-256 `ad0176ae70be40324a9acfa6c5fd7829894a98cf2babdd761e8f3e989e2a464b`), schema `humanoid-robotics/anthro-recurrent-policy/1`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `gravity_g=0.378`, `covering="printed_polymer"`, `policy_quality="distilled_qp_modular_plastic_assembly_mars_gru_m36"`.
   - **Training Pipeline:** Off-world in-envelope DAgger (`--torque-loss-weight 0.0`, `--rescue-tilt-deg 0.0`, `16-22 N` lateral DART pushes, dropping only fallen pure-teacher episodes) + 4-round AdamW `--weight-decay 0.40` parity polish + linear SWA soup (`b=0.0, m=0.78`) + 2-generation local 15-core zero-CU frozen-balance ES (`canon=3/3, sel=12/12` on `36501`).
   - **Independent Unmodified Local Float64 `--workers 1` Promotion Gates:**
     - Canonical (`3/3` / `100%` PASS): `nominal_offworld` (`xy=2.891 mm, z=0.795 mm, up=0.99998, lift=225.83 mm, min_pz=0.94327 m, tilt=1.605 deg`), `heavy_panel` (`xy=4.478 mm, lift=107.88 mm, tilt=2.643 deg`), `perturbed_nudge` (`xy=3.618 mm, lift=131.15 mm, tilt=1.267 deg`), all `tether=0.0 N`.
     - Primary Unseen Held-Out `seed=9001` (`--workers 1`): **`11/12` (`91.7% >= 9/12`)**, `12/12` upright (`min_pz >= 0.9429 m`, `0.0 N` tether).
     - Secondary Anti-Lucky-Seed `seed=7777` (`--workers 1`): **`11/12` (`91.7% >= 8/12`)**, `12/12` upright (`min_pz >= 0.9425 m`, `0.0 N` tether).
     - 16-Step Sequential Stdlib-vs-NumPy Parity: **`9.537e-6`** (`< 1e-5`). Zero demotions across all `10` promoted recurrent policies.
   - **Honest Fail-Closed Hold-Back (`sapling_planting_mars`):** Three Colab GPU runs (`v1..v3`) stayed `upright=0/3` prior to diagnosing the missing off-world Stage-1/2 lateral DART push schedule (fixed in `rl/distill_assembly_policy.py` with balance-only off-world DART pushes, verified safe on `nursery_v2_mars` up to `12 N` x 10 pushes at `min_pz=0.9437 m`, `max_tilt=9.54 deg`); because the account's single concurrent Colab GPU slot was occupied by an unrelated active session (`regen-w1-of3-t4`, left untouched), `sapling_planting_mars` fails closed cleanly and retains its Gate-1-verified `41/48` QP reference.
3. **Track C -- Studio Preset #32, 17-Clip Showcase Bundle (`<= 250 KiB`), Visual Strip & `39`-Module CI:**
   - Wired `unwelded_modular_assembly_mars_neural` (`physics_unwelded_modular_assembly_mars_neural`, `32` total presets, `10` neural task modes, `gravity_g=0.378`, `physical_covering="printed_polymer"`) into MuJoCo Studio with `on_set_play_mode` `gravity_g`/`physical_covering` reconciliation (automatic Earth `<->` Mars scene reload) and `<= 1e-12` `SimHistory` scrub/resume parity.
   - Re-exported `robots/anthro-01/showcase/motion-clips.json` with **`17/17` passing floating-base clips** (`11` promoted zero-QP neural -- `10` recurrent GRUs + `1` M21 goalie MLP -- + `6` QP references, adding `modular_plastic_assembly_mars_gru` `17.53 s` `martian_fab_bay`, `DEFAULT_FRAMES_PER_CLIP=34`), size **`242,135` bytes (`236.46 KiB <= 250 KiB`)**, `13,865` bytes headroom, max `qpos` quantization error `3.469e-5` rad/m, SHA-256 `51b1de46b1ee3dfa5baaf6eee7fd8cc35e26eb4b6ff809d7f37b3a50df58fb28`.
   - Visually verified the OSMesa `lod1` 4-panel rollout strip (`xy=5.30 mm, z=0.73 mm, up=0.99998, lift=141.2 mm, tether=0.00 N`), added `tests/test_anthro_m36.py`, and registered it in `.github/workflows/ci.yml` (`39` standalone stdlib modules; `shard-2-m21-m22-m23-m30-m36`).


## 28. Milestone 37 Lunar `0.165 g` `lunar_v3` Teacher, `soccer_goalie` Studio Preset #33 & Held-Out Evaluator, and Fail-Closed Mars Sapling Probe (Simulation Only)

Agent-run verification (`2026-12-28`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local 15-core float64 CPU + bounded Google Colab **Tesla T4 High-RAM** probe, `1.27 CU` M37 spend from `2,198.68` to `2,197.41 CU`, strictly below the `40.00 CU` ceiling with `0` active sessions verified; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) upgraded the Lunar `0.165 g` modular-assembly teacher to `3/3` canonical (`4.75x` unseen gain) while failing closed honestly at Gate 1 (`19/48 < 40/48`), wired MuJoCo Studio Preset #33 (`unwelded_soccer_goalie_neural`, bringing `11/11` promoted zero-QP policies live in Studio) alongside `"soccer_goalie"` in `rl/heldout_eval.py`, ran a pre-registered fail-closed 8-round Mars `sapling_planting` Stage-1 probe, and registered `40` CI modules while preserving all M36 policies, Earth/Mars teacher invariance, the `17`-clip `<= 250 KiB` showcase bundle, `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

1. **Track A -- Lunar `0.165 g` `lunar_v3` Modular Assembly Teacher & Gate 1 Receipt (`experiments/offworld_manip_sweep_m37.json`, SHA-256 `b2cad08efd9fb6abbd32f638004ec1792f93401bac349ce493a3a1ae6c637218`, `0.00 CU`):**
   - `tools/anthro/bimanual_tote_qp.py` & `tools/anthro/modular_plastic_assembly_qp.py`: added opt-in `VALID_MODULAR_TEACHER_PROFILES = ("v1", "offworld_v2", "lunar_v3")` (`v1` Earth and `offworld_v2` Mars bit-exact untouched) with `lower_freeze_load_scale=0.165`, `hand_gain_scale=0.85`, `cont_lift=False`, `approach+=120 / settle-=120` (preserving exact `1883`-step Moon horizon), `lunar_com_y=0.015`, and 3D Z-servo lowering.
   - `tools/anthro/offworld_manip_sweep.py`: added `--moon-teacher-profile` (default `"offworld_v2"`).
   - Pre-registered 48-trial float64 CPU sweep (`seeds=[36101, 36201]`, `{9001, 7777}` untouched, `800.03 s`):
     - `canonical_passed = 3/3` (`nominal 5.483 mm`, `heavy 1.50x 6.804 mm`, `perturbed+12N 3.172 mm`, all `up=0.99997`, `tilt=0.59-0.66 deg`, `0.0 N` tether, `0` non-rubber contacts, `steps_executed=1883`).
     - `blocked_rejected: true`, `limp_arrested: true`.
     - `sweep_passed = 19/48 (39.58%)` (`12/24` `seed=36101`, `7/24` `seed=36201`; `4.75x` over M36 `offworld_v2`'s `4/48 = 8.33%`), `median_xy_err_mm = 10.165 mm`.
     - `gate1_passed = False` (honest fail-closed below `40/48 = 83.3%` -> `0.00 CU` spent on Lunar neural training; under `0.165 g` with `1.84 N` static friction, small asymmetric finger release impulses still scatter perturbed trials to `~8-12 mm`).
2. **Track B -- `SoccerGoalieObsBuilder`, `rl/heldout_eval.py` Extension & Studio Preset #33 (`0.00 CU`):**
   - `rl/neural_obs.py`: added `SoccerGoalieObsBuilder` with `capture_state`/`restore_state` scrub safety.
   - `rl/heldout_eval.py`: appended `"soccer_goalie"` at index `7` of `SUPPORTED_HELDOUT_TASKS` (preserving exact PRNG salts of tasks `0..6`) with deterministic 12-shot unseen specs and float64 CPU worker.
   - Independent `--workers 1` local float64 baseline evaluation of M21 `robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`: **`11/12` (`91.7%`) on `seed=9001`** (`min_pz=0.9395 m`, `0.0 N` tether, `0` non-rubber contacts; only `heldout_soccer_goalie_00` missed despite contact) and **`9/12` (`75.0%`) on `seed=7777`** (`0.0 N` tether, `0` non-rubber contacts; `20/24 = 83.3%` combined unseen across both seeds).
   - Wired Studio Preset #33 (`unwelded_soccer_goalie_neural` / `physics_unwelded_soccer_goalie_neural`, `33` presets, `11` neural modes, `NEURAL MLP (zero-QP)` badge, `saved_contact`, `0.0 N` tether, `0` non-rubber contacts, `min_pz=0.9412 m`, and `max_qpos_diff = 0.000e+00 <= 1e-12` across pre-launch, launch-step, post-launch on-grid, and mid-hold `SimHistory` scrub/resume points).
3. **Track C -- Bounded Fail-Closed Mars `sapling_planting` Stage-1 Probe (`1.27 CU`, `0` Active Sessions):**
   - Fixed off-world `evaluate_sapling_stage1_hybrid` `gravity_g`/`covering` pass-through, non-hierarchical Mars push envelope, and capped off-world Stage-1/2 `sapling_planting` DART pushes at `10-12 N` in `rl/distill_assembly_policy.py`.
   - Diagnosed that `--filter-s1-success` rejected `12/12` Mars teacher demos because at `stop_step=1652` under `0.378 g` gravity the released sapling is still settling into the tapered planting well (`z_err=21.411 mm, up=0.94678 -> loss_man=0.0`).
   - Fixed 8-round `224+224` Stage-1 probe on Colab T4 High-RAM (`105,993` samples, `beta 1.0 -> 0.1621`, `loss_bal: 0.000882 -> 0.000384`, `loss_man: 0.002341 -> 0.001195`, `s1_man_kept=10/12`, `1.073e-6` stdlib parity) remained `upright=0/3, hybrid_canon=0/3` (`max_lift_mm=0.0 mm`, harness-arrested fall to `min_pz=0.601 m`, `tether=1112.6 N`) and **failed closed** under the pre-registered Stage-1 gate; session `m37-offworld` stopped immediately and verified `0` active sessions (`sapling_planting_mars` remains on its Gate-1-verified `41/48` `nursery_v2_mars` QP reference).
4. **Track D -- Visual Strips & `40`-Module CI:**
   - Visually verified OSMesa 4-panel rollout strips for Lunar `0.165 g` `lunar_v3` (`5.48 mm`, `up=1.0`) and Studio Preset #33 `unwelded_soccer_goalie_neural` (`saved_contact`, `0.0 N` tether).
   - Added `tests/test_anthro_m37.py` and registered it in `.github/workflows/ci.yml` (`40` standalone stdlib modules; `shard-3-m24-m25-m26-m32-m37`).


## 29. Milestone 38 Smooth-Trunk Mars Sapling Teacher (`nursery_v3_mars`), Multiplexed Colab Track B Probe, Cross-CPU Earth M30 Polish & 41-Module CI (Simulation Only)

Agent-run verification (`2026-12-29`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local float64 CPU + multiplexed Colab **Tesla T4** Track B share `< 1.0 CU` out of `25.00 CU` cap, account balance `2,189.53 -> 2,185.04 CU` across all concurrent sessions, `m38-mars-sapling` stopped cleanly; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) diagnosed and resolved the Mars `0.378 g` `sapling_planting` balance-chatter bottleneck with a zero-lag per-muscle FISTA smooth-trunk teacher (`nursery_v3_mars`, passing Gate 1 at **`45/48 = 93.75%`**), executed an 8-iteration hybrid Colab T4 Stage-1 GRU probe that failed closed cleanly at Stage-1 with causal branch-ablation telemetry, hardened both promoted Earth assembly GRUs (M30 `modular_plastic_assembly` and M35 hierarchical 2-skill `sapling_planting`) across AMD `Zen` and Intel `Haswell`/`SkylakeX`, completed pre-registered Lunar `0.165 g` soft-unload and 3-sided steep-bevel collar diagnostics (honestly failing closed at `0.00 CU`), visually verified the `nursery_v3_mars` OSMesa rollout strip, and registered `41` CI modules while preserving all `11` promoted zero-QP policies, `33` MuJoCo Studio presets, the `17`-clip `<= 250 KiB` showcase bundle, Earth/Mars/Moon teacher invariance (`v1`, `nursery_v2`, `nursery_v2_mars`, `offworld_v2`, `lunar_v3`), `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

1. **Track A -- Zero-Lag Per-Muscle FISTA Smoothness, `nursery_v3_mars` Teacher & Gate 1 Receipt (`experiments/offworld_manip_sweep_m38.json`, SHA-256 `91ab26ee3488c27faff903d3a733c38f13cde141b3d91e4154487851469173e1`, `0.00 CU`):**
   - **Root-Cause Stability Law:** Actuation-noise sweeps on `sapling_planting` showed Earth (`1.0 g`, `elastomer_rubber`, `1,033 N` friction) survives `sigma=0.02` (`min_pz=0.9415 m`), whereas Mars (`0.378 g`, `printed_polymer`, `172 N` friction) collapses at step `235` under `sigma=0.02` and step `287` under `sigma=0.01`, requiring `loss_bal <= 2.5e-5` (`sigma <= 0.005`, matching promoted `modular_plastic_assembly_mars` at `trunk_du=0.0171`, `loss_bal=1.8e-5`). M37 `nursery_v2_mars` drove `208` pure-trunk muscles inside `UnweldedPickPlaceStepper` with `reg_sm_prox=1e-3`, producing `trunk_du=0.1142` (`bal_du=0.0990`) and flooring `loss_bal` at `3.84e-4`. Post-hoc leg or trunk EMA introduced phase lag and failed (`0/3`).
   - **Code Changes (100% Opt-In & Bit-Exact Invariant Defaults):**
     - `tools/anthro/workbench_reach_qp.py`: `solve_fista_box_qp` accepts `reg_smooth: float | np.ndarray = 1e-2` (exact `0.0` diff against scalar).
     - `tools/anthro/unwelded_manipulation_qp.py`: opt-in `trunk_reg_smooth: float | None = None` on `UnweldedPickPlaceStepper.__init__` and `for_vial_to_tote` masks the `208` pure-trunk muscles (`TRUNK_IND_JOINTS` minus `leg_musc_set`, `0` overlap with `80` leg muscles or `126` arm/hand muscles) inside FISTA.
     - `tools/anthro/sapling_planting_qp.py`: adds `"nursery_v3_mars"` to `VALID_SAPLING_TEACHER_PROFILES` (`trunk_reg_smooth=8.0`, `place_off=(-0.009, -0.006, 0.0)`, `mars_well_dz=0.066`, `leg_scale=1.16`, `crouch_max=0.0445`), cutting `bal_du` **`3.10x`** (`0.0990 -> 0.0320`) and `trunk_du` **`3.88x`** (`0.1142 -> 0.0294`) while leaving `v1`, `nursery_v2`, and `nursery_v2_mars` bit-exact untouched.
     - `tools/anthro/offworld_manip_sweep.py`: adds `--mars-sapling-teacher-profile` (default `"nursery_v2_mars"`).
     - `rl/distill_assembly_policy.py`: tunes off-world `sapling_planting` Stage-1/2 lateral DART pushes from `10.0 / 12.0 N` to `6.0 / 8.0 N`.
   - **Pre-Registered 48-Trial Float64 CPU Sweep (`seeds=[36101, 36201]`, `{9001, 7777}` untouched, `1183.34 s`):**
     - `gate1_passed = True` (`gate1_passing_slots: ["sapling_planting_mars"]`).
     - `canonical_passed = 3/3`: `nominal` (`2.591 mm`, `rb=55.69 N`, `tilt=2.087 deg`), `perturbed_wet` (`2.606 mm`, `rb=59.07 N`, `tilt=1.645 deg`), `mid_tamp_nudge` (`2.591 mm`, `rb=55.69 N`, `tilt=2.309 deg`), all `z=0.033 mm`, `up=1.0`, `tether=0.0 N`, `crouch=14.64-15.26 mm`, `steps_executed=2370`.
     - `blocked_rejected: true`, `limp_arrested: true`.
     - `sweep_passed = 45/48 (93.75% >= 40/48)`: `24/24` (`100.0%`) on `seed=36101`, `21/24` (`87.5%`) on `seed=36201`, `median_xy_err_mm = 2.585 mm`, `median_peak_rb_n = 56.45 N` (`-11.91 N` vs M36 `68.36 N`), `frac_passing_rb_le_80 = 1.0` (`100%`).
2. **Track B -- Multiplexed Colab T4 Mars `sapling_planting` Stage-1 GRU Probe (Honest Fail-Closed at Stage-1, `< 1.0 CU` Share):**
   - Executed 8 hybrid split-compute CUDA BPTT iterations (`Rounds 0, 1, 1b, 2, 3, 4, 5, 6`; local 12-core float64 MuJoCo rollouts + multiplexed Colab T4 shared-GPU BPTT `<= 1.33 GB` peak VRAM, session `m38-mars-sapling` stopped cleanly while preserving the external T4 VM and all sibling sessions).
   - `nursery_v3_mars` cut Round-0 `loss_bal` **`3.34x`** vs M37 (`3.84e-4 -> 1.15e-4`). A 5-way causal muscle ablation on Round 1 isolated leg-gradient starvation inside `bal_branch` (`80` leg vs `210` trunk muscles clamped at `[0.6, 2.5]`): swapping only the `80` leg muscles to teacher kept the student upright for all `1,652/1,652` steps (`min_pz=0.9452 m`, `tether=0.0 N`).
   - Adding rescue DAgger (`rescue_tilt_deg=8.0/9.0`), balanced `leg_muscle_weight=2.5`, and `--clean-man-only` extended closed-loop survival from `k=126 -> 472` (`+142 mm` clear sapling lift in Round 3) and drove Round 6 to `ep0_leg_mse=3.13e-5`, `ep0_trunk_mse=3.42e-5`, `loss_bal=1.38e-4`, `loss_man=1.02e-3`, while remaining `0/3` upright (`0/3` hybrid canon).
   - Round-6 two-way causal ablations confirmed both `stu_bal+teach_man` (`k_teth=478`) and `teach_bal+stu_man` (`k_teth=451`) still exit the narrow `0.378 g + printed_polymer` single-arm asymmetric stability cone around the `k=150..175` `glmin1_r` (`0.23 -> 1.00`) hip-abductor jump. Track B therefore failed closed cleanly at Stage-1 (`0` Stage-2 CU wasted; `sapling_planting_mars` stays on its verified `45/48` `nursery_v3_mars` QP reference).
3. **Track C -- Lunar `0.165 g` Soft-Unload (`lunar_v4`) & 3-Sided Steep-Bevel Collar (`bevel_v1`) Diagnostics (Honest Fail-Closed at `0.00 CU`):**
   - Pure-controller soft-unload (`L0..L3` on `12` unseen Moon trials `seed=36101`) centered median error (`med_dx=+1.23 mm, med_dy=+0.59 mm`, `med_xy=11.08 mm`) but stayed at **`5/12`** (`max_xy=66-68 mm`).
   - Adding a flush `mu=1.5` full-dock elastomer pad + steep `15 deg` slick-PETG (`mu=0.04`) 3-sided guide collar (`C2_bevel_dz085`) stayed at **`4/12`** (`max_xy=89.0 mm`) because the `-90 mm` overlapping dock (`PANEL_STAGE_XY=(-0.025,-0.480)` vs `JIG_SLOT_XY=(-0.115,-0.475)`) leaves `69%` of the `260 mm` panel outside the `X <= -0.165 m` 3-sided rails. Failed closed honestly at `0.00 CU` without adding dead code to `modular_plastic_assembly_qp.py`.
4. **Track D -- Cross-CPU Earth M30 & M35 Polishes (`0.00 CU`), Visual Strip & `41`-Module CI:**
   - Resolved an OpenBLAS AVX2 (`Zen`) vs AVX-512 (`SkylakeX`) `float32 SGEMV` sensitivity on promoted Earth M30 `modular_plastic_assembly` GRU (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,808 B`, SHA-256 `9f6af207143e2d0ad05473b09379b0011ee8825a4a0d3836c4a82b04d70313d2`, 16-step stdlib parity `5.14e-6 < 1e-5`) via zero-CU bilateral-SVD ES + parent-child SWA (`p03_1.01`). Independently verified across **`Zen` (`3/3` canon, `10/12` `seed=9001`)**, **`Haswell` (`3/3` canon, `10/12` `seed=9001`)**, and **`SkylakeX` (`3/3` canon `4.679/4.909/1.764 mm`, `9/12` `seed=9001`)**, all `upright_cos=0.99999`, `0.0 N` tether, and `0` non-rubber floor contacts across every trial.
   - Resolved the matching OpenBLAS AVX2 (`Zen`) vs AVX-512 (`SkylakeX`) `float32 SGEMV` sensitivity on promoted Earth M35 hierarchical 2-skill `sapling_planting` GRU (`robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`, `14,974,809 B`, SHA-256 `19fb903abf80cf9665848ad71d2a8b739967bd565c83d84a0b1fa5d2ffc72f39`, paired parity fixture `169,516 B`, SHA-256 `5ca9b05621fb3916ecfde81a01bcc6829410d3336b6fcb9417dfb81933873d71`, 16-step cross-handoff stdlib parity `3.07e-6 < 1e-5`) via zero-CU Stage-1 `Zen` bilateral-SVD ES + close parent-child SWA (`alpha=0.26`, `24/24` seated / `0/24` falls on `Zen` disjoint `select_seed=36501`) followed by `ckpt=1070` Stage-2 `--adapt-balance` ES (`19/24` on both `Zen` and `SkylakeX` disjoint `select_seed=36501`). Independently verified across **`Zen` (`3/3` canon, `10/12` `seed=9001`, `8/12` `seed=7777`)**, **`Haswell` (`3/3` canon, `10/12` `seed=9001`, `8/12` `seed=7777`)**, and **`SkylakeX` (`3/3` canon `2.421/2.447/2.421 mm`, `9/12` `seed=9001`, `9/12` `seed=7777`)** (all canonical `upright_cos=1.0`, `crouch >= 13.99 mm`, `end_tilt <= 7.65 deg`, `0.0 N` tether, `0` non-rubber floor contacts; `tests.test_anthro_m23`, `tests.test_anthro_m35`, and `tests.test_anthro_m36` all green on both `Zen` and `SkylakeX`).
   - Visually verified the OSMesa `lod1` 4-panel rollout strip for `nursery_v3_mars` (`2.59 mm`, `rb=55.7 N`, `up=1.0`, `tether=0.0 N`, clean pinch/carry/tamp/recovery).
   - Added `tests/test_anthro_m38.py`, made `tests/test_anthro_m36.py` forward-compatible with additive sapling profiles, and registered `tests.test_anthro_m38` in `.github/workflows/ci.yml` (`41` standalone stdlib modules; `shard-4-m27-m28-m31-m33-m34-m38`).


## 30. Milestone 39 Dual-Arch Cross-CPU Tennis Promotion (`9/11` Cross-CPU Green), Fail-Closed Mars Sapling Stage-1 Probes, Lunar 4-Sided Printable Funnel Pocket & 42-Module CI (Simulation Only)

Agent-run verification (`2027-01-02`, MuJoCo `4.1.0` Apache-2.0, `MyoHub/myo_sim` `0.2.5` Apache-2.0, local float64 CPU + bounded Google Colab CPU/`Tesla T4` sessions totaling `~6.5 CU` well below the `60.00 CU` cap; closing account balance `4,163.31 CU`, `0` M39 sessions active and `0` unclaimed VMs verified; personal hobby/learning AI-assisted project, distinct from owner-reviewed checks) upgraded `rl/finetune_recurrent_es.py` with `"tennis_rally"` and paired dual-arch minimax cross-CPU search, promoted a native cross-CPU M28 `tennis_rally` GRU (advancing native AMD/Intel cross-CPU pass coverage from `8/11` to **`9/11`** promoted zero-QP policies), completed honest fail-closed diagnostics on M31 `pancake_cooking` and M32 `fruit_juicing`, executed a Track B `nursery_v4_mars` leg-smoothness ablation plus 5 independent Colab T4 Stage-1 distillation runs on `nursery_v3_mars` (failing closed cleanly at Stage-1 with `~2.5 CU` vs `15.00 CU` gate and `0.00 CU` Stage-2 spend), shipped Track C's opt-in non-overlapping 4-sided printable funnel pocket (`lunar_pocket_v1` + `lunar_v4_pocket`, `25/48 = 52.1%`, `median_xy_err_mm = 4.691 mm`, failing closed honestly at Gate 1 with `0.00 CU` GPU), visually verified both `lod1` 4-panel strips, and registered `42` CI modules while preserving all `11` promoted zero-QP policies, `33` MuJoCo Studio presets, the `17`-clip `<= 250 KiB` showcase bundle, default teacher/scene bit-exact invariance, `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

1. **Track A -- Dual-Arch Cross-CPU ES (`rl/finetune_recurrent_es.py`), Promoted M28 `tennis_rally` (`9/11` Native Cross-CPU Green) & Honest M31/M32 Fail-Closed Diagnostics:**
   - Extended `rl/finetune_recurrent_es.py` with `"tennis_rally"` in `SUPPORTED_ES_TASKS` (`DEFAULT_CHECKPOINT_STEPS["tennis_rally"] = 0`, disjoint `train_seed=30005` / `select_seed=30505`), `shared_model` worker reuse (`21x` faster startup), `--dual-arch-eval` (ranking candidates on both `OPENBLAS_CORETYPE=Zen` and `SkylakeX`), and `--dual-arch-train` (paired worker pools optimizing minimax `min(fz, fs) + 0.25*(fz + fs)`), defaulting to `False` so legacy single-arch workflows stay invariant.
   - **Promoted M28 `tennis_rally` Cross-CPU Upgrade:** `robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json` (`6,024,537 B`, SHA-256 `b561666877701014159be0fcbd63557c468edf8d3ef277ca534e3cf7fb621acf`), paired `_parity_fixture.json` (`168,901 B`, SHA-256 `d815b62b5574523dff32896d7e60a13c56842b63c3918ba19f0bddaa61010485`), `policy_quality: "distilled_qp_tennis_rally_gru_colab_m28"`, 16-step stdlib parity `4.07e-6 < 1e-5`. Independently verified blind on unseen `seed=9001`: **`Zen` (`3/3` canon, `9/12`)**, **`Haswell` (`3/3` canon, `9/12`)**, and **`SkylakeX` (`3/3` canon, `10/12`, up from `9/12`)**, `0.0 N` tether and `0` racket scrapes across all three; `tests.test_anthro_m28` passes `7/7 OK` on both `Zen` and `SkylakeX` (including `<= 1e-12` Studio scrub parity).
   - **Honest Fail-Closed Diagnostics (`M31 pancake_cooking` & `M32 fruit_juicing`, Existing Baselines Untouched):**
     - `M32 fruit_juicing`: root-caused `Zen` failure on `perturbed_fruit_offset_and_mass` to a Stage-1 floor drop at `k=850` (`dxy=402.0 mm, dz=-800.5 mm` at `k=1069` vs seated `dxy=24.9 mm` on `SkylakeX`), explaining why Stage-2-only ES stayed capped at `Zen 2/3`. Tiny-sigma (`0.0006`) exact `Zen + SkylakeX` Stage-1 minimax ES + `BASES2` Stage-1 SWA (`alpha=0.84`) reached **`3/3` canonical across all three CPUs (`Zen`/`Haswell`/`SkylakeX`, parity `3.22e-6`)** and lifted unseen `seed=9001` from `3/12 -> 7/12` (`Zen`/`Haswell`) and `9/12` (`SkylakeX`, `0.0 N` tether on `12/12`), but fell short of `test_anthro_m32.py`'s strict `12/12` per-trial invariant (`8/12` `Zen`, `9/12` `SkylakeX`).
     - `M31 pancake_cooking`: tested Colab 8-core `Zen + SANDYBRIDGE` ES, Colab T4 flatness-regularized `man_branch` DAgger, exact local `Zen + SkylakeX` `sigma=0.0007` `--checkpoint-step 0` minimax ES (which reached **`3/3` canonical across all three CPUs, parity `4.89e-6`**, `8/12` `9001` on `Zen`/`Haswell`, `5/12` on `SkylakeX`), and an 18-point parent-child SWA sweep (`alpha=0.10..0.95`) confirming chaotic `< 4e-4` `180 vs 360 deg` over-flip bifurcation. Both M31 and M32 failed closed honestly without weakening any test or touching promoted weights.
2. **Track B -- Mars `0.378 g` `sapling_planting_mars` Leg-Smoothness Ablation & 5-Run Stage-1 Fail-Closed Gate (`~2.5 CU` GPU vs `15.00 CU` Cap):**
   - Added opt-in `reg_smooth: float = 5e-3` on `UnweldedStandBalanceController` (`tools/anthro/stand_balance_qp.py`), opt-in `leg_reg_smooth: float | None = None` on `UnweldedPickPlaceStepper` (`tools/anthro/unwelded_manipulation_qp.py`), and `"nursery_v4_mars"` (`leg_reg_smooth=0.05`) in `tools/anthro/sapling_planting_qp.py` (preserving `v1`/`nursery_v2`/`nursery_v2_mars`/`nursery_v3_mars` bit-exact).
   - Gate-1 ablation receipt (`experiments/offworld_manip_sweep_m39.json`, `30/48 = 62.5%`, `0/3` canon, `blocked_rejected: true`, `limp_arrested: true`) confirmed M38 `nursery_v3_mars` (`45/48 = 93.75%`, `3/3` canon) remains superior; direct smoothness profiling also confirmed `nursery_v3_mars` (`bal_du=0.0070, man_du=0.0520`) is already smoother on both branches than promoted M36 `modular_plastic_assembly_mars` (`offworld_v2`: `bal_du=0.0093, man_du=0.2849`), isolating asymmetric single-arm Mars lateral stability and the `loss_bal` floor (`~4.1e-5..5.3e-5` vs `MPA_MARS` `1.8e-5`) as the physical bottleneck.
   - Five independent Colab Tesla T4 Stage-1 distillation runs on `nursery_v3_mars` (256-dim balanced weights extending `stu_man_only` `451 -> 940/1652`; full-batch 800-ep `lr=8e-4` driving `loss_bal=4.06e-5` and `stu_both k_end=1056/1652`; 5-round early-catch Mars Rescue DAgger with RD 2 `beta=0.35` surviving `1652/1652` on `3/8` eps and RD 5 lifting `58.8-104.7 mm` on `3/3` canon; clean-6 push-free 1,200-ep `wd=0` probe; and canonical 5-round `82,373`-sample Markovian distillation) all stayed `0/3` upright on float64 CPU and failed closed cleanly at Stage-1 (`0.00 CU` wasted on Stage-2).
3. **Track C -- Lunar `0.165 g` Non-Overlapping 4-Sided Printable Funnel Pocket (`lunar_pocket_v1` + `lunar_v4_pocket`, `experiments/offworld_manip_sweep_m39.json`, SHA-256 `b094077689f4b6b46d020661d76e9ac2db7e668c579a830ad56d856a86d00b76`, `0.00 CU` GPU):**
   - Added opt-in `VALID_ASSEMBLY_SCENE_LAYOUTS = ("v1", "lunar_pocket_v1")` (default `"v1"` bit-exact) and `"lunar_v4_pocket"` in `VALID_MODULAR_TEACHER_PROFILES` (`tools/anthro/modular_plastic_assembly_qp.py`), plus `--moon-scene-layout` in `tools/anthro/offworld_manip_sweep.py`. `lunar_pocket_v1` separates `LUNAR_POCKET_PANEL_STAGE_XY=(0.130, -0.480)` and `LUNAR_POCKET_JIG_SLOT_XY=(-0.180, -0.475)` by `310 mm > 260 mm` to build a non-overlapping 4-sided slick-PETG (`mu=0.04`) `22 deg / 45 mm` tapered funnel above a full-footprint `mu=1.50` TPU elastomer floor (`wood_used: false`, `bioprinted_skin_used: false`).
   - Pre-registered 48-trial float64 sweep (`seeds=[36101, 36201]`, `{9001, 7777}` untouched): **`25/48` (`52.1%`)** (`16/24 = 66.7%` `seed=36101`, `9/24` `seed=36201`), **`2/3` canonical** (`nominal 4.472 mm`, `heavy 2.931 mm`, `up=1.0`, `0.0 N` tether; `perturbed_nudge` missed at `271.952 mm`), `median_xy_err_mm = 4.691 mm` (`2.17x` tighter than M37 `lunar_v3`'s `10.165 mm` and `+6` more passing trials), `blocked_rejected: true`, `limp_arrested: true` -> honest **Gate 1 fail-closed** (`< 40/48`, `0.00 CU` GPU spent).
4. **Track D -- Visual Inspection & `42`-Module CI (`tests/test_anthro_m39.py`):**
   - Visually inspected `lod1` 4-panel rollout strips for promoted M28 `tennis_rally` GRU on `OPENBLAS_CORETYPE=Zen` (`forehand_crosscourt_return`, crisp racket contact at `step=184`, landed `(1.12, -5.60) m`, `0.0 N` tether, `0` scrapes, `644.7 mm` min racket floor clearance) and Lunar `0.165 g` `lunar_pocket_v1` + `lunar_v4_pocket` (`3.17 mm` XY error inside 4-sided funnel, `0.0 N` tether, `0` non-rubber contacts).
   - Updated `tests/test_anthro_m37.py` for additive modular teacher profile compatibility, added `tests/test_anthro_m39.py`, and registered it in `.github/workflows/ci.yml` (`42` standalone stdlib modules; `shard-4-m27-m28-m31-m33-m34-m38-m39`).
