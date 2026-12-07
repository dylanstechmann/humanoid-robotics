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
