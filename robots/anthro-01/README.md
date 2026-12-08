# Anthro-01 profile

This personal hobby and learning robot concept defines **Anthro-01**, an anatomical humanoid endoskeleton and musculotendon digital concept derived from the upstream open-source `MyoHub/myo_sim` (`myo-sim==0.2.5`, `myofullbody`, Apache-2.0) musculoskeletal model and compiled under **MuJoCo 4.1.0** (Apache-2.0). Development is AI-assisted; generated model files, physics checks, and manifest outputs are agent-run until personally reviewed by the owner.

The current profile is a simulation-only digital concept (`stage: "digital_concept"`). It has no validated whole-body balance or contact controller, measured stopping evidence, protective-function qualification, manufacturing release, or physical-operation authority (`physical_operation_authorized: false`, `manufacturing_release: false`, `simulation_only: true`).

## Anatomical inventory

Derived from `myo-sim==0.2.5` (`myofullbody`) compiled under MuJoCo `4.1.0`:

| Metric | Value |
| :--- | :--- |
| Bodies | `104` (`world` + `103` anatomical bodies; `86` with visual bone meshes) |
| Joints | `123` (`1` free `root`, `10` slide, `112` hinge; `nq = 129`, `nv = 128`) |
| Muscles (actuators) | `416` (all Hill-type MuJoCo muscle dyn/gain/bias over spatial tendons) |
| Spatial tendons | `424` (`1,870` wrap items including `149` wrap geoms) |
| Anatomical sites | `2,042` |
| Polynomial joint couplings | `51` (`mjEQ_JOINT` constraints: `49` coupled + `2` locked) |
| Hands | Bilateral 5-finger articulated (`44` hand and wrist joints total) |
| Total mass | `84.265 kg` |
| Standing height | `~1.689 m` |

## Conceptual material mapping

The robot profile maps anatomical structures onto conceptual engineering materials for visualization and simulation bookkeeping only:

| Subsystem | Conceptual material | Scope |
| :--- | :--- | :--- |
| `bones_primary` | `Ti-6Al-4V` | Long bones, pelvis, skull (`titanium` / `skull_sensor` classes) |
| `bones_axial` | `carbon-fiber composite` | Ribs, vertebrae, scapula, clavicle, sacrum (`carbon` class) |
| `muscles` | `artificial muscle fiber bundle (electrohydraulic/TCP class)` | `416` musculotendon actuators |
| `tendons` | `UHMWPE cable` | `424` spatial tendon routing paths |
| `joints` | `PEEK/ceramic bearing` | `123` anatomical joints and `51` polynomial couplings |

## M8/M9 covering specs, visual composition, and workbench assets

- **Covering specifications (`robots/anthro-01/coverings.json`, schema `humanoid-robotics/covering-specs/1`)**: Defines five simulation covering modes (`none` default, `legacy_printed_shell`, `printed_polymer`, `printed_metal`, and `bioprinted_skin`) with specialization multipliers, added mass, thermal dissipation, and flex stiffness ratios. Conformal shells stop at the wrist cuff (`ulna_r`/`ulna_l`) so bilateral 5-finger articulated hands remain unobscured (`hands_unobscured: true` across all coverings).
- **Vascularized `bioprinted_skin` interface**: Documents 10 arterial and 10 venous vessels strictly inside the dermal envelope, bounded `skin_metrics_bounds` (`vascular_perfusion_pct: [50, 100]`, `cell_viability_pct: [60, 100]`, `hair_follicle_density_per_cm2: [40, 180]`), Anagen hair pigment options (`obsidian_black` default), and iris pigment options (`cyan_sensor` default, crediting `reversible-iris-color-change`).
- **Non-mutating visual `MjSpec` scene composer (`tools/anthro/compose_anthro_scene.py`)**: Composes all five covering modes (strictly non-colliding `group="2"`, `contype="0"`, `conaffinity="0"`, `mass="0"` so canonical physics, mass, tendons, and contacts remain unchanged), clamps upstream `myoarm` tendon alpha (`41.0` -> `<= 1.0`) in-memory, adds a grounded `stand_neutral` `<keyframe>`, and attaches optional workbench/prop/tote scenes without modifying canonical `robots/anthro-01/model/*`.
- **Calibrated Blender-built workbench & manipulation assets (`robots/anthro-01/assets/`)**:
  - `calibration_tote/` (built by `tools/anthro/build_anthro_workbench_asset.py`): `0.40 x 0.30 x 0.18 m`, `1.20 kg` inert lab tote with 11 convex wall/base hulls and semantic affordance sites (`group="4"`).
  - `workbench_table/` (built by `tools/anthro/build_workbench_and_prop_assets.py`): `0.56 x 0.90 x 0.80 m` (`0.800 m` waist-height tabletop), `24.0 kg` calibrated manipulation workbench with 12 convex collision hulls, baked PBR textures, and `tabletop_surface_site`, `tote_zone_site`, `prop_zone_site` (`group="4"`).
  - `calibration_vial/` (built by `tools/anthro/build_workbench_and_prop_assets.py`): `0.06 x 0.06 x 0.14 m`, `0.22 kg` inert cylindrical grasp prop with 3 coaxial convex hulls, `condim="6"`, baked PBR textures, and `grasp_grip_site`, `cap_top_site` (`group="4"`).
- **Fleet archetypes (`robots/anthro-01/archetypes.json`, schema `humanoid-robotics/fleet-archetypes/1`)**: Defines three starter configurations (`standard_anthro`, `compact_lab`, and `heavy_utility`) with starter parts, payload classes, speed multipliers, heat factors, and dexterity cycle times.

## Reproducible benchmarks and spec validation

Four reproducible Python/MuJoCo benchmark harnesses (`benchmarks/`) evaluate `locomotion_benchmark`, `dexterous_manipulation`, `thermal_wear_stress`, and `vascular_skin_flex` under `anthro01_physics.xml` (`simulation_only: true`, `physical_operation_authorized: false`).

```sh
# Validate profile, covering specs, and fleet archetypes
PYTHONPATH=src python3 -B -m humanoid_robotics audit-anthro-specs robots/anthro-01/profile.json

# Run the four reproducible MuJoCo 4.1.0 benchmark harnesses
uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m benchmarks.run_all --seed 42 --steps 100
```

## Deterministic model build and verification

The core `humanoid_robotics` package remains stdlib-only (`dependencies = []` in `pyproject.toml`). Model assets under `robots/anthro-01/model/` are built deterministically by the standalone PEP 723 script `tools/anthro/build_anthro_model.py`, which pins `myo-sim==0.2.5`, `mujoco==4.1.0`, `trimesh==5.2.2`, `fast-simplification==0.2.0`, and `numpy==2.5.5` (using `[tool.uv] override-dependencies = ["mujoco==4.1.0"]` because `myo-sim==0.2.5` declares `mujoco<4`):

```sh
# Emit all model artifacts into robots/anthro-01/model/
uv run --no-project tools/anthro/build_anthro_model.py emit

# Verify 100% byte-for-byte determinism against checked-in artifacts
uv run --no-project tools/anthro/build_anthro_model.py check

# Run stdlib-only unit tests (includes pure-Python FK verification)
PYTHONPATH=src python3 -B -m unittest tests.test_anthro_model tests.test_anthro_specs -v

# Run full Anthro-01 test suite including MuJoCo 4.1.0 physics tests
uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m unittest tests.test_anthro_model -v
```

Note on manual `uv --with` invocations: if invoking with explicit `--with` flags rather than the script's PEP 723 metadata, `uv` requires an override file pinning `mujoco==4.1.0` so it overrides `myo-sim==0.2.5`'s `mujoco<4` constraint. Running `uv run --no-project tools/anthro/build_anthro_model.py emit|check` applies that override automatically from the PEP 723 header.

## Upstream attribution and license

Anthro-01's skeletal kinematics, inertial parameters, bone geometry, tendon routing, joint couplings, and muscle parameters are derived from `MyoHub/myo_sim` (`myo-sim==0.2.5`, Apache License 2.0) and simulated with MuJoCo (`mujoco==4.1.0`, Apache License 2.0):

- V. Caggiano, H. Wang, G. Durandau, M. Sartori, and V. Kumar, *"MyoSuite -- A contact-rich simulation suite for musculoskeletal motor control,"* Proceedings of the 4th Annual Learning for Dynamics and Control Conference (L4DC), PMLR 168:492-507, 2022.
- MyoHub Contributors, *MyoSim: MuJoCo musculoskeletal model definitions for MyoSuite (v0.2.5)*, Apache-2.0, https://github.com/MyoHub/myo_sim.
- Google DeepMind, *MuJoCo: Multi-Joint dynamics with Contact*, Apache-2.0, https://github.com/google-deepmind/mujoco.

See [`../../NOTICE`](../../NOTICE) and [`../../LICENSES/Apache-2.0-myosim.txt`](../../LICENSES/Apache-2.0-myosim.txt) for full third-party attribution and license text.
