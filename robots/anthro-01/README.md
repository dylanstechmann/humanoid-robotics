# Anthro-01 profile

This personal hobby and learning robot concept defines **Anthro-01**, an anatomical humanoid endoskeleton and musculotendon digital concept derived from the upstream open-source `MyoHub/myo_sim` (`myo-sim==0.2.5`, `myofullbody`, Apache-2.0) musculoskeletal model. Development is AI-assisted; generated model files, physics checks, and manifest outputs are agent-run until personally reviewed by the owner.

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

Default covering is `"none"` (exposed endoskeleton). Planned visual covering modes listed in `profile.json` are `none`, `legacy_printed_shell`, `printed_polymer`, `printed_metal`, and `bioprinted_skin`.

## Deterministic model build and verification

The core `humanoid_robotics` package remains stdlib-only (`dependencies = []` in `pyproject.toml`). Model assets under `robots/anthro-01/model/` are built deterministically by the standalone PEP 723 script `tools/anthro/build_anthro_model.py`, which pins `myo-sim==0.2.5`, `mujoco==4.1.0`, `trimesh==5.2.2`, `fast-simplification==0.2.0`, and `numpy==2.5.5` (using `[tool.uv] override-dependencies = ["mujoco==4.1.0"]` because `myo-sim==0.2.5` declares `mujoco<4`):

```sh
# Emit all model artifacts into robots/anthro-01/model/
uv run --no-project tools/anthro/build_anthro_model.py emit

# Verify 100% byte-for-byte determinism against checked-in artifacts
uv run --no-project tools/anthro/build_anthro_model.py check

# Run stdlib-only unit tests (includes pure-Python FK verification)
PYTHONPATH=src python3 -m unittest discover -s tests

# Run full Anthro-01 test suite including MuJoCo 4.1.0 physics tests
uv run --no-project --with mujoco==4.1.0 --with numpy python3 -m unittest tests.test_anthro_model -v
```

Note on manual `uv --with` invocations: if invoking with explicit `--with` flags rather than the script's PEP 723 metadata, `uv` requires an override file pinning `mujoco==4.1.0` so it overrides `myo-sim==0.2.5`'s `mujoco<4` constraint. Running `uv run --no-project tools/anthro/build_anthro_model.py emit|check` applies that override automatically from the PEP 723 header.

## Upstream attribution and license

Anthro-01's skeletal kinematics, inertial parameters, bone geometry, tendon routing, joint couplings, and muscle parameters are derived from `MyoHub/myo_sim` (`myo-sim==0.2.5`, Apache License 2.0):

- V. Caggiano, H. Wang, G. Durandau, M. Sartori, and V. Kumar, *"MyoSuite -- A contact-rich simulation suite for musculoskeletal motor control,"* Proceedings of the 4th Annual Learning for Dynamics and Control Conference (L4DC), PMLR 168:492-507, 2022.
- MyoHub Contributors, *MyoSim: MuJoCo musculoskeletal model definitions for MyoSuite (v0.2.5)*, Apache-2.0, https://github.com/MyoHub/myo_sim.

See [`../../NOTICE`](../../NOTICE) and [`../../LICENSES/Apache-2.0-myosim.txt`](../../LICENSES/Apache-2.0-myosim.txt) for full third-party attribution and license text.
