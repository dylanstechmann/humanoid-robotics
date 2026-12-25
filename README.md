# Humanoid Robotics

This personal hobby and learning project is the coordination layer for humanoid robot concepts used across the owner's farm, habitat, construction, laboratory and research-software projects. Development is AI-assisted. Outputs are agent-run until the owner or another named reviewer records a review.

The repository starts with software-only task contracts and evidence checks. It owns whole-robot profiles, cross-project task adapters, simulation receipts and qualification evidence. `machine-cad-agent` remains the CAD and geometry backend. Open Construction Equipment owns construction work packages and gates. The farm and habitat projects own their resource models. `uniStemCourseSimulators` owns teaching material.

## Current seed and CLI commands

`robots/pocket-pal/profile.json` registers Pocket Pal as the first digital concept. The bundled inert tote handoff pins the robot profile, scheduling sweep, course schedule and Machine CAD storyboard. The audit derives the 11:00 booking, modeled energy, custody sequence and final human review from those files. Passing an audit makes a task eligible for a simulated rehearsal or inert receipt handling only. It never grants manufacturing release or physical operation authority.

Run the fifteen CLI commands, the course fixture export and the test suite from this folder with Python 3.11 or later:

```sh
PYTHONPATH=src python -m humanoid_robotics audit-task examples/inert-tote-handoff.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/portfolio-links.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/wave2-portfolio-links.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/wave4-portfolio-links.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-variants examples/inert-transfer-variants.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-multisite examples/multisite-rehearsal-matrix.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-readiness examples/pocket-pal-readiness-check.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-custody <path-to-inert-receipt.json>
PYTHONPATH=src python -m humanoid_robotics audit-sweep examples/inert-transfer-sweep-check.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-fleet examples/fleet-coverage-check.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-reserve-margin examples/reserve-margin-check.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-reserve-margin examples/equipment-support-reserve-margin-check.json --workspace .. --shared-bus-profile examples/compound-stress/equipment-support-stress.json
PYTHONPATH=src python -m humanoid_robotics audit-storm-receipt <receipt.json> <sequence.json> <component-manifest.json>
PYTHONPATH=src python -m humanoid_robotics audit-operating-cycles examples/operating-cycles-reviewed.json ../habitat-portfolio-2026-11-28/habitat-example/inputs/component-manifest.json --work-breakdown ../open-construction-equipment/projects/bunker01/construction/work-breakdown.csv
PYTHONPATH=src python -m humanoid_robotics audit-robot-operations examples/robot-operations-registry.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-anthro-specs robots/anthro-01/profile.json
PYTHONPATH=src python -m humanoid_robotics audit-settlement-run experiments/settlement_runs/
PYTHONPATH=src python -m humanoid_robotics audit-subsystem-evidence robots/anthro-01/subsystem-evidence.json robots/pocket-pal/subsystem-evidence.json
python tools/export_course_fixture.py --out examples/course-scheduling-fixture.json --force
PYTHONPATH=src python -m unittest discover -s tests
```

- `audit-task`: audits a simulation-only task contract against pinned robot profile, scheduling sweep, course booking and storyboard artifacts.
- `audit-links`: verifies SHA-256 pins and repository boundaries in `interfaces/portfolio-links.json` (15 baseline links), `interfaces/wave2-portfolio-links.json` (19 Wave 2 cross-portfolio links) and `interfaces/wave4-portfolio-links.json` (21 Wave 4 downstream-integration links; 55/55 across the three manifests: 15 + 19 + 21).
- `audit-variants`: compares manual-fixture, stationary-arm and Pocket Pal humanoid inert transfer concepts (`checked_poses == 0`, synthetic assumptions only).
- `audit-multisite`: evaluates simulation rehearsal eligibility for elevated rural Florida agriculture, Earth/Moon/Mars subsurface habitats and gate-blocked BUNKER-01 construction concepts. The bundled matrix pins an optional deep-space concept record to document its current deferral. Matrices for the integrated sites can omit that record. Standalone spacecraft and underwater exploration belongs in the habitat sandbox.
- `audit-readiness`: audits Stage 0–4 qualification gates against `machine-cad-agent` unmeasured hardware references and unresolved BUNKER-01 `BG-*` construction gates (`eligible_for_fabrication: false`).
- `audit-custody`: validates a single research-side receipt (`base-editing-hub/desk-receipt/2` / `baseevidence-desk-receipt/1`, `reversible-iris-color-change/desk-receipt/2` / `iris-color-without-contacts/desk-receipt/1` matching `src/humanoid_robotics/custody.py` and `src/humanoid_robotics/robot_operations.py`, `bioprinting-workbench/inert-custody-receipt/1`, `bioprinting-workbench/custody-chain/1`, `organoid-size-interval-handoff/1`, or `synthetic-aerial-review-decision/1`) strictly as an inert logistics record with no biological or operational claims. Hash-linked custody chains are re-derived link by link, and aerial review decisions can never confirm an unconfirmed survey. For [`reversible-iris-color-change`](https://github.com/dylanstechmann/reversible-iris-color-change) (personal hobby/learning AI-assisted computational project crediting `GSE199013`, RCSB PDB, AlphaFold DB, Sarna & Swartz 1988, `RDKit`, `SciPy`, `NumPy`, `AnnData`, and `Matplotlib`), Waves 1–4 are merged on `main` while Wave 5 (`verify_wave_receipts.py --check-explorer` 10-run update, LHS/PRCC uncertainty, owner-reviewable CRO pre-review drafts at `$0` spend / `0` quotes sent, and `https://dylanstechmann.github.io/reversible-iris-color-change/`) remains pending Wave 5 PR merge and Pages activation; `interfaces/*.json` SHA-256 pins in `humanoid-robotics` remain unchanged by this sync.
- `audit-sweep`: audits the generated `pocket-pal-inert-transfer-sweep/1` report (payload × reach grid over the manual, fixed-arm and humanoid variants) for symbolic-only flags, `checked_poses == 0`, grid and per-variant min/max arithmetic, and the Machine CAD fixture SHA pins (`eligible_for_symbolic_comparison`).
- `audit-fleet`: verifies the aggregate `follow-me-synthetic-fleet-coverage/1` document: false control, gate and autonomy flags, recomputed per-vehicle receipt, evidence and fixture digests from the sibling drone replay, the unlocated-gap vehicle staying unconfirmed, and the fleet totals arithmetic (`eligible_for_symbolic_rehearsal`).
- `audit-reserve-margin`: audits a `synthetic-habitat-reserve-margin/1` export from the compound-stress shared-bus replays: boundary flags, per-site descriptive fields, shortfall-ratio arithmetic and the shared-bus profile pin (defaulting to `examples/compound-stress/shared-bus-profiles.json`). Pass `--shared-bus-profile` with a clean relative POSIX path inside `habitat-resource-sandbox` (for example `examples/compound-stress/equipment-support-stress.json` when auditing `examples/equipment-support-reserve-margin-check.json`, pinned via two additive Wave 4 `active_input` rows) for opt-in scenario selection rather than a global re-pin or operational authorization. Outputs are agent-run pending owner review; energy-constrained sites are flagged descriptively and no site is authorized (`eligible_for_rehearsal_bookkeeping`).
- `audit-storm-receipt`: independently audits a supplied `synthetic-farm-storm-sequence/1` receipt against the actual bytes of a `synthetic-farm-storm-sequence-input/1` sequence file and a BUNKER-01 component manifest: false scope flags, actual-byte digests, BF-001 fleet identity, day order, task windows, per-interval credit arithmetic (credit ≤ daily curtailed energy), FIFO backlog conservation, battery/water carry continuity, final stocks and totals (`status: pass`). A receipt carrying the producer's missing-task-record markers (`yard_tasks_status: "missing"` or an incomplete-totals marker) is rejected as incomplete rather than accepted as zero-work. All three inputs are explicit paths and no workspace is required. It is bounded bookkeeping only: the producer's `base_scenario` metadata is not byte-verified (`base_scenario_bytes_verified: false`), farm physics is not replayed, and an absent input is recorded and deferred with a nonzero exit instead of fabricating a verdict.
- `audit-operating-cycles`: independently audits a reviewed `open-construction-equipment/operating-cycles/1` multi-day recurring operating ledger: schema/scope constants, daily-ledger versus work-package-totals versus cumulative energy consistency, the one-time construction-energy exclusion (`one_time_construction_energy_included` and `construction_energy_ledger_mutated` false and construction values rejected recursively), all 15 `BG-*` human gates UNRESOLVED, the component-manifest pin against supplied manifest bytes, charging-window reconciliation, and optional `workPackageId` linkage resolved against a supplied work-breakdown register (a declared but uncheckable or register-absent package fails closed instead of becoming a silent zero). Missing inputs are recorded and deferred with a nonzero exit. The bundled `examples/operating-cycles-reviewed.json` is the reviewed 7-day export pinned by the tests (`status: pass`).
- `audit-robot-operations`: validates the standalone `humanoid-robotics/robot-operations-registry/1` registry mapping concept platforms (Pocket Pal and the BF-001 yard concept) to OCE construction rows RI-015/RI-019/RI-020 and their `BW-*` work packages, farm yard tasks, habitat maintenance concepts and the five inert lab-bench receipt types accepted by `audit-custody`. It re-hashes every pinned sibling file by explicit path (fail closed on missing bytes or a digest mismatch; link-only references are never read), cross-checks register, work-breakdown, role-class and receipt-type linkage, requires every row to keep `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `human_review_required: true` and `gates_unresolved: true`, and reports counts per domain (`status: registry_verified`). The registry is additive and adds no rows to the three interface manifests.
- `audit-anthro-specs`: strictly validates `robots/anthro-01/profile.json`, `robots/anthro-01/coverings.json` (`humanoid-robotics/covering-specs/1`), and `robots/anthro-01/archetypes.json` (`humanoid-robotics/fleet-archetypes/1`) for pure ASCII, zero host path leaks, safe covering specialization and vascular interface bounds, `hands_unobscured: true` across all coverings, and simulation-only boundaries (`status: verified`).
- `audit-settlement-run`: validates `settlement-sim/contribution/1` promotion bundles under `experiments/settlement_runs/` (or a single bundle path) fail-closed against `experiments/settlement_runs/schema.contribution-v1.json`, enforcing full union safety parity (`34` forbidden true flags, `19` raw-save block keys plus top-level/nested `robots` dict rejection, non-zero 40-char git SHAs `sim_sha`/`repo_sha`, `simulation_only: true`, `human_review_required: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, strict control-char rules allowing `\n` only in `notes`, reserved/prototype-pollution `contribution_id` rejection, and duplicate-key/`NaN`/host-path rejection).
- `audit-subsystem-evidence`: validates Stage 2 `humanoid-robotics/subsystem-evidence/1` ledgers (seeded honestly as `unmeasured_candidate` in `robots/anthro-01/subsystem-evidence.json` and `robots/pocket-pal/subsystem-evidence.json`) across all 5 roadmap categories (`actuator`, `sensor`, `compute`, `power`, `communications`), requiring explicit uncertainty bounds and provenance on bench measurements, rejecting fake reviewer sign-off on unmeasured or simulation-only entries, preserving `BG-001..015` UNRESOLVED boundaries, and enforcing strict top-level separation of `protective_functions_and_stopping` so ordinary task benchmarks or simulation runs can never be cited as stopping/protective proof.

`tools/export_course_fixture.py` (stdlib only) exports the checked-in `examples/course-scheduling-fixture.json` from the pinned task contract and multisite matrix: a deterministic sanitized scheduling fixture with no absolute paths, sibling artifact paths or evidence pins, recorded input digests and false physical-operation boundaries. It refuses to overwrite an existing `--out` path unless `--force` is passed. uniStem remains link-only; the fixture is generated and versioned inside this repository only.

The three manifests pin active inputs and evidence references across Machine CAD Agent, Open Construction Equipment, rural Florida agriculture, Habitat Resource Sandbox, the follow-drone and aerial-workload evidence chain, uniStem, artificial-womb support modeling, DNA-editing evidence, bioprinting, Research Desk, both organoid projects and iris research. Wave 4 additionally pins the symbolic inert-transfer sweep producer and fixture, the fleet survey module, the custody-chain module, the aerial review-decision and rollup modules, the reserve-margin exporter, its compound-stress profile and opt-in equipment-support stress profile/export, and the new operating-cycles, storm-sequence, habitat duty-sweep, coverage-audit, group-sweep, series-diff and scenario-coverage modules. Research-side links are receipt and custody references. They do not define biological procedures or robot permissions. Evidence-reference pin refreshes from the 2026-11-30 producer round are recorded in the [pin-refresh note](docs/pin-refresh-2026-11-30.md).

## Anthro-01 Anatomical Endoskeleton & RL Scaffold

`robots/anthro-01/` defines **Anthro-01**, an uncovered anatomical humanoid endoskeleton and musculotendon digital concept derived from the upstream open-source **MyoHub MyoSim** `myofullbody` model (`myo-sim==0.2.5`, Apache-2.0; see [`NOTICE`](NOTICE) and [`LICENSES/Apache-2.0-myosim.txt`](LICENSES/Apache-2.0-myosim.txt)) and compiled under **MuJoCo 4.1.0** (Apache-2.0). As with the rest of this personal hobby and learning repository, development is AI-assisted, and generated assets, physics checks, and smoke runs are agent-run until personally reviewed by the owner (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`).

- **Anatomical inventory & uncovered non-organic material architecture:** `104` bodies (`86` visual bone meshes), `123` joints / DoF (`nq = 129`, `nv = 128`), `416` Hill-type musculotendon actuators, `424` spatial tendons, `51` polynomial joint couplings, and bilateral 5-finger articulated hands (`44` hand and wrist joints). Default covering is `"none"` (exposed endoskeleton) mapped conceptually for simulation bookkeeping onto Ti-6Al-4V primary bones, carbon-fiber composite axial bones, artificial muscle fiber bundles, UHMWPE tendon cables, and PEEK/ceramic joint bearings. See [`robots/anthro-01/README.md`](robots/anthro-01/README.md).
- **M8/M9 covering specs & fleet archetypes (`coverings.json`, `archetypes.json`):** Documents the five covering layers (`none`, `legacy_printed_shell`, `printed_polymer`, `printed_metal`, and vascularized `bioprinted_skin` with 10 arterial/venous vessels, Anagen hair pigment, and reversible iris pigment options — leaving 5-finger hands unobscured) alongside three starter fleet archetypes (`standard_anthro`, `compact_lab`, `heavy_utility`), matching the **Godot** (MIT) `living-settlement-sim` fleet simulator.
- **Reproducible MuJoCo benchmark harnesses & settlement exporter (`benchmarks/`):** Runs four deterministic MuJoCo `4.1.0` CPU rollouts (`locomotion_benchmark`, `dexterous_manipulation`, `thermal_wear_stress`, and `vascular_skin_flex`) across single configurations or multi-covering/archetype sweeps (`--coverings all`, `--archetypes all`), with fail-closed `settlement-sim/contribution/1` export (`--export-contribution`, `--sim-sha` / opt-in `--discover-sim-sha`) self-validated via `audit-settlement-run`.
- **Workbench reach kinematics, 71-DOF FISTA 416-muscle QP, bimanual tote handling, unwelded balance/stepping/loco-manipulation, sports safety rig, kitchen/laundry domestic suite, printable-material modular assembly & sapling planting, & MuJoCo Studio (`tools/anthro/`):** Composes all 5 visual coverings, `workbench_table`, handle-aligned `calibration_tote`, `calibration_vial`, opt-in `dynamic_props`, and `pelvis_weld_stand` in `tools/anthro/compose_anthro_scene.py`, provides coupling-aware Jacobian IK (51 `mjEQ_JOINT` couplings + tabletop clearance barrier), row-preconditioned 71-DOF linearized Hill-muscle FISTA QP tracking, closed-loop contact/slip-reactive dynamic tabletop pick-and-place with Stage-2 pre-grasp wrist damping, single-axis and simultaneous multi-axis (XY + mass + friction) perturbation gauntlets, and dynamic vial-into-tote insertion in `tools/anthro/workbench_reach_qp.py`, symmetric bilateral `calibration_tote` handle lift/shift/settle in `tools/anthro/bimanual_tote_qp.py`, floating-base unwelded `pelvis_weld_stand=False` 416-muscle standing balance, yaw-invariant stepping, zero-reset walk-to-workbench manipulation, Earth/Mars/Moon non-biological covering suites, the reusable `SafetyHarnessRig`, floating-base soccer goalie and tennis rally controllers, the floating-base kitchen and laundry domestic suite, and the floating-base printable-material modular assembly and non-destructive sapling planting suite (`tools/anthro/stand_balance_qp.py`, `tools/anthro/bipedal_step_qp.py`, `tools/anthro/loco_manipulation_qp.py`, `tools/anthro/env_covering_suite.py`, `tools/anthro/safety_harness_rig.py`, `tools/anthro/soccer_goalie_qp.py`, `tools/anthro/tennis_rally_qp.py`, `tools/anthro/fruit_juicing_qp.py`, `tools/anthro/pancake_cooking_qp.py`, `tools/anthro/laundry_handling_qp.py`, `tools/anthro/modular_plastic_assembly_qp.py`, `tools/anthro/sapling_planting_qp.py`), and drives the live Dear ImGui + ImPlot workspace under `tools/anthro/studio/` with 31 one-click Workbench Presets (M14-M35, including `Unwelded Modular Assembly`, `Unwelded Sapling Planting`, and all `9/9` zero-QP neural presets), `Replay Pick/Place`, live/peak wrist-local slip, tactile contact/reactive, bimanual force/lift/shift, unwelded balance/yaw/stance-width/gravity, sports safety-harness, domestic juicing/cooking/laundry, and modular assembly/planting telemetry, and muscle-group/search filtering.
- **Settlement run intake (`experiments/settlement_runs/`), Stage 2 evidence, & CI (`.github/workflows/ci.yml`):** Defines `settlement-sim/contribution/1` (`schema.contribution-v1.json`) for opt-in simulation-only run promotion from `living-settlement-sim` without mixing raw save state into `main`. GitHub Actions CI runs pinned Ruff lint checks, the 38 standalone unit test modules, deterministic model check, `audit-anthro-specs`, `audit-settlement-run`, `audit-subsystem-evidence`, a 4-shard MuJoCo RL matrix job (`mujoco-rl-tests` across `test_anthro_rl`, `test_anthro_rl_tools`, and `test_anthro_m20..m35`), Studio/offscreen-render/model/benchmark checks in `verify`, a multi-covering export + intake audit check, a parallel `mujoco_warp` CPU parity job, and the course fixture check.
- **Deterministic canonical model builder:** The core `humanoid_robotics` package remains stdlib-only (`dependencies = []` in `pyproject.toml`). Model assets under `robots/anthro-01/model/` (`anthro01_physics.xml`, `rig-manifest.json`, `build-manifest.json`, and 3-tier LOD body-local `.obj` bone meshes) are generated and byte-checked via the isolated PEP 723 script `tools/anthro/build_anthro_model.py`:

```sh
# Rebuild canonical Anthro-01 artifacts under robots/anthro-01/model/
uv run --no-project tools/anthro/build_anthro_model.py emit

# Verify 100% byte-for-byte determinism against checked-in model files
uv run --no-project tools/anthro/build_anthro_model.py check

# Run stdlib-only Anthro-01 unit tests (model, FK, and RL fixtures)
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_anthro*.py' -v

# Run full MuJoCo 4.1.0 + Gymnasium Anthro-01 verification tests
uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m unittest tests.test_anthro_model -v
uv run --no-project --with mujoco==4.1.0 --with gymnasium --with numpy python3 -B -m unittest tests.test_anthro_rl -v
```

### Opt-in M14-M17 closed-loop reactive pick/place, multi-axis gauntlets, bimanual tote handling, and unwelded balance

`tools/anthro/workbench_reach_qp.py`, `tools/anthro/bimanual_tote_qp.py`, and `tools/anthro/stand_balance_qp.py` expose additive, opt-in dynamic control and verification modes on uncovered LOD1 MuJoCo `4.1.0` scenes using CPU-deterministic C-BLAS FISTA QP solvers (bit-for-bit identical across `OPENBLAS_CORETYPE` in `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`), bilateral zero-oracle fingertip tactile feedback (`read_hand_tactile_feedback` / `read_bilateral_hand_tactile_feedback`), fixed `t = 0` scene targets, wrist-local slip measurement (`R_wrist^T (p_object - p_wrist)`), and zero welding/attachment, gravity edits, object-`qpos` rewrites, or external stabilizing root wrenches:

```sh
# Closed-loop tabletop pick-and-place & 7-trial single-axis gauntlet
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode pick_place
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode gauntlet

# Dynamic vial-into-tote insertion & 7-trial single-axis gauntlet
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode vial_to_tote
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode vial_to_tote_gauntlet

# Simultaneous multi-axis (XY + mass + friction) 8-trial gauntlets (tabletop & vial-to-tote)
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode multi_axis_gauntlet
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode vial_to_tote_multi_axis_gauntlet

# Dynamic bimanual 1.2 kg calibration_tote handle grasp, lift, lateral shift, release & settle
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode bimanual_tote

# Floating-base unwelded (pelvis_weld_stand=False) 416-muscle standing balance & push-recovery suite
uv run --no-project --with mujoco==4.1.0 --with numpy \
  python3 tools/anthro/workbench_reach_qp.py --mode stand_balance
```

The legacy default `--mode both` remains unchanged and does not run M14-M17. In the agent-run MuJoCo `4.1.0` runs (see [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md) for per-phase and per-trial tables):

- **Pre-grasp wrist damping & single-axis gauntlets (`--mode gauntlet` & `--mode vial_to_tote_gauntlet`, `14/14` PASS):** Adding Stage-2-only proximal/wrist damping (`wrist_damp_blend=1.0`, `WRIST_DAMP_REG_SMOOTH=0.18`, `WRIST_DAMP_PROX_EMA=0.45`) during `pre_grasp` and `pinch_close` reduces peak left-wrist velocity from `2.96-3.31` rad/s down to `0.52-1.08` rad/s while leaving finger closure fast, and `_build_perturbed_pick_place_scene` scales left-hand contact friction alongside the vial when `vial_friction_scale < 1.0` so MuJoCo's `max(geom1, geom2)` rule does not mask low-friction perturbations behind the `1.0` default finger friction. Both `7`-trial single-axis gauntlets pass **7/7** with `0` hand/table penetrations and `0` hand/tote contacts/penetrations (`1.0` min upright cosine throughout): tabletop widens min retention from `0.774` to `0.930` and slashes worst slip from `31.6076` mm to `17.3078` mm (`nominal` hold drift `14.8357` mm `< 15.0` mm, `friction_high_1p05` slip drops from `31.6076` mm to `13.1269` mm and settle dwell rises from `16` to `157`); vial-into-tote widens min retention from `0.8636` to `0.955`, slashes worst slip from `34.4526` mm to `22.4568` mm, widens min transport rim clearance from `22.2771` mm to `28.9718` mm, and reduces `friction_high_1p05` slip from `34.4526` mm to `16.3462` mm (`18.65` mm headroom).
- **Combined multi-axis perturbation gauntlets (`--mode multi_axis_gauntlet` & `--mode vial_to_tote_multi_axis_gauntlet`, `16/16` PASS, schema `humanoid-robotics/workbench-multi-axis-gauntlet/1`):** Across `8` simultaneous XY + mass + friction trials (including M16's previously failing `mass_light_0p95_friction_low_0p90` and `mass_heavy_1p15_friction_low_0p90` corners, now under genuine `0.90x` hand-vial sliding friction), both tabletop (**8/8**, `0.864` min retention, `26.8682` mm worst slip, `16.1059` mm worst hold drift, `22.1857` mm worst place XY, `0` penetrations) and vial-into-tote (**8/8**, `0.9075` min retention, `29.4684` mm worst slip, `27.5841` mm min transport rim clearance, `99.3988` mm min cavity wall margin, `0` hand/table penetrations, `0` hand/tote contacts/penetrations) pass all M14/M15 gates, while out-of-envelope perturbations (`0.08x` ice friction, `3.0x` mass, `2.5x` mass + `0.10x` friction) and `reactive_grasp=False` ablations fail closed.
- **Dynamic bimanual `calibration_tote` handling (`--mode bimanual_tote`, schema `humanoid-robotics/bimanual-tote-harness/1`, `990` steps / `4,950` substeps = `9.9` s):** Under `pelvis_weld_stand=True` and `dynamic_props=True` (`1.2` kg tote, `0.248` m handle span, zero welding or pose oracle), symmetric bilateral arm/hand coupling-aware IK + 71-DOF FISTA QP hooks both hands through the opposing cutout handles (`tote_left_handle_site` / `tote_right_handle_site`), acquires `384` consecutive bilateral rim-contact dwell substeps, lifts the tote clear of the workbench (`92.6530` mm peak / `87.9471` mm lift-end center clearance), holds 100% airborne (`45.5246` mm min center clearance, `+1.6950` mm min base-corner clearance, `1.0` airborne ratio), shifts laterally `+52.4552` mm in X while remaining 100% airborne (`+3.9619` mm min base-corner clearance, `1.0` airborne ratio), lowers back onto the tabletop, releases both hands (`settle_both_hands_released: true`), and settles upright (`+57.6802` mm lateral X, `+0.0437` mm Y drift, `0.0009` mm base-height error, `1.0` upright cosine, `242` settled dwell substeps, `159.1404` N / `179.5532` N peak R/L hand-tote forces, `0` hand/table penetrations). Pure vertical lift (`lateral_shift_m=0.0`) passes cleanly, while truncated grasp acquisition (`grasp_close: 1`) fails closed (`bilateral_grasp_not_acquired`).
- **Floating-base unwelded 416-muscle standing balance & push-recovery suite (`--mode stand_balance`, schema `humanoid-robotics/unwelded-stand-balance-suite/1`):** Under `pelvis_weld_stand=False` (verified zero pelvis weld equality, zero external stabilizing wrenches, `84.265` kg Anthro-01 under `-9.81` m/s^2 gravity driven solely by `416` Hill muscles), an 8-point heel/toe friction-cone GRF FISTA QP projected through the `51`-coupling inverse dynamics into the 71-DOF 416-muscle FISTA QP passes **7/7** suite expectations: `6.0` s quiet standing (`min_com_z=0.93334` m, `max_tilt=8.2408` deg, `end_tilt=7.1647` deg, `bilateral_support_ratio=1.0`, `end_com_speed=0.00687` m/s) and `4/4` horizontal torso push recoveries (`+/-80` N x `0.15` s = `75` exact substeps / `12.0` N*s forward/backward/lateral, `min_com_z >= 0.93168` m, `max_tilt <= 9.0600` deg, `bilateral_support_ratio >= 0.9815`), while `tonic_baseline_collapse` (`0.05` constant activation -> collapses to `0.12434` m / `126.24` deg tilt), `extreme_push_fail_closed_87p5ns` (`+350` N x `0.25` s = `125` exact substeps / `87.5` N*s -> collapses to `0.12359` m / `100.98` deg tilt), and sub-threshold durations (`duration_s=1.0 < 5.0`) fail closed honestly. This demonstrates bounded static standing and `12` N*s torso push recovery only -- it does **not** demonstrate stepping, walking, or whole-body manipulation without a pelvis weld.
- **MuJoCo Studio presets & live telemetry (`tools/anthro/studio/`):** Exposes `22` single-reload Workbench Presets (`6` M14-M17 baseline presets plus M18-M23 unwelded manipulation, chained workflow, bipedal stepping, yaw turn, walk-to-workbench manipulation, lunar stepping, soccer goalie, tennis rally, fruit juicing, pancake cooking, laundry handling, modular plastic assembly, and sapling planting via `ApplyPresetEvent`), `Replay Pick/Place` (`ReplayPickPlaceEvent`), live/peak wrist-local slip, tactile contact/reactive grasp telemetry, bimanual phase / bilateral force / tote lift / shift telemetry (`physics_bimanual_tote_qp`) with exact control-grid/history resync across unaligned `SimHistory` backward scrub + resume, unwelded pelvis tilt / swing clearance / yaw / stance-width / gravity telemetry (`physics_stand_balance_qp` through `physics_unwelded_lunar_step_qp`), live safety-harness tether / court-shear / racket-clearance / sports-outcome telemetry (`physics_unwelded_soccer_goalie_qp`, `physics_unwelded_tennis_rally_qp`), domestic juicing/cooking/laundry telemetry (`physics_unwelded_fruit_juicing_qp`, `physics_unwelded_pancake_cooking_qp`, `physics_unwelded_laundry_handling_qp`), and modular assembly / sapling planting telemetry (`physics_unwelded_modular_assembly_qp`, `physics_unwelded_sapling_planting_qp`), while preserving `physics_workbench_qp` and `OBS_DIM=1515`.

The `1e-5` N pinch presence threshold means positive contact presence only, not a payload-qualified grip force; all runs remain exploratory agent-run simulation-only hobby work (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `BG-001..015` UNRESOLVED) with no physical-operation authorization, manufacturing release, owner-review claim, or walking claim.

- **RL PPO training scaffold (`rl/`):** Provides the pure-stdlib normative gait generator (`rl/reference_gait.py`), the MuJoCo `4.1.0` Gymnasium environment (`rl/anthro_env.py` supporting `stand_balance`, `track_reference_gait`, and `--pelvis-weld-stand`), the multi-worker Stable-Baselines3 PPO trainer (`rl/train_ppo.py`), and the framework-free JSON MLP exporter and parity checker (`rl/export_policy.py`, schema `humanoid-robotics/anthro-policy/1`).
- **Honest status of `smoke_untrained.json`:** The checked-in `robots/anthro-01/policies/smoke_untrained.json` (`"quality": "smoke_untrained"`) and its 3-case `smoke_untrained_parity_fixture.json` are an **untrained 2,000-step CPU pipeline verification check only** -- `smoke_untrained.json` does **NOT** stand or walk. It exists strictly to verify end-to-end PPO export, `VecNormalize` statistics, JSON serialization, and cross-runtime inference parity (Python stdlib, NumPy/PyTorch, and browser WASM).
- **Local GPU training (RTX 3080 16 GB laptop):** Full 416-muscle standing and walking policies require millions of simulation steps on a local GPU workstation (`--n-envs 8 --device cuda`, checkpoints stored in gitignored `rl/checkpoints/` and `rl/runs/`). Example standing-balance run (see [`rl/README.md`](rl/README.md) for full `stand_balance`, `track_reference_gait`, `--pelvis-weld-stand`, offline re-export, and `living-settlement-sim` sync instructions):

```sh
uv run --no-project rl/train_ppo.py \
  --task stand_balance --timesteps 2000000 --n-envs 8 --device cuda \
  --seed 42 --net-arch 256,256 --n-steps 1024 --batch-size 512 \
  --checkpoint-dir rl/checkpoints/stand_balance --checkpoint-freq 100000 \
  --save-model rl/runs/stand_balance/final.zip \
  --export-policy robots/anthro-01/policies/stand_balance_candidate.json \
  --export-parity-fixture robots/anthro-01/policies/stand_balance_candidate_parity_fixture.json \
  --quality-label trained_candidate
```

## Milestone 18 Tactile Centering & Unwelded Manipulation (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
simulations (built on `MyoHub/myo_sim` `0.2.5` Apache-2.0 anatomy and
MuJoCo `4.1.0` Apache-2.0 physics; distinct from owner-reviewed checks) extend
whole-body control across two new tracks while keeping canonical assets
(`robots/anthro-01/model/*`), `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`, and
`BG-001..BG-015` `UNRESOLVED` intact:

- **Track A (`tools/anthro/bimanual_tote_qp.py`):** Zero-oracle bilateral
  tactile handle-centering (`distal + midph2..5` sensors only) and compliant
  lowering/release cut nominal peak hand-on-tote seating force from M17's
  `159-180 N` down to `106.65 N` (`12/12` in-envelope gauntlet trials pass
  including `offset_x_+1mm` at `126.76 N`, `offset_x_+2mm` at `108.19 N`,
  `offset_x_-2mm` at `113.72 N`, `mass_1.10x` at `124.09 N`, `mass_1.20x` at
  `148.68 N`, and combined `offset_x_+1mm_mass_1.10x` at `115.48 N`, max
  in-envelope force `151.05 N`, mean `122.21 N`, `0` penetrations; `4/4`
  out-of-envelope fail closed cleanly).
- **Track B (`tools/anthro/unwelded_manipulation_qp.py`):** Unwelded
  floating-base `416`-muscle manipulation (`pelvis_weld_stand=False`, zero
  pelvis weld equality constraints, zero external stabilizing root wrenches,
  zero moving-object oracle) passes both tabletop vial pick-and-place
  (`place_horizontal_error_mm=24.0029`, `place_base_height_error_mm=0.0007`,
  `upright_cosine=1.0`, `bilateral_support_ratio=1.0`, `max_pelvis_tilt_deg=13.3083`)
  and vial-into-tote insertion (`inside_cavity=True`, `radial_center_error_mm=54.0127`,
  `min_vial_edge_wall_clearance_mm=38.5203`, `upright_cosine=1.0`, `0`
  hand-table/hand-tote penetrations, `bilateral_support_ratio=1.0`,
  `max_pelvis_tilt_deg=13.7235`), while failing closed on truncated grasp and
  unrecoverable torso pushes. Stretch-goal unwelded bimanual `calibration_tote`
  vertical lifting and `+55 mm` lateral shift both pass all M17 + balance
  gates cleanly (`bilateral_support_ratio=1.0`, `max_pelvis_tilt_deg=10.5434`,
  `lift_end_clearance_mm=114.6876`, `shift_end_lateral_x_mm=93.8745`,
  `shift_min_upright_cosine=0.951023`, `settle_upright_cosine=1.0`, `0`
  hand-table penetrations) without physics shortcuts.
- **MuJoCo Studio & Cross-CPU Determinism:** Adds presets
  (`tactile_bimanual_tote`, `unwelded_pick_place`, `unwelded_vial_to_tote`,
  `unwelded_bimanual_tote`), live tactile centering + balance telemetry with
  `SimHistory` synchronization, and bit-for-bit identical JSON SHA-256 outputs
  across `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen` (`OPENBLAS_NUM_THREADS=1`).

## Milestone 19 Unwelded Disturbance Gauntlet, Chained Loaded-Tote Workflow & Dynamic Bipedal Stepping (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) simulations (built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`,
and distinct from owner-reviewed checks) extend unwelded floating-base
`416`-muscle control across three new opt-in tracks while preserving canonical
assets (`robots/anthro-01/model/*`), `OBS_DIM=1515`, `ACTION_DIM=416`,
`simulation_only: true`, `physical_operation_authorized: false`,
`manufacturing_release: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A (`tools/anthro/unwelded_manipulation_qp.py`, `--mode unwelded_gauntlet`):**
  A `16`-trial opt-in unwelded manipulation perturbation and mid-task horizontal
  torso-nudge gauntlet (`pelvis_weld_stand=False`, zero pelvis weld, zero
  external stabilizing wrenches, zero moving-object oracle, unrelaxed M15-M17
  thresholds) passes **13/13** in-envelope trials (`0` hand-table penetrations)
  across vial XY offsets (`+8/0 mm`, `-5/-4 mm`), mass (`0.95x`, `1.15x`),
  friction (`0.90x`, `1.05x`), mid-lift (`+40 N X`, `6.0 N*s`) and mid-transport
  (`-40 N X`, `-60 N Y` `9.0 N*s`) torso nudges, and combined `1.15x` heavy vial
  + mid-transport `+40 N X` nudges on both tabletop pick-and-place
  (`place_xy=21.73 mm`, `tilt=13.48 deg`) and vial-into-tote insertion
  (`tr_ret=0.954`, `tilt=13.89 deg`, upright inside cavity), while **3/3**
  fail-closed trials (`-320 N Y` `112 N*s` extreme push, `0.08x` ice friction,
  and truncated grasp) fail closed cleanly (`nan_free=True`).
- **Track B (`tools/anthro/unwelded_manipulation_qp.py`, `--mode unwelded_chained_suite`):**
  A single unbroken `25.11 s` dynamic unwelded rollout with zero simulation
  reset between stages (`pelvis_weld_stand=False`, `dynamic_props=True`, zero
  object welding or `qpos` rewrites) picks the `0.22 kg` vial, inserts it
  upright into the `1.20 kg` `calibration_tote`, transitions smoothly into
  bilateral tactile handle engagement on the now-loaded `1.42 kg` tote (free
  dynamic vial riding inside), lifts `100%` airborne (`153.99 mm` lift-end
  clearance, `+114.26 mm` min base-corner clearance), shifts laterally airborne
  (`+53.37 mm` shift-end X, `+86.86 mm` min base-corner clearance), lowers, and
  releases with **both** tote (`1.0` upright) and interior vial (`1.0` upright,
  inside cavity, tote-supported) settled cleanly, `0` hand-table penetrations,
  continuous bipedal balance (`min_com_z=0.8777 m`, `max_tilt=13.71 deg`,
  `bilateral_support_ratio=1.0`), and **2/2** truncated-stage fail-closed checks
  passing (`3/3` suite checks).
- **Track C (`tools/anthro/bipedal_step_qp.py`, `--mode unwelded_bipedal_step_suite`):**
  Dynamic unwelded `416`-muscle bipedal stepping strictly under
  `pelvis_weld_stand=False` and `-9.81 m/s^2` gravity (zero pelvis weld, zero
  external stabilizing wrenches, zero `qpos` rewrites) completes **4/4**
  alternating forward steps along `-Y` with verified simultaneous single-support
  swing-foot unloading (`0.0 N` min swing contact for `20-30` control steps per
  step, `stance_support_ratio=1.0`), positive swing-foot clearance
  (`10.31-23.26 mm`), forward pelvis/COM progress (`+0.427 m` / `+0.400 m`), and
  double-support quiet-standing recovery (`end_com_speed=0.0026 m/s`,
  `end_r/l_contact=461.4 / 349.5 N`), passes both a mid-swing single-support
  `+40 N X` (`6.0 N*s` at `1.85 s`) nudge (`+0.413 m` progress, `9.43 deg` max
  tilt) and a recovery-stance `+50 N X` (`7.5 N*s` at `7.8 s`) lateral
  disturbance test (`+0.426 m` progress), and fails closed on both tonic
  baseline collapse and `-340 N Y` (`119 N*s`) extreme pushes
  (`completed_steps=0`, `5/5` suite checks). Scope remains bounded to a slow
  flat-ground `4`-step straight walk (no continuous running, turning, or
  uneven-terrain claim).
- **MuJoCo Studio & Cross-CPU Determinism:** Adds one-click presets
  (`unwelded_chained_workflow`, `unwelded_bipedal_step`), live chained-stage,
  Stage 1 & 2 tactile/grasp, support-leg, swing-foot clearance (ImPlot), and
  pelvis-tilt telemetry synced across `SimHistory` pause/replay/scrub
  (`<= 1e-12` resume parity, exact `t = 0` harness parity), and bit-for-bit
  identical canonical JSON SHA-256 outputs across `PRESCOTT`, `Haswell`,
  `SkylakeX`, and `Zen` (`OPENBLAS_NUM_THREADS=1`). See
  [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md) for full
  metrics and hashes.

## Milestone 20 Yaw-Invariant Stepping, Zero-Reset Loco-Manipulation, Non-Biological Coverings & Moon/Mars Suite, and Colab A100 MJWarp RL (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) and `mujoco_warp` `4.1.0` simulations (built on
`MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed
checks) extend floating-base `416`-muscle control and neural RL across five
tracks while preserving canonical assets (`robots/anthro-01/model/*`),
`robots/anthro-01/coverings.json`, `robots/anthro-01/policies/smoke_untrained.json`,
`OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`, and
`BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Yaw-Invariant Stepping, Anti-Slip Stance-Width Preservation & Goal Arrival (`tools/anthro/bipedal_step_qp.py`, `--mode locomotion_v2_suite`, `8/8` PASS):**
  Heading-frame COM/GRF control (`wqp._det_dot` C-BLAS deterministic) with
  dual-phase double-support stance-width preservation passes `6`-step straight
  walking (`0.706 m` progress, `145.3 mm` end / `138.1 mm` min recover stance
  width), progressive `+25 deg`, `-25 deg`, and `-30 deg` yaw turns (`6/6`
  steps, `0.26-0.89 deg` yaw error, `128.1-155.1 mm` min recover stance width,
  `11.18 deg` max tilt), a mid-swing `+40 N X` (`6.0 N*s`) disturbed `-25 deg`
  turn (`6/6` steps, `1.54 deg` yaw error, `151.7 mm` min recover width),
  closed-loop `4`-step goal-directed arrival (`goal_xy_error_mm=20.06 mm`), and
  `2/2` fail-closed collapse checks (`tonic_baseline`, `-340 N Y` extreme push),
  while preserving bit-for-bit M19 regression determinism.
- **Track B -- Continuous Zero-Reset Walk-to-Workbench Loco-Manipulation (`tools/anthro/loco_manipulation_qp.py`, `--mode suite`, `7/7` PASS):**
  Under `pelvis_weld_stand=False`, `dynamic_props=True`, zero simulation reset
  between walking and manipulation (`bind_arrival_stance`), closed-loop
  neutral-thumb PD hold during approach walking, zero object welding/oracle,
  and `0` approach workbench contacts or hand-table penetrations, passes both
  tabletop pick-and-place (`100%/100%` lift/transport retention, `16.5 mm` peak
  slip, `24.0 mm` place XY, `11.29 deg` max tilt) and vial-into-tote cavity
  insertion (`100%/100%` retention, `18.2 mm` slip, upright inside cavity with
  `89.16 mm` min wall margin), plus both mid-lift and mid-transport `+40 N X`
  (`6.0 N*s`) torso-nudge recoveries (`100%/100%` retention) and `3/3`
  fail-closed checks (truncated walk, truncated grasp, extreme push).
- **Track E -- Non-Biological Physical Coverings & Earth/Mars/Moon Gravity Suite (`tools/anthro/env_covering_suite.py`, `--mode suite`, `22/22` PASS):**
  Evaluates `none`, `printed_polymer` (`+3.2 kg`), `printed_metal` (`+7.4 kg`),
  and additive simulation-only `elastomer_rubber` (`+4.2 kg`, compliant
  non-marking sole) across Earth (`1.000 g`), Mars (`0.378 g`), and Moon
  (`0.165 g`) with `geom_priority=1`, `hands_unobscured: true`, and explicit
  `bioprinted_skin` deferral (`ValueError`): passes all `12/12` standing
  balance cells, `5/5` Earth/Mars/Moon bipedal stepping trials (including `4/4`
  alternating lunar stepping at `0.165 g` with `0.263 m` progress and
  `10.15 deg` max tilt), `3/3` covering-loaded manipulation trials (`100%/100%`
  retention, `17.3-23.5 mm` place XY), and `2/2` fail-closed checks (lunar ice
  slip, Mars extreme push).
- **Track C -- Colab A100 MJWarp CUDA Benchmarks, DAgger/GPU PPO Engine & Promoted Standing Policy (`rl/`):**
  Adds `rl/distill_qp_policy.py`, `rl/mjwarp_vec_env.py`,
  `rl/train_mjwarp_ppo.py`, `--init-from-policy` / `--init-log-std` warm-start
  support across `rl/train_ppo.py` and `rl/train_rtx3080.ps1`, and
  `--gravity-g` / `--covering` flags in `rl/anthro_env.py` and
  `rl/batch_rollout.py`. Live Colab **NVIDIA A100-SXM4-80GB** benchmarks (`9.05`
  CU total spend across all campaigns) hit **`204,640.56 env_steps/s`
  (`409.28x` real-time, `overflow_bits=0`) at `nworld=1024`** with CUDA graphs
  (`3.11x` over eager CUDA). Distilled standing policy
  [`robots/anthro-01/policies/trained_stand_balance_colab.json`](robots/anthro-01/policies/trained_stand_balance_colab.json)
  (`128x128 -> 416`, `4.346e-6` stdlib/NumPy parity, pure JSON with zero QP at
  inference) was independently verified locally on float64 CPU: **`1000.0/1000`
  steps (`10.00 s`, `0` collapses, `min_com_z=0.9339 m`)**, **6/6** `50-60 N`
  4-direction push recoveries, and **4/4** Earth covering survival (`2/4`
  zero-shot Mars; Earth-only policy honestly drifts on Moon). Un-promoted
  bipedal walking candidates (`5.96 s` unaliased DAgger, `+0.277 m` MJWarp PPO
  progress, `3/4-4/4` collapsing before `7.2 s`) were honestly held back for
  Milestone 21.
- **Track D -- Studio Presets, Phased Multi-Task RL Roadmap, CI & 4-CPU Determinism:**
  Adds 3 floating-base Studio presets (`unwelded_yaw_turn`,
  `unwelded_walk_and_pick`, `unwelded_lunar_step`) bringing Studio to `15`
  presets with exact `t = 0` harness parity and `<= 1e-12` `SimHistory`
  scrub/resume parity, registers `tests/test_anthro_m20.py` in CI (`23` unit
  test modules), documents the phased M21-M23 RL task suite (sports with
  protective harness/court-safety modeling, kitchen/domestic tasks, and
  printable plastic/rubber/metal modular assembly -- wood removed,
  `bioprinted_skin` deferred) in
  [`docs/rl-task-suite-roadmap.md`](docs/rl-task-suite-roadmap.md), and
  verifies bit-for-bit identical 4-CPU `OPENBLAS_CORETYPE` SHA-256 outputs
  across `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`. See
  [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md) and
  [`rl/README.md`](rl/README.md) for full metrics and hashes.

## Milestone 21 Physical-First Sports Pilots, Safety Harness Rig & Colab GPU RL (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0`
(`Apache-2.0`) simulations (built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`,
and distinct from owner-reviewed checks) implement the Milestone 21 sports
safety pilot across five tracks while preserving canonical assets
(`robots/anthro-01/model/*`), `robots/anthro-01/coverings.json`,
`robots/anthro-01/policies/smoke_untrained.json`, `OBS_DIM=1515`,
`ACTION_DIM=416`, `simulation_only: true`,
`physical_operation_authorized: false`, `manufacturing_release: false`,
`protective_functions_qualified: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Reusable `SafetyHarnessRig` (`tools/anthro/safety_harness_rig.py`, `6/6` PASS):**
  Attaches a simulation-only overhead slack fall-arrest tether (`0.0 N` quiet
  standing tension, soft arrest `min_pelvis_z = 0.782 m` under `-340 N` push
  and `0.703 m` under tonic limp collapse, both `>= 0.60 m`), an anchored
  `0.30 kg` palm + `radius_r` forearm-cuff composite tennis racket
  (`priority=3` stringbed elasticity, `0` scrapes), non-marking
  `elastomer_rubber` court protection with live tangential shear/scuff
  monitoring (`bioprinted_skin` deferred with `ValueError`), major-DOF E-stop
  velocity monitoring, and `2/2` fail-closed checks (tether disabled collapse
  and unanchored racket release).
- **Track B -- Floating-Base 416-Muscle Soccer Goalie (`tools/anthro/soccer_goalie_qp.py`, `8/8` PASS):**
  Under `pelvis_weld_stand=False`, regulation `0.43 kg` (`r = 0.11 m`) soccer
  ball, `2.4 m x 1.8 m` goal at `y = +0.55 m`, and `SafetyHarnessRig`, passes
  **5/5** canonical `8-11 m/s` saves (center, left, right, low, high;
  `min_pelvis_z = 0.9398-0.9408 m`, `end_tilt = 4.10-5.24 deg`, `0.0 N`
  tether, `0` non-rubber floor contacts, `estop = None`), arrests an extreme
  dive (`min_pelvis_z = 0.6989 m >= 0.60 m`, `2526.19 N` peak tether), and
  passes `2/2` fail-closed checks (`tonic_limp_goalie` and wide `14 m/s` top
  corner).
- **Track C -- Floating-Base 416-Muscle Tennis Rally (`tools/anthro/tennis_rally_qp.py`, `7/7` PASS):**
  At `dt = 0.001 s` (`frame_skip = 10`) with ITF-calibrated `0.058 kg`
  (`r = 0.0335 m`) ball restitution (`1.4516 m` rebound from `2.54 m`,
  `e = 0.7522`), anchored `0.30 kg` racket, regulation `0.914 m` net at
  `y = -4.0 m`, and opponent court box (`x in [-2.5, +2.5], y in [-9.0, -4.5]`),
  passes forehand straight (`net_z = 2.290 m`, `land = [+1.843, -6.391]`),
  forehand crosscourt (`net_z = 2.655 m`, `land = [+1.349, -7.168]`), backhand
  (`net_z = 1.380 m`, `land = [-1.446, -4.745]`), a continuous `11.6 s`
  zero-reset **3-ball rally** (`3/3` clean returns, `0.0 N` tether,
  `clr = 575.2 mm`, `0` scrapes, `0` non-rubber contacts), and `2/2`
  fail-closed checks (tonic collapse tether arrest and unanchored racket
  release).
- **Track D -- Colab GPU Sports & Multi-Gravity RL (`rl/sports_env.py`, `rl/distill_sports_policy.py`, `3.92 CU` total spend):**
  Adds `AnthroSportsEnv` (`SPORTS_OBS_DIM = 1531`,
  `humanoid-robotics/anthro-sports-policy/1`, keeping canonical
  `OBS_DIM = 1515` untouched) and `F0`-weighted DAgger distillation. Two
  pure-JSON zero-QP neural policies passed independent local float64 CPU
  verification and were promoted:
  - [`robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json`](robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json)
    (`1515 -> 192 -> 192 -> 416`, `2.23 MB`, `8.145e-6` stdlib/NumPy parity):
    **12/12 PASS** across all `Earth (1.000 g) / Mars (0.378 g) / Moon (0.165 g)`
    x `4` non-biological coverings (`0` collapses across `4` parallel envs per
    cell, `1000/1000` `10.0 s` on Earth/Mars/Moon `none`,
    `min_com_z >= 0.9279 m`, inferring gravity purely from proprioception and
    foot touch sensors) plus **6/6** directional `55-60 N` Earth torso pushes.
  - [`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`](robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json)
    (`1531 -> 256 -> 256 -> 416`, `3.09 MB`, `3.129e-6` stdlib/NumPy parity):
    **10/10 PASS** (`5/5` canonical `8-11 m/s` saves + `5/5` unseen randomized
    saves, `end_tilt = 3.63-6.42 deg`, `min_pelvis_z >= 0.9398 m`, `0.0 N`
    tether, `0` non-rubber floor contacts across all 10 shots).
  - Un-promoted: `14`-round `bipedal_step` DAgger (`154,684` samples,
    `6.89 s` survival, `-0.612 m` drift) still collapsed before `7.2 s` and was
    honestly held back; neural tennis rally training remains follow-up work.
- **Track E -- Studio (`17` Presets), CI (`24` Modules), & 4-CPU Determinism:**
  Adds `unwelded_soccer_goalie` and `unwelded_tennis_rally` Studio presets with
  live safety-harness telemetry, exact `t = 0` harness parity, and `<= 1e-12`
  `SimHistory` scrub/resume parity, registers `tests/test_anthro_m21.py` in CI
  (`24` unit test modules), and verifies bit-for-bit identical 4-CPU
  `OPENBLAS_CORETYPE` SHA-256 outputs across `PRESCOTT`, `Haswell`, `SkylakeX`,
  and `Zen`. See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md)
  and [`rl/README.md`](rl/README.md) for full metrics and hashes.

## Milestone 22 Kitchen & Laundry Domestic Suite & Colab GPU Domestic RL (MuJoCo 4.1.0 Simulation Only)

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

- **Track A -- Floating-Base 416-Muscle Whole-Citrus Fruit Juicing (`tools/anthro/fruit_juicing_qp.py`, `6/6` PASS):**
  Under `pelvis_weld_stand=False` and `SafetyHarnessRig`, performs a zero-reset
  two-stage task: Stage 1 tactile whole-citrus pick from workbench staging into
  the press cup, transitioning without reset into Stage 2 bimanual base
  stabilization + toggle-cam rack-and-pinion press stroke. Passes nominal
  (`85.0 mL`, `45.74 N` crush, `0.99441` base upright, `4.586 deg` tilt,
  `0.0 N` tether, `0` finger pinches, `0` non-rubber floor contacts), perturbed
  offset/mass (`85.0 mL`, `53.60 N`, `5.242 deg` tilt), mid-press `+35 N` torso
  nudge (`85.0 mL`, `41.06 N`, `4.929 deg` tilt), `printed_polymer` covering
  (`44.48 mL`, `31.30 N`, `2.406 deg` tilt), and `2/2` fail-closed checks
  (missing fruit `0.0 mL` and tonic limp tether arrest at `0.65722 m`,
  `2098.28 N`).
- **Track B -- Floating-Base 416-Muscle Pancake Cooking (`tools/anthro/pancake_cooking_qp.py`, `6/6` PASS):**
  Under `pelvis_weld_stand=False` and `SafetyHarnessRig` with a pivoted batter
  ladle, elevated `z = 0.885 m` electric griddle + hot-zone hand-contact
  monitor, `0.12 kg` forearm-cuff beveled nylon spatula (zero weld to pancake),
  and adjacent ceramic `serving_plate`, passes nominal ladle pour + cook +
  flip-to-plate (`end_pancake_up_cos = -1.0000`, `end_on_plate = True`,
  `side_a = 6.462 s`, `tilt = 4.976 deg`, `0.0 N` tether, `0` hot contacts),
  two-sided griddle flip-and-cook (`end_pancake_up_cos = -0.9787`,
  `side_b = 2.882 s`, `0` hot contacts), perturbed offset/mass (`-1.0000`,
  `end_on_plate = True`), mid-flip `+35 N` torso nudge (`-1.0000`,
  `end_on_plate = True`, `0` hot contacts), and `2/2` fail-closed checks
  (`489` detected hot-zone contacts on intentional probe; tonic limp tether
  arrest at `0.65918 m`, `2030.95 N`).
- **Track C -- Two-Tier Floating-Base 416-Muscle Laundry Handling (`tools/anthro/laundry_handling_qp.py`, `6/6` PASS):**
  Under `pelvis_weld_stand=False`, `SafetyHarnessRig`, and a 3D-printable
  passive 3-wing geared folding board (zero motors, zero wrist/garment welds --
  100% bare-hand contact physics) beside `laundry_basket`, passes Tier 1
  4-panel hinged garment folding (`min_folded_area_ratio = 0.0637`,
  `end_in_basket_fraction = 1.0`, `tilt = 6.765 deg`, `0.0 N` tether,
  `floor_drop = False`), Tier 1 perturbed offset/friction (`0.0581`, `1.0` in
  basket), **Tier 2 genuine MuJoCo `4.1.0` `6x6 <flexcomp>` deformable cloth
  (`36` vertices)** (`min_folded_area_ratio = 0.3010`,
  `end_in_basket_fraction = 1.0` (`36/36` vertices!), `tilt = 5.642 deg`,
  `0.0 N` tether), **explicit `mujoco_warp 4.1.0` `<flexcomp>` capacity gate**
  (`nworld = 2`, `nflex = 1`, `nflexvert = 36`, `max_nacon = 108 < 450`,
  `max_nefc = 284 < 2200`, `overflow_bits = 0`, `nan_free = True`), and `2/2`
  fail-closed checks.
- **Track D -- Domestic Gymnasium Env & Colab GPU DAgger Exploration (`rl/domestic_env.py`, `rl/distill_domestic_policy.py`, `7.88 CU` total spend, `0` promoted):**
  Adds `AnthroDomesticEnv` (`DOMESTIC_OBS_DIM = 1531`,
  `humanoid-robotics/anthro-domestic-policy/1`, keeping canonical
  `OBS_DIM = 1515` untouched) and balanced-`F0` DART + DAgger distillation with
  `_a_prev = ctrl` sync and `1e-2` `obs_std` floor. On Colab **NVIDIA L4** /
  **A100**, zero-QP `384x384x256 -> 416` neural policies achieved the first
  closed-loop floating-base domestic manipulation passes -- `pancake_cooking`
  (`82,462` samples, `3/3` upright with `0.0 N` tether and `0` hot contacts
  across Rounds 6-12; `1/3` full pass on `mid_flip_torso_nudge_recovery` with
  `+35 N` nudge, `end_pancake_up_cos = -1.0000`, `end_on_plate = True`) and
  `laundry_handling` (`63,428` samples; `1/2` full pass on Tier 1 nominal with
  `end_in_basket_fraction = 1.0`, `min_folded_area_ratio = 0.4211`,
  `tilt = 3.613 deg`, `0.0 N` tether) -- while `fruit_juicing` (`63,143`
  samples, `2.18e-6` parity) loaded fruit into the press cup on perturbed eval
  but hit tether arrest (`0/3`). Because none reached our strict `100%`
  multi-trial float64 + `< 1e-5` parity promotion bar, **zero** domestic neural
  policies were promoted into `robots/anthro-01/policies/domestic/`.
- **Track E -- Studio (`20` Presets), CI (`25` Modules), & 4-CPU Determinism:**
  Adds `unwelded_fruit_juicing`, `unwelded_pancake_cooking`, and
  `unwelded_laundry_handling` Studio presets with live domestic telemetry,
  exact `t = 0` harness parity, and `<= 1e-12` `SimHistory` scrub/resume
  parity, registers `tests/test_anthro_m22.py` in CI (`25` unit test modules),
  and verifies bit-for-bit identical 4-CPU `OPENBLAS_CORETYPE` SHA-256 outputs
  across `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen` for Track A, Track B,
  Track C Tier 1, and Track C Tier 2 `<flexcomp>`. See
  [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md) and
  [`rl/README.md`](rl/README.md) for full metrics and hashes.

## Milestone 23 Printable-Material Modular Assembly, Non-Destructive Sapling Planting & Decoupled Colab GPU RL (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) and `mujoco_warp` `4.1.0` simulations (built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) complete the Milestone 23 printable-material modular habitat assembly, non-destructive sapling planting, and block-diagonal decoupled RL architecture across five tracks while preserving canonical assets (`robots/anthro-01/model/*`), `robots/anthro-01/coverings.json`, `robots/anthro-01/policies/smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, and `BG-001..BG-015` `UNRESOLVED` (strictly printable/modular materials only, `WOOD_USED = False`, `WOOD_CUTTING_USED = False`, `bioprinted_skin` deferred):

- **Track A -- Floating-Base 416-Muscle Printable-Material Modular Habitat Assembly (`tools/anthro/modular_plastic_assembly_qp.py`, `8/8 + MJWarp` PASS):**
  Under `pelvis_weld_stand=False` and `SafetyHarnessRig` (zero wood, zero tree cutting, zero lumber), assembles a 3D-printed polymer wall/frame module (`1.20-1.80 kg`) with compliant elastomer/rubber gaskets and a low-CoM steel-base captive alignment pin (`0.18 kg`) using a zero-reset Pin-First -> Panel-Second workflow across `8/8` trials plus `mujoco_warp 4.1.0`: nominal Earth (`4.909 mm` panel XY, `0.631 mm` Z, `0.99999` panel & pin upright, `13.979 mm` pin bore XY, `2.379 deg` tilt, `0.0 N` tether), heavy `1.80 kg` polymer panel (`1.342 mm` XY, `2.350 deg` tilt, `0.0 N` tether), perturbed `+4/-3 mm` + `30 N` mid-carry nudge (`4.048 mm` XY, `12.984 mm` pin bore, `2.190 deg` tilt, `0.0 N` tether), Mars `0.378 g` + `printed_polymer` (`5.025 mm` XY, `0.882 deg` tilt), Moon `0.165 g` + `elastomer_rubber` (`6.034 mm` XY, `0.784 deg` tilt), zero-reset 4-step `walk_to_jig` loco-assembly (`4.016 mm` XY, `4.991 deg` tilt, `0.0 N` tether), `2/2` fail-closed checks (tonic limp tether arrest at `0.65722 m`, `2098.28 N`; obstructed slot rejected at `37.241 mm` XY / `76.403 mm` Z), and `mujoco_warp` zero-overflow gate (`nworld=2`, `max_nacon=48 < 256`, `max_nefc=193 < 1200`, `overflow_bits=0`, `nan_free=True`).
- **Track B -- Floating-Base 416-Muscle Non-Destructive Sapling Planting (`tools/anthro/sapling_planting_qp.py`, `6/6` PASS):**
  Strictly non-destructive nursery stewardship (`WOOD_CUTTING_USED = False`, `NON_DESTRUCTIVE_STEWARDSHIP = True`): performs Stage 1 tactile 5-finger pickup & upright seating of a `0.18 kg` potted nursery sapling rootball plug into a compliant soil planter box, followed by zero-reset Stage 2 controlled knee-flexion crouch (`>= 12 mm`), gentle bilateral soil-collar tamping (both left & right real MuJoCo contact substeps logged & bounded), and upright recovery (`<= 22 mm`). Passes nominal Earth (`22.644 mm` XY, `1.00000` upright, `12.656 mm` crouch, `42/195` L/R tamp substeps, `32.45 N` peak tamp, `6.132 deg` tilt, `0.0 N` tether), perturbed+wet `1.15x` rootball (`23.753 mm` XY, `13.510 mm` crouch, `6.421 deg` tilt), Mars greenhouse `0.378 g` + `printed_polymer` (`32.163 mm` XY, `12.277 mm` crouch, `2.439 deg` tilt), mid-tamp `+30 N` torso nudge (`22.644 mm` XY, `151/131` L/R tamp, `6.783 deg` tilt), and `2/2` fail-closed checks (tonic limp tether arrest at `0.63754 m`, `2125.25 N`; blocked cavity rejected cleanly).
- **Track C -- Block-Diagonal Decoupled Actor (`rl/decoupled_actor.py`), Assembly RL (`rl/assembly_env.py`, `rl/distill_assembly_policy.py`), & Colab L4 GPU Campaigns (`7.89 CU` total spend, `0` promoted):**
  Introduces `DecoupledAnthroMLP` separating the `290` Leg+Trunk balance muscles from the `126` Arm+Hand manipulation muscles and packing them block-diagonally (`max_offdiag = 0.0`, `strictly_block_diagonal = True`) into standard 2-hidden-layer JSON policies (`< 5e-6` stdlib-vs-NumPy float32 parity at `192+192`, fixing M22's `1.2e-5-1.4e-5` 3-layer parity barrier). Across Colab **NVIDIA L4** (`12` CPUs, `7.89 CU` total spend from `2,446.29` to `2,438.40 CU`, `0` active sessions verified), decoupled zero-QP policies achieved `2/3` full local float64 passes on `pancake_cooking` (`nominal` & `+35 N` nudge both `-1.0000` on plate, `3/3` upright `0.0 N` tether across Rounds 4-12, `0` hot contacts, `2.56e-6` parity -- doubling M22's `1/3`), `3/3` upright `0.0 N` tether across Rounds 4-11 on `modular_plastic_assembly` with `+30 N` nudge full pass (`3.281 mm` XY, `7.798 deg` tilt, `1.76e-6` parity; plus `3.122 mm` nominal pass & `2/3` peak Colab pass on the `192+224` run), `1/2` pass on `laundry_handling` (`1.0` in basket, `0.4197` fold ratio, `2.78e-6` parity), and `401k`-step `mujoco_warp 4.1.0` GPU PPO at `12,312 phys/s` (`overflow_bits=0`, `5.61e-6` parity) on `bipedal_step`. Under our strict `100%` multi-trial float64 + `< 1e-5` parity promotion gate, **zero** candidates were promoted into `robots/anthro-01/policies/`.
- **Track D & E -- Studio (`22` Presets), CI (`26` Modules), & 4-CPU Determinism:**
  Adds `unwelded_modular_assembly` and `unwelded_sapling_planting` Studio presets (`22` total) with live assembly/planting telemetry, exact `t = 0` harness parity, and `<= 1e-12` `SimHistory` scrub/resume parity, adds `workbench_reach_qp.py` CLI dispatchers, registers `tests/test_anthro_m23.py` in CI (`26` unit test modules), and verifies bit-for-bit identical 4-CPU `OPENBLAS_CORETYPE` SHA-256 outputs across `PRESCOTT`, `Haswell`, `SkylakeX`, and `Zen`. See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md) and [`rl/README.md`](rl/README.md) for full metrics and hashes.

## Milestone 24 Recurrent Decoupled GRU RL (2 Promoted Zero-QP Policies) & Compact Showcase Clips (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** GPU campaigns (about `5.5 CU` estimated from L4 runtime across Campaigns 6A and 6B; account balance delta `6.21 CU` from `2,438.40` to `2,432.19 CU`, possibly including a concurrent foreign session; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) introduce the recurrent block-diagonal **`DecoupledAnthroGRU`** actor, promote the repository's **first two `100%`-passing zero-QP floating-base 416-muscle manipulation policies**, and export a compact `<= 250 KiB` showcase motion-clip bundle strictly inside `humanoid-robotics` while preserving all canonical assets, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Residual-Skip `DecoupledAnthroGRU` (`rl/recurrent_actor.py`) & Two Promoted Zero-QP Manipulation Policies:**
  Implements pure-stdlib + NumPy + PyTorch block-diagonal recurrent actors (`schema: "humanoid-robotics/anthro-recurrent-policy/1"`, `290` Leg+Trunk balance GRU + `126` Arm+Hand manipulation GRU with reactive residual skip `y = head(e_t + g_t)`, full-episode carried-state truncated BPTT in `rl/distill_assembly_policy.py`, `rl/distill_domestic_policy.py`, and `rl/distill_qp_policy.py`, and `< 1e-5` 16-step sequential 3-way parity). Following Campaign 6A (`128+128` vanilla GRU ablation) and Campaign 6B (`192+192` residual-skip GRU + aligned perturbation coverage), two candidates passed our strict **`100%` independent local float64 CPU multi-trial + `< 1e-5` 16-step parity gate** and were promoted with paired `_parity_fixture.json` files:
  - **`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`** (`5.74 MiB`, `2.712e-6` 16-step parity): **`3/3` (`100%`) local float64 canonical zero-QP pass** across `nominal_earth` (`5.093 mm` XY, `0.99999` upright, `180.70 mm` lift, `7.511 deg` tilt, `0.0 N` tether), `perturbed_nudge` `+30 N` (`4.619 mm` XY, `7.233 deg` tilt, `0.0 N` tether), and `heavy_1p8kg` (`4.085 mm` XY, `7.961 deg` tilt, `0.0 N` tether; `0` non-rubber floor contacts). Held-out robustness (report-only, `seed=9001`): `4/12` full pass (`12/12` upright `0.0 N` tether).
  - **`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`** (`5.74 MiB`, `2.146e-6` 16-step parity): **`2/2` (`100%`) local float64 canonical zero-QP pass** across `tier1_hinged_unfold_twofold_and_basket` (`1.0` in basket, `0.0296` fold ratio, `5.671 deg` tilt, `0.0 N` tether) and `tier1_perturbed_offset_and_friction` (`1.0` in basket, `0.3216` fold ratio, `6.230 deg` tilt, `0.0 N` tether; `0` floor drops). Held-out robustness (report-only, `seed=9001`): `1/12` full pass (`6/12` upright `0.0 N` tether).
  - **Honest non-promoted boundaries:** `pancake_cooking` (`3/3` upright `0.0 N` tether, `1/3` pass, `4.649e-6` parity) and `bipedal_step` (`4.817 s` local / `4.953 s` Colab survival with `+0.541 m` progress, `3/3` collapsed before `7.2 s`, `2.861e-6` parity) did not reach `100%` and were NOT promoted.
- **Track B -- Compact M21-M24 Showcase Motion Clip Bundle (`tools/anthro/export_showcase_clips.py`, `robots/anthro-01/showcase/motion-clips.json`, `<= 250 KiB`):**
  Exports **9/9 passing floating-base clips** (`3` promoted zero-QP neural: `soccer_goalie_save`, `laundry_handling_gru`, `modular_plastic_assembly_gru` + `6` deterministic QP references including `tennis_rally_return`, `fruit_juicing_press`, `pancake_cooking_flip`, `laundry_handling_fold` on `6x6 <flexcomp>`, `modular_plastic_assembly` Pin+Panel, and `sapling_planting_tamp`) packed via quantized `int16` base64 (`167,633` bytes / `163.70 KiB`, `88,367` bytes headroom below `250 KiB`, max quantization error `3.47e-5` rad/m, pure-stdlib validation) ready for future `living-settlement-sim` Integration Pulses.
- **Track C -- CI (`27` Modules):** Registers `tests/test_anthro_m24.py` in `.github/workflows/ci.yml` (`27` standalone unit test modules) and updates `tests/test_anthro_m22.py` and `tests/test_anthro_m23.py` to validate both stateless and recurrent promoted policies end-to-end. See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 25 MuJoCo Studio Zero-QP Recurrent Playback, Unseen Held-Out Promotion Gate & First Full-Cycle 7.2 s Neural Bipedal Locomotion GRU (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** GPU campaigns (`12.11 CU` total account balance delta from `2,426.78` to `2,414.67 CU` across Campaigns 7A, 7B, 7C probe, and 7C-v2; `12.30 CU` runtime-estimated across L4 sessions, well under the `40 CU` budget; `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) deliver live zero-QP recurrent GRU playback in MuJoCo Studio, an unseen `seed=9001` held-out perturbation promotion gate, and the repository's **first promoted full-cycle `7.2 s` floating-base 416-muscle zero-QP bipedal walking GRU policy** while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track 0 -- Unseen Held-Out Evaluator (`rl/heldout_eval.py`) & Fail-Closed Promotion CLI (`tools/anthro/promote_recurrent_policy.py`):**
  Adds a deterministic pure-stdlib perturbation generator (`seed=9001`, disjoint from training and round-selection seeds) plus parallel float64 CPU evaluation across all `6` tasks (`12` unseen trials each) and a fail-closed promotion gate requiring pure ASCII, zero host paths, all safety markers, `< 1e-5` 16-step sequential float32 stdlib-vs-NumPy parity, `100%` canonical pass, and `>= 9/12` unseen `seed=9001` held-out pass. Benchmarking all `6` deterministic QP teachers on `seed=9001` established the exact teacher ceilings (`bipedal_step`: `12/12`, `laundry_handling`: `12/12`, `tennis_rally`: `12/12`, `pancake_cooking`: `5/12`, `sapling_planting`: `5/12`, `modular_plastic_assembly`: `2/12`).
- **Track A -- MuJoCo Studio Zero-QP Recurrent GRU Playback (`25` Presets, `0.000e+00` Scrub/Resume Parity):**
  Extracts single-source-of-truth runtime observation builders (`rl/neural_obs.py`: `AssemblyObsBuilder`, `LaundryObsBuilder`, `PancakeObsBuilder`, `BipedalObsBuilder`) shared between Studio and `export_showcase_clips.py`, adds `tools/anthro/studio/neural_task_controller.py` (`NeuralTaskController`), and wires three one-click zero-QP Studio presets (`unwelded_bipedal_step_neural`, `unwelded_laundry_handling_neural`, `unwelded_modular_assembly_neural`) with `NEURAL GRU (zero-QP)` HUD badges and exact `0.000e+00` (`<= 1e-12`) on-grid and mid-hold `SimHistory` scrub/resume parity (preserving `SIMULATION ONLY / smoke_untrained` first in policy discovery).
- **Track B -- Colab L4 RL Campaigns & First Promoted Full-Cycle `7.2 s` Neural Bipedal Walk GRU:**
  Upgrades all recurrent distillers (`rl/recurrent_actor.py`, `rl/distill_qp_policy.py`, `rl/distill_domestic_policy.py`, `rl/distill_assembly_policy.py`, `rl/distill_sports_policy.py`) with transition-weighted BPTT, rescue-handoff DAgger, round-selection held-out checks (`seed + 5000`), and anchor-preserving episode buffers (`cap=400`/`300`, `ep_batch=16`).
  - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_gru_colab.json`, `8.6 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `4.888e-6` 16-step parity):** Independent local float64 CPU verification via `promote_recurrent_policy.py` passed **`3/3` (`100%`) canonical (`7.20 s`, `0` collapses, `+0.3881 m` mean forward progress, `7.73 deg` mean max tilt, `min_pelvis_z = 0.9293 m`)** and **`12/12` (`100%`) unseen `seed=9001` held-out perturbation trials** (including `10-25 N` mid-stride torso pushes: all `12/12` survived full `7.20 s`, `+0.114` to `+0.374 m` progress, `7.74-11.68 deg` max tilt, `min_pelvis_z = 0.9281-0.9327 m`).
  - **Honest Non-Promoted Candidates (Held Back by Strict `>= 9/12` Gate):** `pancake_cooking` (Campaign 7A `s27`) achieved the **first-ever `3/3` (`100%`) canonical zero-QP pancake flip** (`end_pancake_up_cos = -1.0`, `end_on_plate = True`, `0.0 N` tether, `0` hot-zone contacts, `3.81e-6` parity; `12/12` upright `0.0 N` tether on `seed=9001`) but was held back at `2/12` held-out (vs `5/12` QP teacher ceiling); `laundry_handling` (Campaign 7C-v2 `s26`) jumped `5x` over M24 on `seed=9001` (`1/12 -> 5/12`, `9/12` upright `0.0 N` tether, `7/12` in basket, `2/2` canonical, `4.53e-6` parity) and was held back at `5/12 < 9`; `sapling_planting` (Campaign 7A `s26`) reached `2/3` upright `0.0 N` tether (`1650/1650` steps, `4.84 deg` tilt, `0/3` pass, `3.04e-6` parity); `tennis_rally` (Campaigns 7A and 7C-v2 `s28`) stayed at `0/3` (`1.54e-6` parity, rapid swing torque spikes).
- **Track C -- 10-Clip Showcase Bundle (`<= 250 KiB`) & CI (`28` Modules):**
  Adds `bipedal_step_gru` to `robots/anthro-01/showcase/motion-clips.json` (**`10/10` passing floating-base clips**, `4` promoted zero-QP neural + `6` QP references, **`183,752` bytes / `179.45 KiB <= 250 KiB`**, `72,248` bytes headroom, max quantization error `3.47e-5` rad/m) and registers `tests/test_anthro_m25.py` in `.github/workflows/ci.yml` (`28` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 26 Physics-Informed ML, Adaptive Teachers & Promoted Lunar (0.165 g) Zero-QP Bipedal Walk GRU (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** + **Tesla T4 High-RAM** GPU campaigns (`34.44 CU` total account balance delta from `2,413.08` to `2,378.64 CU` across Campaigns 8A-8K, strictly below the `45 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) introduce physics-informed analytical calculations and GPU muscle-torque consistency losses, opt-in obs-consistent closed-loop adaptive QP teachers, and promote the repository's **first reduced-gravity Lunar (`0.165 g`) zero-QP full-cycle `7.2 s` floating-base 416-muscle bipedal walking GRU** while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

- **Track A -- Physics-Informed ML Utilities (`rl/physics_ml_utils.py`) & Adaptive QP Teachers:**
  Adds pure-stdlib analytical solvers (`compute_pancake_flip_kinematics`, `compute_froude_gravity_cadence`, `compute_zmp_margin_2d`) plus MuJoCo `4.1.0` musculotendon moment-arm torque operators (`build_muscle_torque_operator`: unit-RMS normalized `T_bal (290, 46)` and `T_man (126, 76)` wired into `DecoupledGRUSequenceTrainer` and all four distillers with zero runtime inference overhead). Adds opt-in (`use_initial_pose_feedback: bool = False`, preserving M22/M23 canonical trials 100%) obs-consistent closed-loop adaptation raising `seed=9001` teacher ceilings on `pancake_cooking` (`5/12 -> 8/12`), `modular_plastic_assembly` (`2/12 -> 4/12`), and `fruit_juicing` (`8/12`, added to `rl/heldout_eval.py` as task #7 alongside `multigravity_bipedal_specs`), plus `12/12` Froude-scaled Mars (`0.378 g`) and Moon (`0.165 g`) bipedal QP teachers.
- **Track B -- Colab GPU Campaigns & Promoted Lunar (`0.165 g`) Zero-QP Bipedal Walk GRU:**
  Upgrades all recurrent distillers with Froude-scaled planetary rescue windows (`rescue_steps=100-120`), low-g DAgger floor (`beta_min=0.14`), exact zero-noise Studio anchoring (`ep_i < 2`), and a tightened planetary uprightness gate (`min_pelvis_z >= 0.80 m` and `max_tilt <= 25.0 deg`, preventing slow-motion reduced-gravity tips from slipping past `pz < 0.45 m`), plus `--gravity-g` support in `tools/anthro/promote_recurrent_policy.py`.
  - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json`, `8.6 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `3.185e-6` 16-step parity):** Independent local float64 CPU verification via `promote_recurrent_policy.py --gravity-g 0.165` passed **`3/3` (`100%`) canonical (`7.20 s`, `0` collapses, including exact zero-noise Studio `ep=0`: `mean_max_tilt=9.705 deg`, `min_pelvis_z=0.9192 m`, `mean_forward_progress=+0.2046 m`)** and **`10/12` (`83.3% >= 9/12`) unseen `seed=9001` held-out** under the tightened uprightness gate (`11/12` full `7.20 s` survival across pushed lunar trials).
  - **Honest Non-Promoted Progress (Held Back by Strict `>= 9/12` + `100%` Canonical Gate):** `bipedal_step` Mars (`0.378 g`) reached `8/12` strict upright (`11/12` full `7.20 s` survival on v3; `7.13 s` canonical mean, `+0.347 m` on v4); `tennis_rally` jumped from `0/12` (`~2050 N` tether) in M25 to **`6/12` (`50%`) unseen `seed=9001`** (`12/12` struck, `11/12` over net, `12/12` `0.0 N` tether, `2/3` canonical on v6); `pancake_cooking` reproduced `3/3` (`100%`) canonical flip (`0.0 N` tether, `2/12` held-out on v3; `4/6` selection held-out on v4); `modular_plastic_assembly` (`3/12`), `laundry_handling` (`4/12`), `fruit_juicing` (`0/3`), and `sapling_planting` (`0/3`) remained below `>= 9/12` (leaving all M24/M25 promoted policies intact).
- **Track C -- Studio (`26` Presets), 11-Clip Showcase Bundle (`<= 250 KiB`), & CI (`29` Modules):**
  Fixes `PancakeObsBuilder` griddle Z detection and adds `FruitJuicingObsBuilder` and `TennisObsBuilder` in `rl/neural_obs.py`; wires `unwelded_lunar_step_neural` (`physics_unwelded_lunar_step_neural`, `0.165 g`, `min_pz=0.9192 m`, `max_tilt=11.58 deg`, `fwd=+0.1204 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume parity) into MuJoCo Studio (`26` presets total); adds `bipedal_step_moon_gru` to `robots/anthro-01/showcase/motion-clips.json` (**`11/11` passing floating-base clips**, `5` promoted zero-QP neural + `6` QP references, **`199,900` bytes / `195.21 KiB <= 250 KiB`**, `56,100` bytes headroom, max quantization error `3.47e-5` rad/m); and registers `tests/test_anthro_m26.py` in `.github/workflows/ci.yml` (`29` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 27 Martian (0.378 g) Bipedal GRU Triad Completion, Window-Weighted BPTT & Hierarchical 2-Skill Architecture (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **Tesla T4 High-RAM** GPU campaigns (`16.04 CU` total account balance delta from `2,378.64` to `2,362.60 CU`, including `~1.5 CU` from an unrelated concurrent session on the shared account; `~14.5 CU` M27 runtime spend, well below the `45 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) complete the Earth/Mars/Moon zero-QP neural bipedal walking triad, add phase/window-weighted BPTT and the hierarchical 2-skill recurrent GRU schema, and extend MuJoCo Studio, the compact showcase bundle, and CI while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..015` `UNRESOLVED`:

- **Track A -- Per-Step Window-Weighted BPTT & Hierarchical 2-Skill Recurrent GRU (`rl/recurrent_actor.py`):**
  Adds `ep_step_weights` to `DecoupledGRUSequenceTrainer.train_episodes` (composing cleanly with `transition_weight` at zero runtime inference overhead) and implements schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1` (`CompiledHierarchicalRecurrentPolicyNumpy`, pure-stdlib inference, cross-handoff `16`-step parity `[handoff_step - 8 .. handoff_step + 7]`, and `0.000e+00` cross-handoff `capture_state`/`restore_state` scrub/resume parity). Extends `rl/distill_qp_policy.py` (`--late-window-weight`, `--lr-decay`, `20%` per-round `beta=1.0` planetary teacher anchors), `rl/distill_sports_policy.py` (`--strike-window-weight` with `1.2x` backhand emphasis, `--lr-decay`, `--ep-batch-size`, `--beta-min`), `rl/distill_domestic_policy.py` (`--flip-window-weight`, `--hierarchical` 2-stage `fruit_juicing`), `rl/distill_assembly_policy.py` (exact `1650`-step `sapling_planting` horizon + `--hierarchical` 2-stage distillation), `rl/neural_obs.py` (`FruitJuicingObsBuilder` `FRUIT_HALF_CYL_M` cup-bounds alignment), and `rl/heldout_eval.py` (`_compile_retry`).
- **Track B -- Colab T4 GPU Campaigns & Promoted Mars (`0.378 g`) Zero-QP Bipedal Walk GRU (Completing the Earth/Mars/Moon Triad):**
  - **Promoted Policy (`robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json`, `8.59 MiB`, paired `_parity_fixture.json`, `256+256` Residual-Skip `DecoupledAnthroGRU`, `1515 -> 416`, `5.126e-6` 16-step parity):** Trained with `--late-window-weight 2.2`, `20%` clean teacher anchors, and `lr_decay = 0.88` over `20` rounds (`187,027` teacher samples). Independent local float64 CPU verification via `promote_recurrent_policy.py --gravity-g 0.378` passed **`3/3` (`100%`) canonical (`7.20 s`, `0` collapses, including exact zero-noise Studio `ep=0`: `mean_max_tilt=5.482 deg`, `min_pelvis_z=0.9279 m`, `mean_forward_progress=+0.2874 m`)** and **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** under the strict planetary uprightness gate (`min_pelvis_z >= 0.80 m`, `max_tilt <= 25 deg`), completing the Earth (`1.000 g`, `12/12`, M25) / Mars (`0.378 g`, `9/12`, M27) / Moon (`0.165 g`, `10/12`, M26) zero-QP neural walking triad with zero demotion of M24-M26 promoted policies.
  - **Honest Non-Promoted Breakthroughs (Held Back by Strict `>= 9/12` + `100%` Canonical Gate):** `pancake_cooking` with `--flip-window-weight 4.0` jumped from `0/12` (M24) / `2/12` (M26) to **`4/12` (`33.3%`) unseen `seed=9001`** (`2/3` canonical, `3/3` upright `0.0 N` tether, `1.973e-6` parity; teacher ceiling `8/12`); `tennis_rally` strike-weighted (`v8`) and full-BPTT `chunk_len=300` (`v10`) lifted backhand from `0/4 -> 2/4` plus canonical backhand pass while matching **`6/12` (`50%`) unseen `seed=9001`** (`12/12` struck, `12/12` `0.0 N` tether, `2/3` canonical, `1.91e-6` / `4.74e-6` parity; missed forehands `5-73 cm` wide in `+x`); hierarchical 2-skill (`handoff_step=1070`) unlocked **`3/3` upright Stage-1** on `fruit_juicing` (`2.91-4.36 deg` tilt, `0.0 N` tether, `2.79e-6` parity) and **`2/3` full `16.5 s` (`1,650`-step) end-to-end zero-QP uprightness + crouch + tamping** on `sapling_planting` (`5.63 deg` tilt, `0.0 N` tether, `4.77e-6` cross-handoff parity; single-hand pinch missed `2.8 cm` stem by `~2-3 cm`).
- **Track C -- Studio (`27` Presets), 12-Clip Showcase Bundle (`<= 250 KiB`), & CI (`30` Modules):**
  Wires `unwelded_martian_step_neural` (`physics_unwelded_martian_step_neural`, `0.378 g`, Studio `7.20 s` rollout `min_pz=0.9328 m`, `max_tilt=5.31 deg`, `fwd=+0.355 m`, `0.000e+00` on-grid and mid-hold `SimHistory` scrub/resume parity) into MuJoCo Studio (`27` presets total) alongside hierarchical 2-skill support in `NeuralTaskController`; adds `bipedal_step_mars_gru` to `robots/anthro-01/showcase/motion-clips.json` (**`12/12` passing floating-base clips**, `6` promoted zero-QP neural + `6` QP references, **`216,051` bytes / `210.99 KiB <= 250 KiB`**, `39,949` bytes headroom, max quantization error `3.47e-5` rad/m); and registers `tests/test_anthro_m27.py` in `.github/workflows/ci.yml` (`30` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 28 Promoted Tennis Rally GRU, Pancake 7/12 Advance, Studio Preset #28 & 13-Clip Showcase Bundle (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** GPU campaigns (`14.49 CU` total account balance delta from `2,362.42` to `2,347.93 CU` across Campaigns 10A `4.00 CU`, 10C `5.77 CU`, and 10B `4.72 CU`, well below the `45.00 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) promote the repository's **first zero-QP floating-base 416-muscle tennis rally recurrent GRU**, advance `pancake_cooking` to `7/12` unseen held-out, and expand MuJoCo Studio (`28` presets), the compact showcase bundle (`13/13` clips), and CI (`31` modules) while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Center-Court Tennis Teacher, Distiller Upgrades & Promoted Tennis Rally GRU (`trained_tennis_rally_gru_colab.json`):**
  Adds opt-in center-court aiming (`aim_center_court: bool = False`, leaving default M21 `run_tennis_rally_suite()` `7/7` untouched) to `tools/anthro/tennis_rally_qp.py` (`3/3` canonical centered + `12/12` `seed=9001`), upgrades `rl/distill_sports_policy.py` (`--aim-center-court`, balanced 1/3 FH-ST / 1/3 FH-CC / 1/3 BH sampling aligned with `rl/heldout_eval.py`, all-3-stroke clean `beta=1.0` canonical anchors `ep_i < 4`, `min_stop_round`), fixes `TennisObsBuilder` default `launch_time_s = 0.80` + scrub-safe `ball_contacted` tracking in `rl/neural_obs.py`, fixes `best_eval` reporting in `rl/distill_qp_policy.py`, and adds `--pinch-window-weight`, `--ep-batch-size`, `--stage1-gru-dim`, and `--stage1-gate-min` to `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`.
  - **Promoted Policy (`robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json`, `6,022,728 B` / `5.74 MiB`, paired `_parity_fixture.json`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_qp_tennis_rally_gru_colab_m28"`, `5.841e-6` fixture / `5.858e-6` promotion-gate 16-step parity):** Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py` passed **`3/3` (`100%`) canonical (`forehand_straight_return` `[1.658, -4.658]` `net_z=1.629 m` `2.81 deg`, `forehand_crosscourt_return` `[1.057, -4.753]` `net_z=1.943 m` `4.27 deg`, `backhand_return` `[0.062, -5.022]` `net_z=1.294 m` `4.89 deg`)** and **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** (`3/4` FH-ST, `3/4` FH-CC, `3/4` BH; `12/12` struck, `12/12` `0.0 N` tether, `0` racket scrapes, `0` non-rubber floor contacts, `min_pelvis_z >= 0.9358 m`, `max_tilt = 11.10 deg`) with zero demotions of M24-M27 promoted policies.
  - **Honest Non-Promoted Manipulation Findings (Held Back by Strict `>= 9/12` Gate):** `pancake_cooking` (Campaign 10A) jumped from `4/12` (M27) to **`3/3` (`100%`) canonical + `7/12` (`58.3%`) unseen `seed=9001`** (`87.5%` of the `8/12` adaptive teacher ceiling; `12/12` `0.0 N` tether, `0` hot contacts, `0` drops, `6.944e-6` parity; even passed `#11` where the teacher failed) and was held back at `7/12 < 9/12`. Hierarchical `fruit_juicing` and `sapling_planting` (Campaign 10B) were cleanly gated at Stage 1 (`--stage1-gate-min 3`, `hybrid_canon=0/3`), revealing that shared `ep_step_weights` with `4.0x` pinch weighting destabilized Stage-1 balance (`up=0-2/3` vs M27 `3/3`) and motivating branch-split `(bal_step_weights, man_step_weights)` for M29.
- **Track B -- Studio Preset #28, 13-Clip Showcase Bundle (`<= 250 KiB`) & CI (`31` Modules):**
  Wires `unwelded_tennis_rally_neural` (`physics_unwelded_tennis_rally_neural`, `28` total presets, live `NEURAL GRU (zero-QP)` + `forehand_struck` telemetry, Studio `3.50 s` rollout `net_cross_z=1.629 m`, `landed=[1.658, -4.658]`, `0.0 N` tether, `0` scrapes, `0.000e+00` on-grid/launch/mid-hold `SimHistory` scrub/resume parity); adds `tennis_rally_gru` to `robots/anthro-01/showcase/motion-clips.json` (**`13/13` passing floating-base clips**, `7` promoted zero-QP neural + `6` QP references, **`234,095` bytes / `228.61 KiB <= 250 KiB`**, `21,905` bytes headroom, max quantization error `3.47e-5` rad/m); and registers `tests/test_anthro_m28.py` in `.github/workflows/ci.yml` (`31` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 29 Branch-Split BPTT, 12/12 (100%) Laundry Handling v2 GRU Upgrade & Manipulation Diagnostics (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** GPU campaigns (`25.71 CU` total account balance delta from `2,347.93` to `2,322.22 CU` across M29 L4 sessions, strictly below the `45.00 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) introduce branch-split BPTT, upgrade `laundry_handling` from M24's `1/12` (`8.3%`) to **`12/12` (`100.0%`) unseen `seed=9001` (`38/38` = `100.0%` across 4 independent seeds)**, refresh the `13`-clip showcase bundle, and register `32` CI modules while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Branch-Split BPTT (`rl/recurrent_actor.py`) & Opt-In Manipulation Teachers:**
  Adds optional `ep_bal_step_weights` and `ep_man_step_weights` to `DecoupledGRUSequenceTrainer.train_episodes` (100% backward-compatible with `ep_step_weights`, zero runtime overhead) so manipulation phase up-weighting (`4.0x-4.5x`) never perturbs the `290`-muscle floating-base balance branch (`1.0x`), wired into `rl/distill_domestic_policy.py` (`--fold-window-weight` including cold-start `s0_raise_clear_board`, full `flip_window_weight` across `s2_spatula_slide_under` / `lift_clear` / `move_to_drop` / `flip_invert`, balanced `+dy` laundry clean anchors, clean no-DART filtering) and `rl/distill_assembly_policy.py` (`--dock-window-weight`, DART/push DAgger alignment). Adds opt-in (`use_initial_pose_feedback: bool = False`, leaving default M22 QP suites 100% invariant) high-clearance cold-start raise to `tools/anthro/laundry_handling_qp.py` (`s0_raise_clear_board = 0.80 s`, `s3_transfer_settle = 1.00 s`, total `11.15 s` unchanged, lifting `capitate_r` clearance over `board_left_lever_site` at `k=105` from `+82 mm` to `+190..+201 mm` so GRU startup lag cannot snag underneath the bar; `2/2` canonical + `12/12` `seed=9001`, `min_bask=1.00`) and calibrated `d3` drop elevation to `tools/anthro/pancake_cooking_qp.py` (`+0.08` el/sh in `s2_spatula_move_to_drop`, raising teacher ceiling from `8/12 -> 10/12` `seed=9001`, `3/3` canonical, `9/12` `seed=7777`).
- **Track B -- Upgraded Zero-QP Laundry Handling v2 GRU (`trained_laundry_handling_gru_colab.json`, `38/38` = `100.0%`) & Honest Manipulation Findings:**
  - **Promoted Upgrade (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`, `7,470,791 B` / `7.12 MiB`, paired `_parity_fixture.json`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_qp_laundry_handling_gru_colab_m29"`, `3.576e-6` 16-step parity):** Early-stopped at Round 11/20 (`1.32 CU` on L4) with `12/12` selection held-out (`seed=7933`). Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1` passed **`2/2` (`100%`) canonical** (`end_in_basket_fraction=1.0`, `min_folded_area_ratio=0.0599 / 0.0621`, `0.0 N` tether, `min_pelvis_z=0.9421 m`) and **`12/12` (`100.0% >= 9/12`) unseen `seed=9001` held-out** (`12x` jump from M24's `1/12`; all `12/12` `bask=1.0`, `ar=0.0581-0.1574`, `0.0 N` tether, `0` floor drops), plus **`12/12` (`100.0%`) on a fourth unseen seed (`seed=7777`)** (`38/38` = `100.0%` combined across 4 independent seeds), with `<= 1e-12` Studio `unwelded_laundry_handling_neural` `SimHistory` scrub/resume parity and zero demotions of M24-M28 promoted policies.
  - **Honest Non-Promoted Manipulation Findings (Held Back Under Strict `>= 9/12` Gate):** `pancake_cooking` (`224+224` branch-split GRU) hit `2/3` canonical + `9/12` selection + `6/12` `seed=9001` (Session 6) and `3/3` (`100%`) canonical + `7/12` selection + `5/12` `seed=9001` (`0.0 N` tether, `0` hot contacts, `0` floor drops, `10/12` plate landings, `mse=0.001985`, Session 8); local impact-angle sweeps (`mean_hit_cos = +0.005..+0.502`) confirmed beveled-spatula static-friction roll-off sits near the `90 deg` unstable equilibrium, pointing to closed-loop RL fine-tuning for M30. Hierarchical `fruit_juicing` (Session 4, `1.59 CU`, `11/12` `--no-initial-pose-feedback` teacher) proved branch-split BPTT restored `3/3` Stage-1 uprightness (`0.0 N` tether, `mse=0.001322`), while 4 mm 5-finger sphere pinch remained `0/3` (stopped cleanly at `--stage1-gate-min 3`). `modular_plastic_assembly` preserves M24's promoted `4/12` GRU untouched.
- **Track C -- Refreshed 13-Clip Showcase Bundle (`<= 250 KiB`) & CI (`32` Modules):**
  Re-exports `robots/anthro-01/showcase/motion-clips.json` with the upgraded M29 `laundry_handling_gru` clip (**`13/13` passing floating-base clips**, `7` promoted zero-QP neural + `6` QP references, **`234,095` bytes / `228.61 KiB <= 250 KiB`**, `21,905` bytes headroom, max quantization error `3.4706e-5` rad/m, SHA-256 `2211f00d40a9ca001a4c6e974d71a00ee080307ebcf7f7e089070a8726b7e039`) and registers `tests/test_anthro_m29.py` in `.github/workflows/ci.yml` (`32` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 30 Physics-Informed Bilateral-SVD Closed-Loop ES & 9/12 (75%) Modular Polymer Assembly GRU Breakthrough (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** / **Tesla T4 High-RAM** campaigns (`18.92 CU` total account balance delta from `2,322.22` to `2,303.30 CU`, `46%` below the `35.00 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) introduce physics-informed bilateral-SVD torque-space closed-loop Evolutionary Strategies (`rl/physics_ml_utils.py` + `rl/finetune_recurrent_es.py`), more than double `modular_plastic_assembly` unseen generalization from `4/12` (`33.3%`) to **`9/12` (`75.0%`, `2.25x` over M24 and `2.25x` over the open-loop QP teacher)**, refresh the `13`-clip showcase bundle, and register `33` CI modules while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Physics-Informed Bilateral-SVD Torque-Space ES (`rl/physics_ml_utils.py`, `rl/finetune_recurrent_es.py`):**
  Adds `build_manip_torque_synergy_basis` extracting an orthonormal SVD basis `U_torque (126, r)` of MuJoCo's arm/hand musculotendon moment-arm Jacobian (`r=32` captures `92.74%` variance, `r=24` captures `85.32%`, orthonormality `< 3e-7`), paired with `build_gru_manifold_bases` (`V_h` / `V_enc`, `k=12` capturing `77-88%` of manipulation GRU hidden/encoder variance) so `head_w += U_torque @ Z @ V_h.T`, `head_b += U_torque @ b`, and `enc_w[:, 1515:1531] += V_enc @ E` compress search space `21.4x` (`10,784 -> 504` parameters) while freezing `branches["balance"]` (`290` Leg+Trunk muscles) 100% bit-for-bit, folding algebraically into standard `humanoid-robotics/anthro-recurrent-policy/1` JSON with zero schema change and `< 1e-5` 16-step parity, and verifying bit-exact `0.000e+00` (`mjSTATE_FULLPHYSICS | mjSTATE_WARMSTART | mjSTATE_CTRL`) state-checkpointed rollout parity alongside full-horizon rotating 24-scene minibatches.
- **Track B -- Promoted Modular Polymer Assembly ES Upgrade (`trained_modular_plastic_assembly_gru_colab.json`, `9/12` `seed=9001`) & Honest Manipulation Findings:**
  - **Promoted Upgrade (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`, `6,022,808 B` / `5.74 MiB`, paired `_parity_fixture.json` `168,908 B`, `192+192` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_modular_plastic_assembly_gru_colab_m30"`, `6.080e-6` 16-step parity):** Campaign 12B (`3.19 CU` on T4 high-mem) learned closed-loop XY steering on `obs[1518:1521]` directly from MuJoCo `4.1.0` rewards in 4 generations. Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1` passed **`3/3` (`100%`) canonical** (`nominal_earth` `xy=3.954 mm`, `perturbed_nudge` `xy=4.583 mm`, `heavy_1p8kg` `xy=4.685 mm`, all `z <= 0.672 mm`, `upright_cos=0.99999`, `0.0 N` tether) and **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** (`2.25x` over M24's `4/12` and `2.25x` over the `4/12` adaptive QP teacher; `12/12` upright `0.0 N` tether, `12/12` dead-flat `upright_cos=0.99999`, `12/12` sub-mm Z `0.596-0.690 mm`, `#07` just `0.425 mm` outside `8.0 mm`), plus **`8/12` (`66.7%`)** on `seed=30502` and **`7/12` (`58.3%`)** on `seed=7777` (`27/39 = 69.2%` across 4 independent seeds), with intact Studio `unwelded_modular_assembly_neural` `<= 1e-12` scrub/resume parity and zero demotions across all 6 promoted recurrent policies.
  - **Honest Non-Promoted Manipulation Findings (Held Back Under Strict `>= 9/12` Gate):** `pancake_cooking` bilateral-SVD ES lifted unseen plate delivery from `8/12` to `10/12` on both `seed=9001` & `seed=7777` (12A-v2) and reached `3/3` canonical + **`9/12` (`75.0%`) `seed=30501` + `8/12` (`66.7%`) `seed=9001` (`11/12` plate landings, `12/12` upright `0.0 N` tether, `0` drops, `0` hot contacts, `4.560e-6` parity)** in 12A-v3 (`14/24` on 24-trial 12A-v4), remaining 1 trial short on `seed=9001` (`7-19 deg` under-rotation bifurcation on `#00/#02/#09`) and therefore NOT promoted. `fruit_juicing` Stage-1 ES (12C, `2.17 CU`) cut canonical left-finger pinch distance `-42.6%` (`66.68 -> 38.29 mm`) and achieved real finger-fruit contact with `+25.0 mm` citrus lift (`max_fz: 0.8041 -> 0.8291 m`, `3/3` upright `0.0 N` tether) while stopping cleanly at `0/3` cup loading.
- **Track C -- Refreshed 13-Clip Showcase Bundle (`<= 250 KiB`) & CI (`33` Modules):**
  Re-exports `robots/anthro-01/showcase/motion-clips.json` with the upgraded M30 `modular_plastic_assembly_gru` clip (**`13/13` passing floating-base clips**, `7` promoted zero-QP neural + `6` QP references, **`234,095` bytes / `228.61 KiB <= 250 KiB`**, `21,905` bytes headroom, max quantization error `3.4706e-5` rad/m, SHA-256 `3fac80161988fc8be0e9574b3d0dd51b4dcfbe1811e0e46c8619a6fce84483a9`) and registers `tests/test_anthro_m30.py` in `.github/workflows/ci.yml` (`33` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 31 Promoted 9/12 Pancake Cooking GRU, First 3/3 Canonical End-to-End 18.6 s Fruit Juicing Breakthrough, Studio Preset #29 & 14-Clip Showcase Bundle (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **NVIDIA L4** GPU campaigns (`23.65 CU` total account balance delta from `2,303.30` to `2,279.65 CU`, strictly below the `35.00 CU` budget cap with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) promote the repository's **seventh zero-QP floating-base recurrent GRU (`pancake_cooking`, `3/3` canonical + `9/12` `75.0%` unseen `seed=9001`)**, shatter the 5-milestone `0/3` 5-finger pinch and `0/3` end-to-end 18.6 s `fruit_juicing` barriers (`3/3` canonical end-to-end zero-QP juicing, `5/12` unseen `seed=9001`, `9/12` Stage-1 cup loads), wire MuJoCo Studio Preset #29, expand the compact showcase bundle to `14/14` clips (`<= 250 KiB`), and register `34` CI modules while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Hand-Finger Weight Boost, Stage-2 EMA Chatter Suppression & Low-Rank Recurrent ES (`rl/physics_ml_utils.py`, `rl/recurrent_actor.py`, `rl/distill_domestic_policy.py`, `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`):**
  Adds `HAND_FINGER_MUSCLE_BASE_NAMES` (`31` bilateral base names = `62` exact hand/finger muscles), `remap_step_window_weights`, and opt-in `apply_hand_muscle_weight_boost` (`hand_weight=0.0` exact no-op; `0` of `290` balance muscles touched), lifts the `w_man` clamp in `DecoupledGRUSequenceTrainer.train_episodes` via opt-in `man_weight_cap: float = 1.8`, wires opt-in `--hand-muscle-weight`, `--bal-pinch-weight`, decoupled `--stage2-bal-handoff-weight` (Stage-2 handoff cold-start balance weighting, preserving Stage-2 default invariance when omitted), `--resume-stage1`, and `--stage2-man-ema-alpha` (cutting `100 Hz` wrist/finger bang-bang chatter `5.3x` from `0.1971 -> 0.0372` in `UnweldedStandBalanceController` Stage-2) into both `rl/distill_domestic_policy.py` and `rl/distill_assembly_policy.py`, and adds opt-in low-rank recurrent `--adapt-gru-hh` / `--sigma-hh` (`936`-dim bilateral `V_h @ R_g @ V_h.T` folded cleanly into `gru_w_hh_f32_b64` with `100%` frozen balance branch and `< 1e-5` parity) in `rl/finetune_recurrent_es.py`.
- **Track B -- Promoted Pancake Cooking GRU (`trained_pancake_cooking_gru_colab.json`, `9/12` `seed=9001`) & Honest Non-Promoted Fruit Juicing / Sapling Breakthroughs:**
  - **Promoted Policy (`robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json`, `7,471,216 B` / `7.13 MiB`, paired `_parity_fixture.json` `168,906 B`, `224+224` Residual-Skip `DecoupledAnthroGRU`, `1531 -> 416`, `policy_quality: "distilled_es_pancake_cooking_gru_colab_m31"`, `3.159e-6` 16-step parity):** Two-stage ultra-gentle `504`-dim full-horizon (`ckpt=0`, no `--recenter-on-best`) low-norm ES (`theta_l2 = 0.0144` -> `0.0100`, disjoint selection `seed=30601` `17/24` -> `seed=30701` `16/24`) on the M29 `224+224` base closed the M30 `8/12 -> 9/12` promotion gap cleanly. Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1` passed **`3/3` (`100%`) canonical** (`end_on_plate=True`, `end_pancake_up_cos=-1.0`, `0.0 N` tether, `0` hot contacts, `0` drops, `min_pelvis_z=0.9416 m`) and **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** (`11/12` `91.7%` plate landings, `10/12` `83.3%` inverted, `12/12` `0.0 N` tether, `0` hot contacts, `0` floor drops) with zero demotions across all 7 promoted recurrent policies.
  - **Honest Non-Promoted `fruit_juicing` & `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):** Combining `--hand-muscle-weight 6.0` + `man_weight_cap=6.0` + `--bal-pinch-weight 1.30` + `--no-initial-pose-feedback` shattered the 5-milestone `0/3` 5-finger pinch barrier (`3/3` canonical Stage-1 cup load, `0.0 N` tether), and 3 rounds of `enc_w[:, 1515:]` servo ES lifted Stage-1 unseen cup loading from `0/12` to **`9/12` (`75.0%`) on `seed=9001`, `8/12` (`66.7%`) on `seed=7777`, and `19/24` (`79.2%`) on disjoint `seed=30603`** (`3/3` canonical hybrid, `2.265e-6` parity). Pairing Stage-1 with EMA-smoothed Stage-2 (`--stage2-man-ema-alpha 0.30`, `--bal-pinch-weight 1.80`) achieved the repository's **first-ever `3/3` (`100%`) canonical end-to-end `18.6 s` zero-QP floating-base `fruit_juicing` hierarchical GRU** (`85.0 mL` yield, `0.0 N` tether, `0` finger pinches, `1.848e-6` parity) and **`5/12` (`41.7%`) unseen `seed=9001` full end-to-end passes (`9/12` loaded, `7/12` juiced `>= 50 mL`, `8/12` upright `0.0 N`) + `3/12` `seed=7777`** (held back below `>= 9/12`). `sapling_planting` stretch achieved `3/3` upright (`0.0 N` tether, `min_pelvis_z=0.933 m`) with `+31.55 mm` sapling lift on `perturbed_wet`, stopping cleanly at `--stage1-gate-min 3`.
- **Track C -- Studio Preset #29, 14-Clip Showcase Bundle (`<= 250 KiB`) & CI (`34` Modules):**
  Wires `unwelded_pancake_cooking_neural` (`physics_unwelded_pancake_cooking_neural`, `29` total presets, live `NEURAL GRU (zero-QP)` + `inverted` domestic telemetry, `<= 1e-12` on-grid and mid-hold `SimHistory` scrub/resume parity) into MuJoCo Studio; expands `robots/anthro-01/showcase/motion-clips.json` to **`14/14` passing floating-base clips** (`8` promoted zero-QP neural + `6` QP references, adding `pancake_cooking_gru` `11.5 s`, `40` frames/clip, **`231,677` bytes / `226.25 KiB <= 250 KiB`**, `24,323` bytes headroom, max quantization error `3.471e-5` rad/m, SHA-256 `564087599a61143d3eefed37ebbb4753cf30f1d04b121612c857c6d276f512f6`); and registers `tests/test_anthro_m31.py` in `.github/workflows/ci.yml` (`34` standalone unit test modules). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 32 Full-Body Balance+Manip SVD ES, First Promoted 2-Skill Hierarchical GRU (`fruit_juicing`, 8/9 Promoted), Studio Preset #30 & 15-Clip Showcase Bundle (MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations and Google Colab **Tesla T4 High-RAM** / **NVIDIA L4** + local 12-core float64 campaigns (`24.84 CU` total account balance delta from `2,279.65` to `2,254.81 CU`, strictly below the `70.00 CU` ceiling with `0` active sessions verified; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) promote the repository's **eighth zero-QP floating-base recurrent GRU and first promoted 2-skill hierarchical GRU (`fruit_juicing`, `18.6 s`, `3/3` canonical + `9/12` `75.0%` unseen `seed=9001`, reaching `8/9 = 88.9%` of `SUPPORTED_HELDOUT_TASKS` promoted)**, advance `sapling_planting` to `3/3` canonical dead-center Stage-1 seating (`7.55-11.01 mm` XY) + `3/3` high-clearance hybrid pass (honestly held back below `>= 9/12`), wire MuJoCo Studio Preset #30, expand the compact showcase bundle to `15/15` clips (`<= 250 KiB`), and register `35` CI modules while preserving all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Full-Body Balance+Manip Bilateral-SVD ES, Warm-Start Loaders & High-Clearance Sapling Teacher (`rl/physics_ml_utils.py`, `rl/recurrent_actor.py`, `rl/distill_domestic_policy.py`, `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`, `tools/anthro/sapling_planting_qp.py`):**
  Adds `build_balance_torque_synergy_basis` extracting an orthonormal `290`-muscle Leg+Trunk torque-synergy SVD basis (`U_bal_torque (290, r)`), adds `DecoupledGRUSequenceTrainer.load_branches_from_policy` plus `--init-stage1` / `--init-stage2` warm-start flags, wires full-body `--adapt-balance` bilateral-SVD Stage-2 ES (`1008` dims across Stage-2 manip + balance while keeping Stage-1 `100%` bit-for-bit frozen) with parallel parent-side checkpoint pre-capture (`_capture_single_ckpt_worker`), strict `in_cup_end` no-bounce-out Stage-1 `fruit_juicing` gating, exact `sapling_planting` `mon.reset()` + single-covering parity fixes, and opt-in `stage2_high_clearance: bool = False` (`+60 mm` higher/wider left-hand `s2_lift_clear` + `0.0440 m` crouch drop, preserving default `False` M23 QP invariance `100%`).
- **Track B -- First Promoted 2-Skill Hierarchical GRU (`trained_fruit_juicing_gru_colab.json`, `9/12` `seed=9001`, `27/27` Upright) & Honest Sapling Breakthroughs:**
  - **Promoted Policy #8 (`robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json`, `14,976,600 B` / `14.28 MiB`, paired `_parity_fixture.json` `169,510 B`, schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `1531 -> 416`, `policy_quality: "distilled_es_fruit_juicing_hier_gru_m32"`, `3.636e-6` cross-handoff 16-step parity):** Combining `servo5` Stage-1 ES (strict `in_cup_end`, `10/12` `seed=9001`, `21/24` `seed=32701`) with `14A-ES0` + 10-gen `14A-ES2` full-body Balance+Manip Stage-2 SVD ES (`0.00 CU` local 12-core float64 CPU) closed the M31 `5/12 -> 9/12` promotion gap. Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1` passed **`3/3` (`100%`) canonical** (`85.0 mL` juice yield, `0.0 N` tether, `0` finger pinches, `end_tilt <= 4.04 deg`) and **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** (`12/12` fruit loaded & juiced `85.0 mL`, `12/12` upright `0.0 N` tether, `12/12` `min_base_upright_cos >= 0.964`, `12/12` `end_tilt <= 5.02 deg`; plus `6/12` and `12/12` `0.0 N` tether on `seed=7777` = **`27/27` `100%` upright across all 3 seeds!**) with zero demotions across all 8 promoted recurrent policies.
  - **Honest Non-Promoted `sapling_planting` Breakthroughs (Held Back Under Strict `>= 9/12` Gate):** Disabling mid-pinch Stage-1 DART slams (`12-17.5 deg -> 1.6-2.8 deg` tilt), fixing ES monitor/covering parity, and calibrating tiny-sigma Stage-1 ES (`14B-S1-ES-TINY1`, `0.00 CU`) achieved **`3/3` (`100%`) canonical dead-center Stage-1 seating (`xy_err = 7.55 / 11.01 / 7.55 mm`, `upright_cos = 1.0`, `0.0 N` tether, `2.32e-6` parity; `5/12` `seed=32602`; `12/12` upright & `8/12` lifts `>= 100 mm` & `1/12` seated on `seed=9001`)**. Tracing the Stage-2 handoff collision isolated a `1.0 mm` `distph4_l` finger graze at `k=1136` during `s2_lift_clear`, and adding opt-in `stage2_high_clearance=True` unlocked **`3/3` (`100%`) canonical hybrid pass** (`13.72-14.58 mm` crouch, bilateral `tamp_l/r > 0`, `0.0 N` tether). Because Stage-1 unseen seating (`1/12` on `seed=9001` vs `5/12` QP teacher ceiling) remained below `>= 9/12`, `sapling_planting` was honestly held back for M33 while retaining its QP reference intact.
- **Track C -- Studio Preset #30, 15-Clip Showcase Bundle (`<= 250 KiB`) & CI (`35` Modules):**
  Wires `unwelded_fruit_juicing_neural` (`physics_unwelded_fruit_juicing_neural`, `30` total presets, live `NEURAL HIER GRU (zero-QP)` header/telemetry badge, exact `stage1 -> stage2` skill transition at `k=1070`, `85.0 mL` juice, `0.0 N` tether, `0` pinches, and `0.000e+00 <= 1e-12` on-grid and mid-hold cross-handoff `SimHistory` scrub/resume parity) into MuJoCo Studio; expands `robots/anthro-01/showcase/motion-clips.json` to **`15/15` passing floating-base clips** (`9` promoted zero-QP neural + `6` QP references, adding `fruit_juicing_gru` `18.6 s` `neural_hierarchical_gru`, `38` frames/clip, **`237,663` bytes / `232.09 KiB <= 250 KiB`**, `18,337` bytes headroom, max quantization error `3.4734e-5` rad/m, SHA-256 `0ccadad5b72277af957d5941209f07dbef0eccf4e5857a46705c4e35ddfd3ece`); and registers `tests/test_anthro_m32.py` in `.github/workflows/ci.yml` (`35` standalone unit test modules across 4 balanced MuJoCo RL shards). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

## Milestone 33 Sapling Planting Infrastructure Upgrades, Multi-Grasp Root-Cause Diagnostics & Honest Fail-Closed Hold-Back (8/9 Zero-QP Coverage Preserved, MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run MuJoCo `4.1.0` (`Apache-2.0`) simulations, Google Colab **Tesla T4 High-RAM** / **NVIDIA L4** campaigns (`20.90 CU` total account balance delta from `2,254.81` to `2,233.91 CU`, `44.10 CU` below the `65.00 CU` ceiling with `0` active sessions verified), and local float64 multi-grasp prototyping (`0.00 CU`; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`, and distinct from owner-reviewed checks) deliver Milestone 33's tested opt-in Stage-1/Stage-2 infrastructure upgrades, add forward-compatible hierarchical assembly schema validation (`tests/test_anthro_m23.py`), register `36` CI test modules (`tests/test_anthro_m33.py`, balanced 4-shard `mujoco-rl-tests`), and **honestly hold back `sapling_planting` under the unmodified fail-closed promotion gate** -- keeping **`8/9` (`88.9%`)** zero-QP recurrent promotion, `30` MuJoCo Studio presets, the `15`-clip `<= 250 KiB` showcase bundle, all canonical assets (`robots/anthro-01/model/*`), `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED` completely intact with zero demotions:

- **Track A -- Tested Opt-In Sapling Teacher, Clean-Seating Buffer Filter & Force-Margin ES Upgrades (`tools/anthro/sapling_planting_qp.py`, `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`):**
  Adds opt-in `stage1_squeeze_n` (updating both `SQUEEZE_N` and `SQUEEZE_HOLD_N`), `stage1_lift_height_m`, and `stage1_reactive_grasp` parameters plus deeper bilateral tamp targets (`hover_dz=0.060`, `z_tamp_r=-0.018`, `z_tamp_l=-0.020`) under `stage2_high_clearance=True` in `UnweldedSaplingPlantingController` (preserving default `False` M23 QP invariance `100%`); adds `_sapling_stage1_clean_seated`, opt-in `--filter-s1-success` (decoupled `s1_w_bal` / `s1_w_man` step-weight masking), `--best-of-teacher-s1` (`fb=F -> fb=T -> squeeze=15 N` collection), `--stage1-lift-height-m`, `--stage1-squeeze-n`, `--no-stage1-reactive-grasp`, and clean `stage2_rounds <= 0` return in `rl/distill_assembly_policy.py`; and adds Stage-1 `sapling_planting` force-margin ES reward shaping (`-0.08 * max(0.0, peak_rb_n - 72.0)` + `+2.5` `passed` bonus) and opt-in `--enc-obs-cols` prefix task-extra encoder slicing (`enc_obs_start`, `_resolve_enc_obs_slice`) in `rl/finetune_recurrent_es.py`.
- **Track B -- Honest Fail-Closed Hold-Back & Multi-Grasp Root-Cause Evidence (Zero Weakened Gates):**
  Across Colab distillation/ES (`20.90 CU`) and local prototyping across all three non-oracle grasp families (`0.00 CU`), no zero-QP recurrent policy cleared the unmodified promotion gate (`3/3` canonical + `>= 9/12` unseen `seed=9001` + `<= 85.0 N` rootball force + `< 1e-5` parity), so `trained_sapling_planting_gru_colab.json` was **not** committed and `sapling_planting` remains on its verified QP reference:
  - *Default 2-finger pinch Lyapunov sensitivity:* `for_vial_to_tote` pins middle/ring/pinky extended (`EDC3/4/5=EDM=0.75`) on a `58 mm x 140 mm` rootball cylinder. Exact identical `15O_gen6` float32 weights scored `canon=3/3, sel34101=14/24` locally vs `canon=0/3, sel34101=16/24` on Colab x86 from `1e-7` AVX2 dot-product ordering alone, peaking at **`41/72` (`56.9%`)** across 4 disjoint seeds (`15/24` `33991`, `14/24` `34101`, `6/12` `9001`, `6/12` `7777`, `72/72` upright, `max_rb <= 67 N`; `15L_gen9`: `8/12` on `9001` / `4/12` on `7777`; `--adapt-gru-hh` `17b`: `3/3` canon, `17/24` `33991`, `6/12` `9001`, `5/12` `7777`, `7.51e-6` parity; even the oracle `ipf=True` teacher scored `13/24` on `34101`).
  - *4-finger tripod & 5-finger cylindrical power grasp:* Adding `FDS3/4 + FDP3/4 = 0.16` lifted `6/6` trials (`157-176 mm`) but spiked rootball crush force to `101-122 N > 85 N` and inverted on release (`0/24`); standalone 5-finger left-hand power grasp achieved `+79.5 mm` lift (`32.1 N`, `0.0 N` tether) before `MyoHub/myo_sim 0.2.5` `cmc_flexion_l < 0` flexed `distal_thumb_l` forward into `-Y` alongside `distph2..5_l` instead of opposing from `+Y` around a `58 mm` cylinder.
  - *Bimanual 2-hand vertical-palm bookend:* Achieved `+97.6 mm` lift and seated `xy=16.2 mm`, `z=9.0 mm`, `up=1.000` (`0.947` after open, `0.0 N` tether), but because `potted_sapling` spawns at `x=+175 mm` (`370 mm` across the chest from the right shoulder at `-195 mm`), the right palm stalls below `z=920 mm` and closes abruptly at `z >= 960 mm`, creating a hard physical trade-off between slipping (`62-67 N`) and exceeding the `85 N` crush gate (`87-112 N`).
- **Track C -- Hierarchical Assembly Schema Prep & Balanced 4-Shard CI (`36` Modules):**
  Extends `tests/test_anthro_m23.py` to recognize `"humanoid-robotics/anthro-hierarchical-recurrent-policy/1"` (`verify_hierarchical_recurrent_parity_fixture_stdlib`), adds `tests/test_anthro_m33.py` validating Track A APIs/invariance, `stage2_high_clearance` bilateral tamp reach, `--enc-obs-cols` folding parity, zero demotions across all `8/9` promoted policies, and honest fail-closed hold-back (`30` Studio presets, `15`-clip showcase), and registers `tests.test_anthro_m33` in `.github/workflows/ci.yml` (`36` standalone modules, `shard-4-m27-m28-m31-m33`). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`docs/rl-task-suite-roadmap.md`](docs/rl-task-suite-roadmap.md).

## Milestone 34 Ergonomic `sapling_planting` Layout Study & Honest Fail-Closed Hold-Back (8/9 Zero-QP Coverage Preserved, MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU MuJoCo `4.1.0` (`Apache-2.0`; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`; `0.00` Colab CU, distinct from owner-reviewed checks) added opt-in `scene_layout` infrastructure (`16` declared layouts across `4` trays x `cylinder`/`flanged` printed pot x `plain`/`funnel` printed planter guide, bit-exact `v1` default, all-pot-geom crush accounting, `training_metadata.sapling_scene_layout` plumbing, `tools/anthro/sapling_layout_sweep.py`, and `tests/test_anthro_m34.py` bringing CI to `37` modules) and ran a pre-registered 16-layout QP-teacher sweep (`541` rollouts across seeds `35101`/`35201`, keeping reserved held-out seeds `9001`/`7777` untouched). No layout met the pre-registered `>= 42/48` teacher robustness bar (`v1` led at `21/48 = 43.8%`, `ergo_t0_cylinder_funnel` scored `19/48 = 39.6%`, flanged layouts scored `0/24` due to pinch/release rim interference, and shifted trays degraded `t0`-calibrated pinch offsets), confirming the unmodified QP teacher's `~44%` unseen robustness ceiling is the binding constraint (note: Stage 1 uses the left hand across a `~255 mm` carry to the planter). Per the fail-closed stop-and-report policy, no training was launched, no gate or threshold was altered, and `sapling_planting` remains on its verified QP reference while preserving **`8/9` (`88.9%`)** zero-QP coverage, `30` Studio presets, and the `15`-clip showcase bundle intact. See [`docs/rl-task-suite-roadmap.md`](docs/rl-task-suite-roadmap.md), [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), and [`rl/README.md`](rl/README.md).

## Milestone 35 Pinch-Neck Pot, Tapered Planting Well, `nursery_v2` Teacher & `9/9` (`100%`) Zero-QP Recurrent Promotion (Studio Preset #31, 16-Clip Showcase, MuJoCo 4.1.0 Simulation Only)

In this personal hobby and learning repository, agent-run local float64 CPU MuJoCo `4.1.0` (`Apache-2.0`; built on `MyoHub/myo_sim` `0.2.5`, `Apache-2.0`; `0.00 CU` for Gate 1 sweep and local 15-core ES) and Google Colab **Tesla T4 High-RAM** BPTT campaigns (`16.07 CU` M35 T4 spend; final balance `2,217.75 CU` from `2,233.85 CU` after stopping an unrelated `0.03 CU` idle session, strictly below the `60.00 CU` ceiling with `0` active sessions verified; distinct from owner-reviewed checks) break the M34 `~44%` QP-teacher ceiling and unlock **`9/9` (`100.0%`)** promoted zero-QP floating-base recurrent policies across all Anthro-01 RL slots without weakening a single threshold, wiring MuJoCo Studio Preset #31, expanding the `<= 250 KiB` showcase bundle to `16/16` clips, and registering `38` CI modules while preserving `v1` bit-exact invariance, `robots/anthro-01/model/*`, `coverings.json`, `smoke_untrained.json`, `OBS_DIM=1515`, `ACTION_DIM=416`, `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `protective_functions_qualified: false`, `wood_used: false`, `bioprinted_skin_used: false`, and `BG-001..BG-015` `UNRESOLVED`:

- **Track A -- Printable PETG Pinch-Neck Pot, `4.5 deg`-Tapered Octagonal Planting Well & `nursery_v2` Teacher (`tools/anthro/sapling_planting_qp.py`, `tools/anthro/sapling_layout_sweep.py`, `rl/distill_assembly_policy.py`):**
  Adds `6` opt-in M35 layouts (`M35_SAPLING_LAYOUTS`, `22` total layouts with bit-exact `v1` default preserved) featuring a two-tier printable PETG pinch-neck nursery pot (`r_base=29 mm` + `sapling_pot_neck_col` `r_neck=22/23/24 mm`, identical total mass, both geoms counted in `sapling_pot_geom_ids <= 85.0 N`), a `4.5 deg`-tapered smooth-PETG octagonal planting well (`h=58 mm`, `r_bot=31.5 mm`, `mu=0.06`, `16` geoms with all corners `< 0.088 m` clear of tamp pads), and the opt-in zero-oracle `nursery_v2` teacher profile (`--sapling-teacher-profile`). In the pre-registered local float64 Gate 1 sweep (`experiments/sapling_layout_sweep_m35.json`, `0.00 CU`, reserved seeds `9001`/`7777` untouched), `ergo_t0_pinch24_well` + `nursery_v2` passed **`47/48` (`97.9% >= 42/48`)** across disjoint seeds `35101` (`24/24`) and `35201` (`23/24`), plus `3/3` canonical, Mars PASS (`xy=2.6 mm, up=1.000, rb=48.6 N`), and `blocked_cavity` rejected (median `rb=64.97 N`, `97.9%` passing `<= 80 N`).
- **Track B -- Promoted Policy #9 (`trained_sapling_planting_gru_colab.json`, `10/12` `seed=9001` + `9/12` `seed=7777`, Unlocking `9/9 = 100%` Zero-QP Promotion):**
  - **Promoted Policy (`robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`, `14,973,487 B` / `14.28 MiB`, paired `_parity_fixture.json` `169,516 B`, schema `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`, `handoff_step=1070`, `224+224` Stage-1 + `224+224` Stage-2, `1531 -> 416`, `policy_quality: "distilled_es_sapling_planting_hier_gru_m35"`, `sapling_scene_layout: "ergo_t0_pinch24_well"`, `2.51e-6` cross-handoff 16-step stdlib parity):** Smooth Markovian Stage-1 DAgger (`--no-stage1-reactive-grasp`) + local 15-core Stage-1 ES (`0.00 CU`, `63/72 = 87.5%` unseen) + two-pass warm-started Stage-2 DAgger on T4 + local 15-core Stage-2 Full-Body Balance+Manip ES (`0.00 CU`, `78/96 = 81.2%` across `36501-36504`). Independent local float64 CPU verification via `tools/anthro/promote_recurrent_policy.py --workers 1` passed **`3/3` (`100%`) canonical** (`xy=2.351-2.552 mm`, `z=0.086 mm`, `up=1.000`, `rb=58.20-68.97 N`, `crouch=13.65-14.15 mm`, `tilt=7.029-7.930 deg`, `0.0 N` tether) and **`10/12` (`83.3% >= 9/12`) unseen `seed=9001` held-out**, plus **`9/12` (`75.0% >= 8/12`)** on the secondary anti-lucky-seed check (`seed=7777`, `--workers 1`) with zero demotions across all 9 promoted recurrent policies.
- **Track C -- Studio Preset #31, 16-Clip Showcase Bundle (`<= 250 KiB`) & CI (`38` Modules):**
  Wires `unwelded_sapling_planting_neural` (`physics_unwelded_sapling_planting_neural`, `31` total presets, `9/9` neural task modes, automatic `v1 <-> ergo_t0_pinch24_well` scene reload, `Sapling Layout` telemetry, and `<= 1e-12` cross-handoff `SimHistory` scrub/resume parity) into MuJoCo Studio; expands `robots/anthro-01/showcase/motion-clips.json` to **`16/16` passing floating-base clips** (`10` promoted zero-QP neural + `6` QP references, adding `sapling_planting_gru` `16.5 s` `neural_hierarchical_gru` while keeping `sapling_planting_tamp` `v1` QP intact, `36` frames/clip, **`240,717` bytes / `235.08 KiB <= 250 KiB`**, `15,283` bytes headroom, max quantization error `3.4692e-5` rad/m, SHA-256 `2181a9713d5542c13626241bad395f4fbc1b3673bd941cce8b6171f09d756c26`); and registers `tests/test_anthro_m35.py` in `.github/workflows/ci.yml` (`38` standalone unit test modules across 4 balanced MuJoCo RL shards). See [`docs/anthro-01-model-audit.md`](docs/anthro-01-model-audit.md), [`rl/README.md`](rl/README.md), and [`robots/anthro-01/showcase/README.md`](robots/anthro-01/showcase/README.md).

See [architecture and ownership](docs/architecture.md) for repository boundaries, the [roadmap](docs/roadmap.md) for the path from symbolic simulation through whole-body modeling, subsystem evidence and fabrication readiness, the [RL task suite roadmap](docs/rl-task-suite-roadmap.md) for M21-M35 multi-task RL planning, and the [Antigravity workflow playbook](docs/antigravity-workflow-playbook.md) for repo-local agent rules and MuJoCo skill workflows.
