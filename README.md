# Humanoid Robotics

This personal hobby and learning project is the coordination layer for humanoid robot concepts used across the owner's farm, habitat, construction, laboratory and research-software projects. Development is AI-assisted. Outputs are agent-run until the owner or another named reviewer records a review.

The repository starts with software-only task contracts and evidence checks. It owns whole-robot profiles, cross-project task adapters, simulation receipts and qualification evidence. `machine-cad-agent` remains the CAD and geometry backend. Open Construction Equipment owns construction work packages and gates. The farm and habitat projects own their resource models. `uniStemCourseSimulators` owns teaching material.

## Current seed and CLI commands

`robots/pocket-pal/profile.json` registers Pocket Pal as the first digital concept. The bundled inert tote handoff pins the robot profile, scheduling sweep, course schedule and Machine CAD storyboard. The audit derives the 11:00 booking, modeled energy, custody sequence and final human review from those files. Passing an audit makes a task eligible for a simulated rehearsal or inert receipt handling only. It never grants manufacturing release or physical operation authority.

Run the fourteen CLI commands, the course fixture export and the test suite from this folder with Python 3.11 or later:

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
python tools/export_course_fixture.py --out examples/course-scheduling-fixture.json --force
PYTHONPATH=src python -m unittest discover -s tests
```

- `audit-task`: audits a simulation-only task contract against pinned robot profile, scheduling sweep, course booking and storyboard artifacts.
- `audit-links`: verifies SHA-256 pins and repository boundaries in `interfaces/portfolio-links.json` (15 baseline links), `interfaces/wave2-portfolio-links.json` (19 Wave 2 cross-portfolio links) and `interfaces/wave4-portfolio-links.json` (21 Wave 4 downstream-integration links; 55/55 across the three manifests: 15 + 19 + 21).
- `audit-variants`: compares manual-fixture, stationary-arm and Pocket Pal humanoid inert transfer concepts (`checked_poses == 0`, synthetic assumptions only).
- `audit-multisite`: evaluates simulation rehearsal eligibility for elevated rural Florida agriculture, Earth/Moon/Mars subsurface habitats and gate-blocked BUNKER-01 construction concepts. The bundled matrix pins an optional deep-space concept record to document its current deferral. Matrices for the integrated sites can omit that record. Standalone spacecraft and underwater exploration belongs in the habitat sandbox.
- `audit-readiness`: audits Stage 0–4 qualification gates against `machine-cad-agent` unmeasured hardware references and unresolved BUNKER-01 `BG-*` construction gates (`eligible_for_fabrication: false`).
- `audit-custody`: validates a single research-side receipt (`base-editing-hub/desk-receipt/2` / `baseevidence-desk-receipt/1`, `reversible-iris-color-change/desk-receipt/2` / `iris-color-without-contacts/desk-receipt/1`, `bioprinting-workbench/inert-custody-receipt/1`, `bioprinting-workbench/custody-chain/1`, `organoid-size-interval-handoff/1`, or `synthetic-aerial-review-decision/1`) strictly as an inert logistics record with no biological or operational claims. Hash-linked custody chains are re-derived link by link, and aerial review decisions can never confirm an unconfirmed survey.
- `audit-sweep`: audits the generated `pocket-pal-inert-transfer-sweep/1` report (payload × reach grid over the manual, fixed-arm and humanoid variants) for symbolic-only flags, `checked_poses == 0`, grid and per-variant min/max arithmetic, and the Machine CAD fixture SHA pins (`eligible_for_symbolic_comparison`).
- `audit-fleet`: verifies the aggregate `follow-me-synthetic-fleet-coverage/1` document: false control, gate and autonomy flags, recomputed per-vehicle receipt, evidence and fixture digests from the sibling drone replay, the unlocated-gap vehicle staying unconfirmed, and the fleet totals arithmetic (`eligible_for_symbolic_rehearsal`).
- `audit-reserve-margin`: audits a `synthetic-habitat-reserve-margin/1` export from the compound-stress shared-bus replays: boundary flags, per-site descriptive fields, shortfall-ratio arithmetic and the shared-bus profile pin (defaulting to `examples/compound-stress/shared-bus-profiles.json`). Pass `--shared-bus-profile` with a clean relative POSIX path inside `habitat-resource-sandbox` (for example `examples/compound-stress/equipment-support-stress.json` when auditing `examples/equipment-support-reserve-margin-check.json`, pinned via two additive Wave 4 `active_input` rows) for opt-in scenario selection rather than a global re-pin or operational authorization. Outputs are agent-run pending owner review; energy-constrained sites are flagged descriptively and no site is authorized (`eligible_for_rehearsal_bookkeeping`).
- `audit-storm-receipt`: independently audits a supplied `synthetic-farm-storm-sequence/1` receipt against the actual bytes of a `synthetic-farm-storm-sequence-input/1` sequence file and a BUNKER-01 component manifest: false scope flags, actual-byte digests, BF-001 fleet identity, day order, task windows, per-interval credit arithmetic (credit ≤ daily curtailed energy), FIFO backlog conservation, battery/water carry continuity, final stocks and totals (`status: pass`). A receipt carrying the producer's missing-task-record markers (`yard_tasks_status: "missing"` or an incomplete-totals marker) is rejected as incomplete rather than accepted as zero-work. All three inputs are explicit paths and no workspace is required. It is bounded bookkeeping only: the producer's `base_scenario` metadata is not byte-verified (`base_scenario_bytes_verified: false`), farm physics is not replayed, and an absent input is recorded and deferred with a nonzero exit instead of fabricating a verdict.
- `audit-operating-cycles`: independently audits a reviewed `open-construction-equipment/operating-cycles/1` multi-day recurring operating ledger: schema/scope constants, daily-ledger versus work-package-totals versus cumulative energy consistency, the one-time construction-energy exclusion (`one_time_construction_energy_included` and `construction_energy_ledger_mutated` false and construction values rejected recursively), all 15 `BG-*` human gates UNRESOLVED, the component-manifest pin against supplied manifest bytes, charging-window reconciliation, and optional `workPackageId` linkage resolved against a supplied work-breakdown register (a declared but uncheckable or register-absent package fails closed instead of becoming a silent zero). Missing inputs are recorded and deferred with a nonzero exit. The bundled `examples/operating-cycles-reviewed.json` is the reviewed 7-day export pinned by the tests (`status: pass`).
- `audit-robot-operations`: validates the standalone `humanoid-robotics/robot-operations-registry/1` registry mapping concept platforms (Pocket Pal and the BF-001 yard concept) to OCE construction rows RI-015/RI-019/RI-020 and their `BW-*` work packages, farm yard tasks, habitat maintenance concepts and the five inert lab-bench receipt types accepted by `audit-custody`. It re-hashes every pinned sibling file by explicit path (fail closed on missing bytes or a digest mismatch; link-only references are never read), cross-checks register, work-breakdown, role-class and receipt-type linkage, requires every row to keep `simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, `human_review_required: true` and `gates_unresolved: true`, and reports counts per domain (`status: registry_verified`). The registry is additive and adds no rows to the three interface manifests.
- `audit-anthro-specs`: strictly validates `robots/anthro-01/profile.json`, `robots/anthro-01/coverings.json` (`humanoid-robotics/covering-specs/1`), and `robots/anthro-01/archetypes.json` (`humanoid-robotics/fleet-archetypes/1`) for pure ASCII, zero host path leaks, safe covering specialization and vascular interface bounds, `hands_unobscured: true` across all coverings, and simulation-only boundaries (`status: verified`).
- `audit-settlement-run`: validates `settlement-sim/contribution/1` promotion bundles under `experiments/settlement_runs/` (or a single bundle path) fail-closed against `experiments/settlement_runs/schema.contribution-v1.json`, requiring non-zero 40-char git SHAs (`sim_sha`, `repo_sha`), `simulation_only: true`, `human_review_required: true`, `physical_operation_authorized: false`, `manufacturing_release: false`, and rejecting raw `living-settlement-sim/save/*` dumps, duplicate keys, `NaN`/`Infinity`, prototype-pollution keys, and host path leaks.

`tools/export_course_fixture.py` (stdlib only) exports the checked-in `examples/course-scheduling-fixture.json` from the pinned task contract and multisite matrix: a deterministic sanitized scheduling fixture with no absolute paths, sibling artifact paths or evidence pins, recorded input digests and false physical-operation boundaries. It refuses to overwrite an existing `--out` path unless `--force` is passed. uniStem remains link-only; the fixture is generated and versioned inside this repository only.

The three manifests pin active inputs and evidence references across Machine CAD Agent, Open Construction Equipment, rural Florida agriculture, Habitat Resource Sandbox, the follow-drone and aerial-workload evidence chain, uniStem, artificial-womb support modeling, DNA-editing evidence, bioprinting, Research Desk, both organoid projects and iris research. Wave 4 additionally pins the symbolic inert-transfer sweep producer and fixture, the fleet survey module, the custody-chain module, the aerial review-decision and rollup modules, the reserve-margin exporter, its compound-stress profile and opt-in equipment-support stress profile/export, and the new operating-cycles, storm-sequence, habitat duty-sweep, coverage-audit, group-sweep, series-diff and scenario-coverage modules. Research-side links are receipt and custody references. They do not define biological procedures or robot permissions. Evidence-reference pin refreshes from the 2026-11-30 producer round are recorded in the [pin-refresh note](docs/pin-refresh-2026-11-30.md).

## Anthro-01 Anatomical Endoskeleton & RL Scaffold

`robots/anthro-01/` defines **Anthro-01**, an uncovered anatomical humanoid endoskeleton and musculotendon digital concept derived from the upstream open-source **MyoHub MyoSim** `myofullbody` model (`myo-sim==0.2.5`, Apache-2.0; see [`NOTICE`](NOTICE) and [`LICENSES/Apache-2.0-myosim.txt`](LICENSES/Apache-2.0-myosim.txt)) and compiled under **MuJoCo 4.1.0** (Apache-2.0). As with the rest of this personal hobby and learning repository, development is AI-assisted, and generated assets, physics checks, and smoke runs are agent-run until personally reviewed by the owner (`simulation_only: true`, `physical_operation_authorized: false`, `manufacturing_release: false`).

- **Anatomical inventory & uncovered non-organic material architecture:** `104` bodies (`86` visual bone meshes), `123` joints / DoF (`nq = 129`, `nv = 128`), `416` Hill-type musculotendon actuators, `424` spatial tendons, `51` polynomial joint couplings, and bilateral 5-finger articulated hands (`44` hand and wrist joints). Default covering is `"none"` (exposed endoskeleton) mapped conceptually for simulation bookkeeping onto Ti-6Al-4V primary bones, carbon-fiber composite axial bones, artificial muscle fiber bundles, UHMWPE tendon cables, and PEEK/ceramic joint bearings. See [`robots/anthro-01/README.md`](robots/anthro-01/README.md).
- **M8/M9 covering specs & fleet archetypes (`coverings.json`, `archetypes.json`):** Documents the five covering layers (`none`, `legacy_printed_shell`, `printed_polymer`, `printed_metal`, and vascularized `bioprinted_skin` with 10 arterial/venous vessels, Anagen hair pigment, and reversible iris pigment options — leaving 5-finger hands unobscured) alongside three starter fleet archetypes (`standard_anthro`, `compact_lab`, `heavy_utility`), matching the **Godot** (MIT) `living-settlement-sim` fleet simulator.
- **Reproducible MuJoCo benchmark harnesses (`benchmarks/`):** Runs four deterministic MuJoCo `4.1.0` CPU rollouts (`locomotion_benchmark`, `dexterous_manipulation`, `thermal_wear_stress`, and `vascular_skin_flex`) via `uv run --no-project --with mujoco==4.1.0 --with numpy python3 -B -m benchmarks.run_all --seed 42 --steps 100`.
- **Settlement run intake (`experiments/settlement_runs/`) & CI (`.github/workflows/ci.yml`):** Defines `settlement-sim/contribution/1` (`schema.contribution-v1.json`) for opt-in simulation-only run promotion from `living-settlement-sim` without mixing raw save state into `main`. GitHub Actions CI runs the 17 standalone unit test modules, deterministic model check, `audit-anthro-specs`, `audit-settlement-run`, MuJoCo/Gymnasium tests, 4-benchmark suite, and course fixture check.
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

See [architecture and ownership](docs/architecture.md) for repository boundaries and the [roadmap](docs/roadmap.md) for the path from symbolic simulation through whole-body modeling, subsystem evidence and fabrication readiness.
