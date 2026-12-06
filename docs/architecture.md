# Architecture and ownership

The humanoid project coordinates a whole robot across several existing repositories without taking ownership of their domain models.

```mermaid
flowchart LR
  CAD[Machine CAD Agent<br/>geometry and symbolic poses] --> HR[Humanoid Robotics<br/>task contracts and simulation receipts]
  OCE[Open Construction Equipment<br/>roles and construction gates] --> HR
  FARM[Florida agriculture<br/>energy and water fixtures] --> HR
  HAB[Habitat sandbox<br/>Earth, Moon and Mars resources] --> HR
  DRONE[Drone and aerial evidence<br/>aggregate site context] --> HR
  HR --> COURSE[uniStem<br/>sanitized teaching fixtures]
  HR --> DESK[Research Desk<br/>provenance receipts]
```

Machine CAD Agent remains the reusable CAD/build backend and the current home of Pocket Pal geometry. Humanoid Robotics owns the robot profile that selects those assets, whole-body simulation state, task contracts, cross-project adapters and qualification receipts. It may reference construction and research artifacts by path and digest, but it does not rewrite their gates or scientific conclusions.

The initial task contract requires a simulation-only scope and an inert object. It pins the digital robot profile, portfolio scheduling sweep, course booking source and Machine CAD storyboard. The auditor derives the modeled energy, schedule conflicts, acquire/release sequence and final human-review event from those pinned files. An eligible result authorizes a software rehearsal. Manufacturing and physical-operation flags remain false in every audit result.

Future work can add manual, fixed-arm and humanoid variants of the same task, then compare completion, missing receipts, interventions, energy and schedule conflicts. Hardware stages need their own measured evidence for balance, contact, grasping, stopping and protective functions. Fabrication files should enter this repository only after a versioned robot profile identifies their source and review state.

## Wave 4 downstream integration

Wave 4 adds strict downstream consumers for five new producer contracts, all still synthetic rehearsal bookkeeping:

- `machine-cad-agent/scripts/sweep_inert_transfer.py` emits the `pocket-pal-inert-transfer-sweep/1` symbolic grid report. `audit-sweep` re-verifies its symbolic-only flags, `checked_poses == 0`, payload × reach × variant grid arithmetic and per-variant min/max values, and re-hashes the pinned CAD sweep and variant-comparison fixtures in the workspace.
- `follow-me-drone-agent/src/follow_me/fleet_survey.py` aggregates the three pinned survey fixtures into `follow-me-synthetic-fleet-coverage/1`. `audit-fleet` re-derives each vehicle's receipt and evidence digests through the sibling replay module, re-hashes the fixture bytes with CRLF normalization, keeps the unlocated-gap vehicle unconfirmed, and checks the fleet totals.
- `bioprinting-workbench/src/custody-chain.js` emits `bioprinting-workbench/custody-chain/1`. `audit-custody` re-computes the `sorted-json-lf/1` link hashes, the previous-link linkage and the chain head, and fails closed on any reordered, duplicated or tampered link.
- `aerial-workload-study/review_decision.py` emits `synthetic-aerial-review-decision/1`. `audit-custody` verifies that decisions stay simulation-only bookkeeping, that human review remains required, and that an unconfirmed survey can never be recorded as confirmed.
- `habitat-resource-sandbox/site_comparison.py --reserve-margin-out` emits `synthetic-habitat-reserve-margin/1`. `audit-reserve-margin` verifies the boundary flags, per-site descriptive fields and shortfall arithmetic, pins the compound-stress shared-bus profile by default (`examples/compound-stress/shared-bus-profiles.json`), and accepts `--shared-bus-profile` for explicit opt-in scenario selection inside `habitat-resource-sandbox` (such as `examples/compound-stress/equipment-support-stress.json` for `examples/equipment-support-reserve-margin-check.json`). This is opt-in scenario selection rather than a global re-pin or operational authorization; outputs remain agent-run pending owner review, and energy-constrained sites are flagged without authorizing anything.

The Wave 4 manifest `interfaces/wave4-portfolio-links.json` pins the new producer modules and fixtures plus the generated example reports in `examples/`. Across all three manifests (`interfaces/portfolio-links.json` 15/15, `interfaces/wave2-portfolio-links.json` 19/19, `interfaces/wave4-portfolio-links.json` 21/21 = 55/55), `active_inputs_compatible` remains `true` with all 21 prior `active_input` pins unchanged plus two additive Wave 4 `active_input` pins (`habitat-resource-sandbox/examples/compound-stress/equipment-support-stress.json` and `humanoid-robotics/examples/equipment-support-reserve-margin-check.json`, agent-run pending owner review); 1 `planned_adapter` pin in `interfaces/portfolio-links.json` and 4 `evidence_reference` pins across `interfaces/wave2-portfolio-links.json` and `interfaces/wave4-portfolio-links.json` were refreshed as detailed in [the pin-refresh note](pin-refresh-2026-11-30.md).

## Round-2 downstream consumers

Round 2 adds two standalone bookkeeping consumers with explicit file-path inputs and fail-closed missing-record handling:

- `audit-storm-receipt` (`src/humanoid_robotics/storm_receipt.py`): independently verifies a supplied `synthetic-farm-storm-sequence/1` receipt against the actual bytes of a `synthetic-farm-storm-sequence-input/1` sequence file and a BUNKER-01 component manifest (false scope flags, actual-byte digests, BF-001 fleet identity, day order, task windows, per-interval credit arithmetic, FIFO backlog conservation, battery/water carry continuity, final stocks and totals). Receipts carrying the producer's missing-task-record markers (`yard_tasks_status: "missing"` or incomplete-totals markers) fail closed as incomplete rather than zero-work; `base_scenario_bytes_verified` stays `false` and farm physics is not replayed.
- `audit-operating-cycles` (`src/humanoid_robotics/operating_cycles.py`): independently verifies a reviewed `open-construction-equipment/operating-cycles/1` multi-day recurring operating ledger produced by `open-construction-equipment -- operating-cycles`. It re-derives daily, per-work-package and cumulative arithmetic from the supplied export bytes, keeps the one-time construction allowance out of recurring operating supply, re-checks the component-manifest pin against supplied manifest bytes, keeps all 15 `BG-*` gates UNRESOLVED and resolves optional `workPackageId` linkage against a supplied work-breakdown register. The reviewed 7-day export is bundled as `examples/operating-cycles-reviewed.json`.

All five non-`active_input` manifest pin refreshes relative to `a5b36d1` (1 `planned_adapter` pin in `interfaces/portfolio-links.json` and 4 `evidence_reference` pins across `interfaces/wave2-portfolio-links.json` and `interfaces/wave4-portfolio-links.json`) are recorded in [the pin-refresh note](pin-refresh-2026-11-30.md).

## Robot-operations registry and course fixture export

Two additive increments move the humanoid concept into portfolio operations without granting any operation:

- `examples/robot-operations-registry.json` (`humanoid-robotics/robot-operations-registry/1`) is a standalone task registry mapping concept platforms (Pocket Pal and the BF-001 yard concept) to OCE construction rows RI-015/RI-019/RI-020 and their `BW-*` work packages, rural Florida yard tasks and their role classes, habitat-resource-sandbox maintenance concepts (link-only) and the inert lab-bench receipt types accepted by `audit-custody`. `audit-robot-operations` re-hashes every pinned sibling file by explicit project/artifact path, fails closed on missing bytes or a digest mismatch, cross-checks register, work-breakdown, role-class and receipt-type linkage, requires every row to keep the simulation-only boundary flags, and reports counts per domain. The registry adds no rows to the three interface manifests and leaves the 55/55 link pins untouched.
- `tools/export_course_fixture.py` implements the roadmap Stage 1 sanitized fixture export. It reads the pinned task contract and multisite matrix and writes a deterministic sanitized scheduling fixture (`examples/course-scheduling-fixture.json`, `humanoid-robotics/course-scheduling-fixture/1`) containing only scheduling fields, robot identity, concept-reference labels, recorded input digests and false operation boundaries. Absolute paths, sibling artifact paths and evidence pins never enter the fixture, and an existing `--out` path is refused unless `--force` is passed. uniStem stays link-only: the fixture is generated and versioned inside this repository and is not written into the course repository.

## Inert Iris Desk Receipt & Wave 5 Status Sync (2026-12-06)

`audit-custody` (`src/humanoid_robotics/custody.py`) accepts both canonical `reversible-iris-color-change/desk-receipt/2` and legacy `iris-color-without-contacts/desk-receipt/1`, and `audit-robot-operations` (`src/humanoid_robotics/robot_operations.py`) maps `reversible-iris-color-change/desk-receipt/2` to the `iris-color-without-contacts/desk-receipt/1` required receipt-type slot via `LAB_RECEIPT_TYPE_ALIASES` while enforcing `human_intervention_authorized: false`, `owner_wet_lab_gates_pending: true`, and `robot_custody_scope: "evidence_and_inert_barcode_logistics_only"`. In the companion personal hobby and learning repository [`reversible-iris-color-change`](https://github.com/dylanstechmann/reversible-iris-color-change) (AI-assisted computational modeling and audit tooling; crediting `GSE199013`, RCSB PDB, AlphaFold DB, Sarna & Swartz 1988, `RDKit`, `SciPy`, `NumPy`, `AnnData`, and `Matplotlib`), Waves 1–4 are merged on `main` (`dc19424`), while Wave 5 (LHS/PRCC uncertainty sweeps, 10-run `verify_wave_receipts.py --check-explorer`, owner-reviewable CRO pre-review drafts with `$0` committed spend / `0` quotes sent, and `docs/iris-research-explorer.html` targeting <https://dylanstechmann.github.io/reversible-iris-color-change/>) is pending Wave 5 PR merge and Pages activation. All `interfaces/*.json` SHA-256 pins in `humanoid-robotics` remain unchanged.
