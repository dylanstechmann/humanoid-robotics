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
- `habitat-resource-sandbox/site_comparison.py --reserve-margin-out` emits `synthetic-habitat-reserve-margin/1`. `audit-reserve-margin` verifies the boundary flags, per-site descriptive fields and shortfall arithmetic, pins the compound-stress shared-bus profile, and flags energy-constrained sites without authorizing anything.

The Wave 4 manifest `interfaces/wave4-portfolio-links.json` pins the new producer modules and fixtures plus the generated example reports in `examples/`. Two Wave 2 evidence-reference pins were refreshed for Wave A's intentional edits to `organoid-oxygen-lab/src/oxygenlab/phenotyping_intake.py` and `organoid-phenotyping/src/organoidphenotyping/oxygen_size_export.py`; the baseline `interfaces/portfolio-links.json` remains untouched at 15/15 matching pins.
