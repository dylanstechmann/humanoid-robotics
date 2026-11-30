# Humanoid Robotics

This personal hobby and learning project is the coordination layer for humanoid robot concepts used across the owner's farm, habitat, construction, laboratory and research-software projects. Development is AI-assisted. Outputs are agent-run until the owner or another named reviewer records a review.

The repository starts with software-only task contracts and evidence checks. It owns whole-robot profiles, cross-project task adapters, simulation receipts and qualification evidence. `machine-cad-agent` remains the CAD and geometry backend. Open Construction Equipment owns construction work packages and gates. The farm and habitat projects own their resource models. `uniStemCourseSimulators` owns teaching material.

## Current seed and CLI commands

`robots/pocket-pal/profile.json` registers Pocket Pal as the first digital concept. The bundled inert tote handoff pins the robot profile, scheduling sweep, course schedule and Machine CAD storyboard. The audit derives the 11:00 booking, modeled energy, custody sequence and final human review from those files. Passing an audit makes a task eligible for a simulated rehearsal or inert receipt handling only. It never grants manufacturing release or physical operation authority.

Run the nine CLI commands and the test suite from this folder with Python 3.11 or later:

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
PYTHONPATH=src python -m unittest discover -s tests
```

- `audit-task`: audits a simulation-only task contract against pinned robot profile, scheduling sweep, course booking and storyboard artifacts.
- `audit-links`: verifies SHA-256 pins and repository boundaries in `interfaces/portfolio-links.json` (15 baseline links), `interfaces/wave2-portfolio-links.json` (19 Wave 2 cross-portfolio links) and `interfaces/wave4-portfolio-links.json` (19 Wave 4 downstream-integration links).
- `audit-variants`: compares manual-fixture, stationary-arm and Pocket Pal humanoid inert transfer concepts (`checked_poses == 0`, synthetic assumptions only).
- `audit-multisite`: evaluates simulation rehearsal eligibility for elevated rural Florida agriculture, Earth/Moon/Mars subsurface habitats and gate-blocked BUNKER-01 construction concepts. The bundled matrix pins an optional deep-space concept record to document its current deferral. Matrices for the integrated sites can omit that record. Standalone spacecraft and underwater exploration belongs in the habitat sandbox.
- `audit-readiness`: audits Stage 0–4 qualification gates against `machine-cad-agent` unmeasured hardware references and unresolved BUNKER-01 `BG-*` construction gates (`eligible_for_fabrication: false`).
- `audit-custody`: validates a single research-side receipt (`baseevidence-desk-receipt/1`, `iris-color-without-contacts/desk-receipt/1`, `bioprinting-workbench/inert-custody-receipt/1`, `bioprinting-workbench/custody-chain/1`, `organoid-size-interval-handoff/1`, or `synthetic-aerial-review-decision/1`) strictly as an inert logistics record with no biological or operational claims. Hash-linked custody chains are re-derived link by link, and aerial review decisions can never confirm an unconfirmed survey.
- `audit-sweep`: audits the generated `pocket-pal-inert-transfer-sweep/1` report (payload × reach grid over the manual, fixed-arm and humanoid variants) for symbolic-only flags, `checked_poses == 0`, grid and per-variant min/max arithmetic, and the Machine CAD fixture SHA pins (`eligible_for_symbolic_comparison`).
- `audit-fleet`: verifies the aggregate `follow-me-synthetic-fleet-coverage/1` document: false control, gate and autonomy flags, recomputed per-vehicle receipt, evidence and fixture digests from the sibling drone replay, the unlocated-gap vehicle staying unconfirmed, and the fleet totals arithmetic (`eligible_for_symbolic_rehearsal`).
- `audit-reserve-margin`: audits a `synthetic-habitat-reserve-margin/1` export from the compound-stress shared-bus replays: boundary flags, per-site descriptive fields, shortfall-ratio arithmetic and the shared-bus profile pin. Energy-constrained sites are flagged descriptively and no site is authorized (`eligible_for_rehearsal_bookkeeping`).

The three manifests pin active inputs and evidence references across Machine CAD Agent, Open Construction Equipment, rural Florida agriculture, Habitat Resource Sandbox, the follow-drone and aerial-workload evidence chain, uniStem, artificial-womb support modeling, DNA-editing evidence, bioprinting, Research Desk, both organoid projects and iris research. Wave 4 additionally pins the symbolic inert-transfer sweep producer and fixture, the fleet survey module, the custody-chain module, the aerial review-decision and rollup modules, the reserve-margin exporter and its compound-stress profile, and the new operating-cycles, storm-sequence, habitat duty-sweep, coverage-audit, group-sweep, series-diff and scenario-coverage modules. Research-side links are receipt and custody references. They do not define biological procedures or robot permissions.

See [architecture and ownership](docs/architecture.md) for repository boundaries and the [roadmap](docs/roadmap.md) for the path from symbolic simulation through whole-body modeling, subsystem evidence and fabrication readiness.
