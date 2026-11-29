# Humanoid Robotics

This personal hobby and learning project is the coordination layer for humanoid robot concepts used across the owner's farm, habitat, construction, laboratory and research-software projects. Development is AI-assisted. Outputs are agent-run until the owner or another named reviewer records a review.

The repository starts with software-only task contracts and evidence checks. It owns whole-robot profiles, cross-project task adapters, simulation receipts and qualification evidence. `machine-cad-agent` remains the CAD and geometry backend. Open Construction Equipment owns construction work packages and gates. The farm and habitat projects own their resource models. `uniStemCourseSimulators` owns teaching material.

## Current seed and CLI commands

`robots/pocket-pal/profile.json` registers Pocket Pal as the first digital concept. The bundled inert tote handoff pins the robot profile, scheduling sweep, course schedule and Machine CAD storyboard. The audit derives the 11:00 booking, modeled energy, custody sequence and final human review from those files. Passing an audit makes a task eligible for a simulated rehearsal or inert receipt handling only. It never grants manufacturing release or physical operation authority.

Run the six CLI checks and test suite from this folder with Python 3.11 or later:

```sh
PYTHONPATH=src python -m humanoid_robotics audit-task examples/inert-tote-handoff.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/portfolio-links.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/wave2-portfolio-links.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-variants examples/inert-transfer-variants.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-multisite examples/multisite-rehearsal-matrix.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-readiness examples/pocket-pal-readiness-check.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-custody <path-to-inert-receipt.json>
PYTHONPATH=src python -m unittest discover -s tests
```

- `audit-task`: audits a simulation-only task contract against pinned robot profile, scheduling sweep, course booking and storyboard artifacts.
- `audit-links`: verifies SHA-256 pins and repository boundaries in `interfaces/portfolio-links.json` (15 baseline links) and `interfaces/wave2-portfolio-links.json` (19 Wave 2 cross-portfolio links).
- `audit-variants`: compares manual-fixture, stationary-arm and Pocket Pal humanoid inert transfer concepts (`checked_poses == 0`, synthetic assumptions only).
- `audit-multisite`: evaluates multi-site simulation rehearsal eligibility across elevated rural Florida agriculture, Earth/Moon/Mars subsurface habitats, explicitly deferred deep-space spaceship scope and gate-blocked BUNKER-01 construction concepts.
- `audit-readiness`: audits Stage 0–4 qualification gates against `machine-cad-agent` unmeasured hardware references and unresolved BUNKER-01 `BG-*` construction gates (`eligible_for_fabrication: false`).
- `audit-custody`: validates a single research-side receipt (`baseevidence-desk-receipt/1`, `iris-color-without-contacts/desk-receipt/1`, `bioprinting-workbench/inert-custody-receipt/1`, or `organoid-size-interval-handoff/1`) strictly as an inert logistics record with no biological or operational claims.

Both `interfaces/portfolio-links.json` and `interfaces/wave2-portfolio-links.json` pin active inputs and evidence references across Machine CAD Agent, Open Construction Equipment, rural Florida agriculture, Habitat Resource Sandbox, the follow-drone and aerial-workload evidence chain, uniStem, artificial-womb support modeling, DNA-editing evidence, bioprinting, Research Desk, both organoid projects and iris research. Research-side links are receipt and custody references. They do not define biological procedures or robot permissions.

See [architecture and ownership](docs/architecture.md) for repository boundaries and the [roadmap](docs/roadmap.md) for the path from symbolic simulation through whole-body modeling, subsystem evidence and fabrication readiness.
