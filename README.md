# Humanoid Robotics

This personal hobby and learning project is the coordination layer for humanoid robot concepts used across the owner's farm, habitat, construction, laboratory and research-software projects. Development is AI-assisted. Outputs are agent-run until the owner or another named reviewer records a review.

The repository starts with software-only task contracts and evidence checks. It owns whole-robot profiles, cross-project task adapters, simulation receipts and qualification evidence. `machine-cad-agent` remains the CAD and geometry backend. Open Construction Equipment owns construction work packages and gates. The farm and habitat projects own their resource models. `uniStemCourseSimulators` owns teaching material.

## Current seed

`robots/pocket-pal/profile.json` registers Pocket Pal as the first digital concept. The bundled inert tote handoff pins the robot profile, scheduling sweep, course schedule and Machine CAD storyboard. The audit derives the 11:00 booking, modeled energy, custody sequence and final human review from those files. Passing the audit makes the task eligible for a simulated rehearsal only. It never grants manufacturing release or physical operation authority.

Run the checks from this folder with Python 3.11 or later.

```sh
PYTHONPATH=src python -m humanoid_robotics audit-task examples/inert-tote-handoff.json --workspace ..
PYTHONPATH=src python -m humanoid_robotics audit-links interfaces/portfolio-links.json --workspace ..
PYTHONPATH=src python -m unittest discover -s tests
```

The portfolio-link manifest pins active inputs and maps planned adapters for Machine CAD Agent, Open Construction Equipment, rural Florida agriculture, Habitat Resource Sandbox, the follow-drone evidence chain, uniStem, artificial-womb support modeling, DNA-editing evidence, bioprinting, Research Desk, both organoid projects and iris research. Research-side links are receipt and custody references. They do not define biological procedures or robot permissions.

See [architecture and ownership](docs/architecture.md) for repository boundaries and the [roadmap](docs/roadmap.md) for the path from symbolic simulation through whole-body modeling, subsystem evidence and fabrication readiness.

