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
