# Settlement-006 Operations Contribution (`operations-contribution/4`)

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, weekly task hours, humanoid
> capabilities, and wear-part spares fabrication requests are synthetic and illustrative.
> Pocket Pal remains strictly at `digital_concept` / `R0` with `checked_poses=0`,
> `simulation_only=true`, `physical_operation_authorized=false`,
> `sterile_fluid_path=false`, `human_review_required=true`,
> `manufacturing_release=false`, `fabrication_release=false`, and
> `eligible_for_fabrication=false`. `BG-001..015` remain `UNRESOLVED`, `sustainability`
> remains `not_assessed`, and on `deep-space-ship` `physical_flight_ready=false` and
> `habitability_assessed=false`. No flight, physical robot, fabrication, clinical,
> wet-lab, habitation, life-support, agronomic, or construction readiness is claimed.

This document records the Phase 2 `settlement-006` deliverable implemented in
`src/humanoid_robotics/settlement_006.py` for the `robotics-bay` zone
(`humanoid-robotics`), backed by the vendored hub contract
`src/humanoid_robotics/settlement_006_contract.py` and canonical 9-site / 14-active-repo
scenario `examples/settlement-006/scenario.json` (primary stationary-first tie-break
policy `prefer_non_humanoid_stationary_first`, with `standard` retained for legacy
comparison). Phase 4 matched-payback and burst-thermal auditing is deferred until after
Hub Phase 3 allocation.

## Upstream inputs, credits, and non-regression boundary

- **`settlement-006` contract & scenario (`habitat-resource-sandbox`):**
  vendored byte-exact as `examples/settlement-006/scenario.json` (`16069` B,
  `settlement-operations-scenario/4`) and `src/humanoid_robotics/settlement_006_contract.py`
  (`96957` B, `operations-contribution/4` validator). Retains all 9 sites (including
  `deep-space-ship` as `comparative_transit_ledger` via the 5/5 synthetic physical
  ledgers pinned in `base_scenario`), preserves the 14 active repositories across 10
  zones, pins the 6 pruned `settlement-004` repositories read-only in `retired_repos`,
  sets `primary_tie_break_mode: "prefer_non_humanoid_stationary_first"` (with
  `legacy_comparison_tie_break_mode: "standard"`), and enforces strict live-dependency
  and `owner-s3-adjudication-worksheet/1` validation.
- **Frozen `settlement-005` inputs (untouched):**
  `examples/settlement-005/scenario.json`,
  `examples/settlement-005/operations-contribution.json`,
  `examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json`,
  `examples/settlement-005/allocation/*`,
  `src/humanoid_robotics/settlement_005.py`,
  `src/humanoid_robotics/settlement_005_contract.py`, and
  `src/humanoid_robotics/cap_inc_impact_v2.py`.
- **Frozen `settlement-004` & prior inputs (untouched):**
  `examples/settlement-004/fleet-relief-analysis.json` (used read-only to source the
  anchored `deep-space-ship` `21` h/wk duty pool, `2.5` h/wk self-maintenance, and
  `1.2` h/wk onboard additive spares request), `examples/settlement-002/contribution.json`,
  `examples/settlement-002/spares-requests.json`,
  `examples/robot-operations-registry.json`, `robots/pocket-pal/profile.json`, and all
  files under `examples/settlement-001/*` through `examples/settlement-005/*` remain
  completely untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# 1. Emit the deterministic 9-site operations-contribution/4 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-006 \
  --out examples/settlement-006/operations-contribution.json --force

# 2. Verify vendored contract/scenario pins, schema/source_ref checks, and byte-exact determinism
PYTHONPATH=src python3 -B -m humanoid_robotics.settlement_006 check

# 3. Validate scenario and contribution against the vendored settlement-006 contract
python3 -B src/humanoid_robotics/settlement_006_contract.py validate-scenario \
  examples/settlement-006/scenario.json
python3 -B src/humanoid_robotics/settlement_006_contract.py validate-contribution \
  examples/settlement-006/operations-contribution.json \
  --scenario examples/settlement-006/scenario.json \
  --repo-root .

# 4. Run the full unit test suite
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

`emit-settlement-006` decodes inputs strictly (rejecting duplicate keys and non-finite
constants), verifies `base_scenario` pins against `settlement-005` (including the
pinned Phase 3 `settlement-005` allocation and frozen `deep-space-ship-ledgers-v2.json`
digests), validates `R0`, `checked_poses=0`, `simulation_only=true`, and
`sterile_fluid_path=false` governance boundaries, emits canonical UTF-8 LF JSON
(`indent=2`, `sort_keys=True`), and enforces symlink, symlink-parent, directory, and
unforced-overwrite guards on `--out`.

## Operations contribution (`examples/settlement-006/operations-contribution.json`)

Schema: `operations-contribution/4`, `scenario_id: "settlement-006"`,
`repo: "humanoid-robotics"`, `zone_id: "robotics-bay"`.

### 1. Humanoid capabilities (`9` sites, `300.38001` h/wk baseline, all `R0`)

One `humanoid` capability per site (`readiness: "R0"`,
`max_safety_class: "S2_human_in_loop"`), retaining the exact 9-site baseline and honest
5-skill `R0` mapping derived from `examples/robot-operations-registry.json` (leaving
wet-lab `liquid_handling`, `sterile_technique`, `instrument_operation`, and live-crop
skills as explicit `R0` gaps):

| Site | Tier | Hours/wk | Status | Skills (`R0`, `<= S2`) | Source ref |
| --- | --- | ---: | --- | --- | --- |
| `earth-subsurface` | `priority_integrated` | `53.700003` | `derived` | 4 terrestrial | `examples/settlement-002/contribution.json` |
| `moon-subsurface` | `priority_integrated` | `41.205003` | `derived` | 4 terrestrial | `examples/settlement-002/contribution.json` |
| `mars-subsurface` | `priority_integrated` | `44.475004` | `derived` | 4 terrestrial | `examples/settlement-002/contribution.json` |
| `earth-underwater` | `comparative_exploration` | `42` | `derived` | 4 terrestrial | `examples/settlement-002/contribution.json` |
| `orbital-station` | `comparative_exploration` | `21` | `derived` | 5 microgravity | `examples/settlement-002/contribution.json` |
| `satellite-platform` | `comparative_exploration` | `7` | `derived` | 4 tethered microgravity | `examples/settlement-002/contribution.json` |
| `sky-island` | `comparative_exploration` | `42` | `derived` | 4 terrestrial | `examples/settlement-002/contribution.json` |
| `earth-surface-rural-florida` | `terrestrial_field_site` | `28` | `declared_assumption` | 4 terrestrial | `examples/robot-operations-registry.json` |
| `deep-space-ship` | `comparative_transit_ledger` | `21` | `declared_assumption` | 5 microgravity | `examples/settlement-004/fleet-relief-analysis.json` |
| **Total baseline** | **9 sites** | **`300.38001`** | — | **5 distinct skills** | — |

### 2. Robotics-bay tasks (`10` tasks)

Exact parity with `settlement-004` and `settlement-005`:
- **Self-maintenance (`3` tasks, `machine_maintenance`, `S2_human_in_loop`):**
  - `humanoid-robotics:actuator-seal-maintenance`: `3` h/wk across 7 active crewed sites (`declared_assumption`, `examples/settlement-002/spares-requests.json`).
  - `humanoid-robotics:satellite-actuator-seal-inspection`: `1` h/wk on `satellite-platform` (`declared_assumption`, `examples/settlement-002/spares-requests.json`).
  - `humanoid-robotics:deep-space-anchored-unit-self-maintenance`: `2.5` h/wk on `deep-space-ship` (`declared_assumption`, `examples/settlement-004/fleet-relief-analysis.json`).
- **Wear-part spares fabrication (`7` tasks, `additive_fabrication`, `S1_supervised_low_risk`):**
  - `humanoid-robotics:wear-part-spares-fabrication-deep-space-ship`: `1.2` h/wk (`declared_assumption`, onboard compact additive fab bay with zero local ISRU, `examples/settlement-004/fleet-relief-analysis.json`).
  - Six derived site requests (`examples/settlement-002/spares-requests.json`): `earth-subsurface` (`2.42895` h/wk), `earth-underwater` (`2.2512` h/wk), `mars-subsurface` (`2.799548` h/wk), `moon-subsurface` (`2.986927` h/wk), `orbital-station` (`0.814275` h/wk), and `sky-island` (`2.1126` h/wk).

### 3. Live-dependency hygiene, longevity boundary, and Phase 4 scope

- **Active dependencies (`7` repos, all in `scenario.contributing_repos`):**
  `bioprinting-workbench`, `follow-me-drone-agent`, `habitat-resource-sandbox`,
  `iris-color-without-contacts`, `open-construction-equipment`,
  `rural-florida-agriculture`, and `uniStemCourseSimulators`.
  Retired `organoid-phenotyping` (pinned read-only in `scenario.retired_repos`) and
  external CAD reference `machine-cad-agent` remain excluded from live dependencies.
- **Longevity boundary:** `longevity_links: []` with an honest non-empty `longevity_note`
  confirming all lab-bench registry operations are strictly inert logistics receipts
  (`sterile_fluid_path=false`, no `liquid_handling`, `sterile_technique`,
  `instrument_operation`, or biological/clinical intervention claim).
- **Deferred Phase 4 work:** Matched-payback and burst-thermal auditing under the
  `prefer_non_humanoid_stationary_first` allocation will be added in Phase 4 after Hub
  Phase 3 completes, without modifying the frozen Phase 2
  `examples/settlement-006/operations-contribution.json` bytes.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-006/scenario.json` (vendored hub scenario) | `16069` | `ede4fbba0218b1fc2a05c4cf329e0730f952c81094161a45395d13ed16e92ff8` |
| `src/humanoid_robotics/settlement_006_contract.py` (vendored hub contract) | `96957` | `334ecabac318a5b1de02e80c9c0de48862f680bea3ca8269428d02e5cadc6aca` |
| `examples/settlement-006/operations-contribution.json` (frozen Phase 2) | `17132` | `279e6b7857cc9a92f2965f5ba5693f741b17430031f57c1fdff7a89581a9cdc3` |
