# Settlement-005 Operations Contribution (`operations-contribution/3`)

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, weekly task hours, humanoid
> capabilities, and wear-part spares fabrication requests are synthetic and illustrative.
> Pocket Pal remains strictly at `digital_concept` / `R0` with `checked_poses == 0`,
> `simulation_only=true`, `physical_operation_authorized=false`,
> `sterile_fluid_path=false`, `human_review_required=true`,
> `manufacturing_release=false`, `fabrication_release=false`, and
> `eligible_for_fabrication=false`. `BG-001..015` remain `UNRESOLVED`, `sustainability`
> remains `not_assessed`, and on `deep-space-ship` `physical_flight_ready=false` and
> `habitability_assessed=false`. No flight, physical robot, fabrication, clinical,
> wet-lab, habitation, life-support, agronomic, or construction readiness is claimed.

This document records the Phase 2 `settlement-005` deliverable implemented in
`src/humanoid_robotics/settlement_005.py` for the `robotics-bay` zone
(`humanoid-robotics`), backed by the vendored hub contract
`src/humanoid_robotics/settlement_005_contract.py` and canonical 9-site / 14-active-repo
scenario `examples/settlement-005/scenario.json`, and links to the Phase 4.2 analysis
(`examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json`,
`src/humanoid_robotics/cap_inc_impact_v2.py`).

## Upstream inputs, credits, and non-regression boundary

- **`settlement-005` contract & scenario (`habitat-resource-sandbox`):**
  vendored byte-exact as `examples/settlement-005/scenario.json` (`15581` B,
  `settlement-operations-scenario/3`) and `src/humanoid_robotics/settlement_005_contract.py`
  (`66976` B, `operations-contribution/3` validator). Retains all 9 sites (including
  `deep-space-ship` as `comparative_transit_ledger` via the 5/5 synthetic physical
  ledgers pinned in `base_scenario`), narrows the active portfolio to 14 repositories
  across 10 zones, pins the 6 pruned `settlement-004` repositories read-only in
  `retired_repos`, and enforces strict live-dependency validation.
- **Frozen `settlement-004` inputs (untouched):**
  `examples/settlement-004/fleet-relief-analysis.json` (used read-only to source the
  anchored `deep-space-ship` `21` h/wk duty pool, `2.5` h/wk self-maintenance, and
  `1.2` h/wk onboard additive spares request), `examples/settlement-004/scenario.json`,
  `examples/settlement-004/operations-contribution.json`,
  `examples/settlement-004/cap-inc-simulation-impact.json`,
  `src/humanoid_robotics/settlement_004.py`,
  `src/humanoid_robotics/settlement_004_contract.py`, and
  `src/humanoid_robotics/cap_inc_impact.py`.
- **Frozen `settlement-002` & registry inputs (untouched):**
  `examples/settlement-002/contribution.json`, `examples/settlement-002/spares-requests.json`,
  `examples/robot-operations-registry.json`, and `robots/pocket-pal/profile.json`.
- **Untouched prior waves:** All files under `examples/settlement-001/*`,
  `examples/settlement-002/*`, `examples/settlement-003/*`, `examples/settlement-004/*`,
  `src/humanoid_robotics/settlement_operations.py`,
  `src/humanoid_robotics/settlement_004.py`,
  `src/humanoid_robotics/settlement_004_contract.py`, and
  `src/humanoid_robotics/cap_inc_impact.py` remain completely untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# 1. Emit the deterministic 9-site operations-contribution/3 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-005 \
  --out examples/settlement-005/operations-contribution.json --force

# 2. Validate scenario and contribution against the vendored settlement-005 contract
python3 -B src/humanoid_robotics/settlement_005_contract.py validate-scenario \
  examples/settlement-005/scenario.json
python3 -B src/humanoid_robotics/settlement_005_contract.py validate-contribution \
  examples/settlement-005/operations-contribution.json \
  --scenario examples/settlement-005/scenario.json \
  --repo-root .

# 3. Phase 4.2: emit targeted fleet-relief, orbital closure & 4-increment payback analysis
PYTHONPATH=src python3 -B -m humanoid_robotics emit-targeted-fleet-relief \
  --out examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json --force

# 4. Run the full unit test suite
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

`emit-settlement-005` decodes inputs strictly (rejecting duplicate keys and non-finite
constants), verifies `base_scenario` pins against `settlement-004`, validates `R0` and
`simulation_only` governance boundaries, emits canonical UTF-8 LF JSON (`indent=2`,
`sort_keys=True`), and enforces symlink, symlink-parent, directory, and
unforced-overwrite guards on `--out`.

## Operations contribution (`examples/settlement-005/operations-contribution.json`)

Schema: `operations-contribution/3`, `scenario_id: "settlement-005"`,
`repo: "humanoid-robotics"`, `zone_id: "robotics-bay"`.

### 1. Humanoid capabilities (`9` sites, `300.38001` h/wk baseline, all `R0`)

One `humanoid` capability per site (`readiness: "R0"`,
`max_safety_class: "S2_human_in_loop"`), retaining the honest 5-skill `R0` mapping
derived from `examples/robot-operations-registry.json` (leaving wet-lab
`liquid_handling`, `sterile_technique`, `instrument_operation`, and live-crop skills as
explicit `R0` gaps):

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

Exact parity with `settlement-004`:
- **Self-maintenance (`3` tasks, `machine_maintenance`, `S2_human_in_loop`):**
  - `humanoid-robotics:actuator-seal-maintenance`: `3` h/wk across 7 active crewed sites (`declared_assumption`, `examples/settlement-002/spares-requests.json`).
  - `humanoid-robotics:satellite-actuator-seal-inspection`: `1` h/wk on `satellite-platform` (`declared_assumption`, `examples/settlement-002/spares-requests.json`).
  - `humanoid-robotics:deep-space-anchored-unit-self-maintenance`: `2.5` h/wk on `deep-space-ship` (`declared_assumption`, `examples/settlement-004/fleet-relief-analysis.json`).
- **Wear-part spares fabrication (`7` tasks, `additive_fabrication`, `S1_supervised_low_risk`):**
  - `humanoid-robotics:wear-part-spares-fabrication-deep-space-ship`: `1.2` h/wk (`declared_assumption`, onboard compact additive fab bay with zero local ISRU, `examples/settlement-004/fleet-relief-analysis.json`).
  - Six derived site requests (`examples/settlement-002/spares-requests.json`): `earth-subsurface` (`2.42895` h/wk), `earth-underwater` (`2.2512` h/wk), `mars-subsurface` (`2.799548` h/wk), `moon-subsurface` (`2.986927` h/wk), `orbital-station` (`0.814275` h/wk), and `sky-island` (`2.1126` h/wk).

### 3. Live-dependency hygiene & longevity boundary

- **Retired repo removed:** `organoid-phenotyping` (pruned between `settlement-004` and
  `settlement-005` and recorded read-only in `scenario.retired_repos`) is dropped from
  `dependencies`. External CAD reference `machine-cad-agent` (not one of the 14
  `settlement-005` `contributing_repos`) is likewise omitted from `dependencies` and
  documented as an external CAD boundary in `gates`.
- **Active dependencies (`7` repos, all in `scenario.contributing_repos`):**
  `bioprinting-workbench`, `follow-me-drone-agent`, `habitat-resource-sandbox`,
  `iris-color-without-contacts`, `open-construction-equipment`,
  `rural-florida-agriculture`, and `uniStemCourseSimulators`.
- **Longevity boundary:** `longevity_links: []` with an honest non-empty `longevity_note`
  confirming all lab-bench registry operations are strictly inert logistics receipts
  (`sterile_fluid_path=false`, no `liquid_handling`, `sterile_technique`,
  `instrument_operation`, or biological/clinical intervention claim).

## Phase 4.2 targeted fleet-relief & orbital-station closure

Following the Phase 3 14-active-repo hub allocation (`habitat-resource-sandbox` commit
`77cce813e8e77cc1556fadc1c169bbdbab8464cf`, `allocation.json` SHA-256 `9fb0aadcd290...`),
four compact Phase 3 CSVs are vendored byte-exact under `examples/settlement-005/allocation/`,
and `emit-targeted-fleet-relief` (`src/humanoid_robotics/cap_inc_impact_v2.py`) emits
`examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json`
(`humanoid-targeted-fleet-relief-and-orbital-closure/1`) documenting the 4-way relief
comparison (targeted 3-site relief `+105` h/wk / `+210` kWh/wk reaching `0` saturated sites
and the exact `151` h/wk `S3` floor, saving `189` h/wk = `378` kWh/wk = `64.2857%` added
capacity charging and `96` kWh/wk allocated charging vs. full 8-site relief, plus the
`+23.819993` h/wk analytical duty-cycle lower bound), `orbital-station` closure under 2
anchored units (`36.5/42` h/wk, `5.5` h/wk spare — no 3rd orbital unit needed),
cross-class displacement & least-displacement sensitivity, updated 4-increment `CAP-INC`
simulated `R0` fab payback (`301 / 219.5 = 1.371298` wk; `346 / 219.5 = 1.57631` wk
8-site), and `7/7` dual `settlement-002` adjusted robot surplus clearance. See
[settlement-005 targeted fleet-relief & orbital closure](settlement-005-targeted-fleet-relief.md).

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-005/scenario.json` (vendored hub scenario) | `15581` | `0be359efe13d7fd471f9e825d8a384507638dda0080895e984ff94ad61611217` |
| `src/humanoid_robotics/settlement_005_contract.py` (vendored hub contract) | `66976` | `e7835fac2ac0c7d4af753f0c92c229546ca0ee2c5e6a015a1b4ac8db3dfd5607` |
| `examples/settlement-005/operations-contribution.json` (frozen Phase 2) | `16659` | `3f6b1a3c3f39d2541d4e30654e9d9a42c540683af22f149d58886838a3904dc0` |
| `examples/settlement-005/allocation/counterfactual-cap-inc.csv` (vendored Phase 3, hub `77cce813`) | `9175` | `2bdaa2ff855fbb68b980bcdedbb961bbfa1a27d60372391f6ccf218fec711ba4` |
| `examples/settlement-005/allocation/energy-thermal-overlay.csv` (vendored Phase 3, hub `77cce813`) | `4311` | `ddea3d440b0652ba734f93030590a1f3311d415f5f1f3940abb4d1ea7c190df3` |
| `examples/settlement-005/allocation/site-summary.csv` (vendored Phase 3, hub `77cce813`) | `1841` | `e81a89b9531c046f522dccbdb310d5dde5e80d1d0f9692a23ff97f3fc81e0c98` |
| `examples/settlement-005/allocation/humanoid-skill-gaps.csv` (vendored Phase 3, hub `77cce813`) | `1972` | `9b7fb1d1f3ff490c8da1d4c50ba555e72c2c9fb7c65058e142b2d1213d8d1019` |
| `examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json` | `124930` | `824e606aba3ab792854a3dd79015267069552525b8473dc947c0f8c37a4667e2` |
