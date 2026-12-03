# Settlement-007 Operations Contribution (`operations-contribution/5`)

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

This document records the Phase 2 `settlement-007` deliverable implemented in
`src/humanoid_robotics/settlement_007.py` for the `robotics-bay` zone
(`humanoid-robotics`), backed by the vendored hub contract
`src/humanoid_robotics/settlement_007_contract.py` and canonical 9-site / 14-active-repo
scenario `examples/settlement-007/scenario.json` (primary stationary-first tie-break
policy `prefer_non_humanoid_stationary_first`, with `standard` retained for legacy
comparison). The companion Phase 4.3 Stage-0 to Stage-1 parametric GD&T, analytical `R0`
kinematic envelope, and Stage-1 bench-fixture metrology specification is delivered in
[docs/settlement-007-stage0-stage1-spec.md](settlement-007-stage0-stage1-spec.md).

## Upstream inputs, credits, and non-regression boundary

- **`settlement-007` contract & scenario (`habitat-resource-sandbox`):**
  vendored byte-exact as `examples/settlement-007/scenario.json` (`16908` B,
  `settlement-operations-scenario/5`) and `src/humanoid_robotics/settlement_007_contract.py`
  (`107744` B, `operations-contribution/5` validator). Retains all 9 sites (including
  `deep-space-ship` as `comparative_transit_ledger` via the 5/5 synthetic physical
  ledgers pinned in `base_scenario`), preserves the 14 active repositories across 10
  zones, pins the 6 pruned `settlement-004` repositories read-only in `retired_repos`,
  sets `primary_tie_break_mode: "prefer_non_humanoid_stationary_first"` (with
  `legacy_comparison_tie_break_mode: "standard"`), adds optional fail-closed
  `virtual_cell_tool_hooks` catalog entries strictly capped at
  `in_silico_or_synthetic_only`, and enforces strict live-dependency and
  `owner-s3-adjudication-worksheet/1` validation.
- **Frozen `settlement-006` inputs (untouched):**
  `examples/settlement-006/scenario.json`,
  `examples/settlement-006/operations-contribution.json`,
  `examples/settlement-006/matched-payback-burst-thermal-and-readiness.json`,
  `examples/settlement-006/hub/*`,
  `src/humanoid_robotics/settlement_006.py`,
  `src/humanoid_robotics/settlement_006_contract.py`, and
  `src/humanoid_robotics/settlement_006_audit.py`.
- **Frozen `settlement-001` through `settlement-005` inputs (untouched):**
  `examples/settlement-004/fleet-relief-analysis.json` (used read-only to source the
  anchored `deep-space-ship` `21` h/wk duty pool, `2.5` h/wk self-maintenance, and
  `1.2` h/wk onboard additive spares request), `examples/settlement-002/contribution.json`,
  `examples/settlement-002/spares-requests.json`,
  `examples/robot-operations-registry.json`, `robots/pocket-pal/profile.json`, and all
  files under `examples/settlement-001/*` through `examples/settlement-006/*` remain
  completely untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# 1. Emit the deterministic 9-site operations-contribution/5 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-007 \
  --out examples/settlement-007/operations-contribution.json --force

# 2. Verify vendored contract/scenario pins, schema/source_ref checks, and byte-exact determinism
PYTHONPATH=src python3 -B -m humanoid_robotics.settlement_007 check

# 3. Validate scenario and contribution against the vendored settlement-007 contract
python3 -B src/humanoid_robotics/settlement_007_contract.py validate-scenario \
  examples/settlement-007/scenario.json
python3 -B src/humanoid_robotics/settlement_007_contract.py validate-contribution \
  examples/settlement-007/operations-contribution.json \
  --scenario examples/settlement-007/scenario.json \
  --repo-root .

# 4. Run the full unit test suite
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

`emit-settlement-007` decodes inputs strictly (rejecting duplicate keys and non-finite
constants), verifies `base_scenario` pins against `settlement-006` (including the
pinned Phase 3 `settlement-006` allocation, `deep-space-radiator-o2-closure.json`,
`habitat-bus-closure-study.json`, and frozen `deep-space-ship-ledgers-v2.json`
digests), validates `R0`, `checked_poses=0`, `simulation_only=true`, and
`sterile_fluid_path=false` governance boundaries, emits canonical UTF-8 LF JSON
(`indent=2`, `sort_keys=True`), and enforces symlink, symlink-parent, directory, and
unforced-overwrite guards on `--out`.

## Operations contribution (`examples/settlement-007/operations-contribution.json`)

Schema: `operations-contribution/5`, `scenario_id: "settlement-007"`,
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

Exact parity with `settlement-004`, `settlement-005`, and `settlement-006`:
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
  `instrument_operation`, or biological/clinical intervention claim). Optional
  `virtual_cell_tool_hooks` are omitted because `humanoid-robotics` authors no
  virtual-cell models.
- **Completed Phase 4.3 work:** The Stage-0 to Stage-1 parametric GD&T, analytical `R0`
  kinematic workstation envelope, and Stage-1 inert bench-fixture metrology specification
  is delivered in
  [docs/settlement-007-stage0-stage1-spec.md](settlement-007-stage0-stage1-spec.md)
  (`examples/settlement-007/cap-inc-stage0-stage1-spec.json`) without modifying the
  frozen Phase 2 `examples/settlement-007/operations-contribution.json` bytes.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-007/scenario.json` (vendored hub scenario) | `16908` | `c116fd948ed6bd31aa4b4f4145330ab20ae06b77cb656273a021050c145ab475` |
| `src/humanoid_robotics/settlement_007_contract.py` (vendored hub contract) | `107744` | `90c3245a41067833281c309ffb885be0e30c7be7a5256885f92b5f444c2f511e` |
| `examples/settlement-007/operations-contribution.json` (frozen Phase 2) | `17255` | `8da209b41f0b838e1df8ca5aef4c2bd12fc552948bba807d27b1d732922f0695` |
