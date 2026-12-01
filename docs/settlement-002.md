# Settlement-002 7-site contribution and fabrication-spares request ledger

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, zones, service links, fleet allocations,
> and wear-part spares requests are synthetic and illustrative. `BG-001..015` remain
> `UNRESOLVED`, `sustainability` remains `not_assessed`, integrated `deep-space-ship`
> remains deferred (`examples/spaceship-concept-boundary.json`), and
> `simulation_only=true`, `physical_operation_authorized=false`,
> `fabrication_release=false`, `eligible_for_fabrication=false`,
> `manufacturing_release=false`, and `human_review_required=true` hold everywhere.

This document records the 7-site `settlement-contribution/2` emitter and the
multi-site robot fleet operations & fabrication-spares request ledger implemented in
`src/humanoid_robotics/settlement_multisite.py` for the `robotics-bay` zone
(`humanoid-robotics`, scenario `settlement-002`).

## Upstream credits and boundaries

- Multi-site scenario contract (`settlement-scenario/2`, `settlement-contribution/2`) and
  hub validator: `habitat-resource-sandbox` (vendored byte-exact as
  `examples/settlement-002/scenario.json`).
- BUNKER-01 robot interface register (`RI-015`/`RI-019`/`RI-020`), work breakdown
  (`BW-015`/`BW-019`/`BW-020`), `BG-001..015` human gates, BF-001 recurring
  operating-cycle ledger (`examples/operating-cycles-reviewed.json`), and target
  `fabrication-yard` workshop interface: `open-construction-equipment`.
- Pocket Pal CAD concept geometry, unmeasured hardware reference, and symbolic
  inert-transfer sweep report (`examples/inert-transfer-sweep-report.json`):
  `machine-cad-agent`.
- Dry-yard task schedule context: `rural-florida-agriculture`; shared-workspace teaching
  fixtures: `uniStemCourseSimulators` (link-only); inert lab-bench receipt schemas:
  `bioprinting-workbench`, `organoid-phenotyping`, `base-editing-evidence`, and
  `iris-color-without-contacts`.

All three existing interface manifests (`interfaces/portfolio-links.json`,
`interfaces/wave2-portfolio-links.json`, `interfaces/wave4-portfolio-links.json`; 55/55
pins) and all `examples/settlement-001/*` artifacts remain untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# Emit the deterministic 7-site settlement-contribution/2 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-002 \
  --out examples/settlement-002/contribution.json --force

# Emit the 7-site robot fleet operations and fabrication-spares request ledger
PYTHONPATH=src python3 -B -m humanoid_robotics fleet-spares-ledger \
  --out examples/settlement-002/spares-requests.json --force

# Validate read-only against the hub v2 contract validator
python3 -B ../habitat-resource-sandbox/settlement_multisite.py validate-contribution \
  examples/settlement-002/contribution.json
```

Both commands decode all JSON inputs strictly via `humanoid_robotics.strict_json`
(rejecting duplicate keys and non-finite constants), enforce simulation-only boundary
flags, emit canonical UTF-8 LF JSON (`indent=2`, `sort_keys=True`), and refuse
symlinked `--out` targets, symlinked parent directories, directories, and unforced
overwrites.

## 7-site applicability and resource matrix

Across all 7 sites, `water_l_per_day`, `floor_area_m2`, `drone_flight_minutes_per_day`,
`oxygen_kg_per_day`, `consumables_kg_per_day`, and `food_kcal_per_day` remain
`not_assessed` (`null`) and are never imputed. In particular, `consumables_kg_per_day`
stays `not_assessed` because `examples/pocket-pal-readiness-check.json` records
`hardware_reference` masses as unmeasured; recurring spares are quantified strictly in
workshop hours (`fabrication_bay_time` h/week) and part-category counts in
`examples/settlement-002/spares-requests.json`.

| Site (`site_id`) | Tier | Applicability | Status | `robot_hours_per_day` (supply) | `electricity_kwh_per_day` (demand) | `crew_hours_per_day` (local demand) | Platform envelope |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `earth-subsurface` | `priority_integrated` | `applicable` | `derived` | `7.671429` | `20.380952` | `7.671429` | Full Pocket Pal (12 ops = `6.0` h/d) + BF-001 (`1.671429` h/d) |
| `earth-underwater` | `comparative_exploration` | `limited_envelope` | `derived` | `6.0` | `12.0` | `6.0` | Indoor Pocket Pal (12 ops × `0.5` h); heavy outdoor BF-001 excluded |
| `mars-subsurface` | `priority_integrated` | `limited_envelope` | `declared_assumption` | `6.353572` | `16.485714` | `6.353572` | 0.38 g dust-seal & dust-storm derate (Pocket Pal `0.85x`, BF-001 `0.75x`) |
| `moon-subsurface` | `priority_integrated` | `limited_envelope` | `declared_assumption` | `5.886429` | `15.047619` | `5.886429` | 0.165 g abrasive regolith & lunar-night derate (Pocket Pal `0.80x`, BF-001 `0.65x`) |
| `orbital-station` | `comparative_exploration` | `limited_envelope` | `declared_assumption` | `3.0` | `6.0` | `3.0` | Anchored/tethered 0.0 g workstation subset (6 Pocket Pal ops); bipedal & BF-001 excluded |
| `satellite-platform` | `comparative_exploration` | `limited_envelope` | `declared_assumption` | `1.0` | `2.0` | `0.0` | Periodic tethered/teleop servicing (2 Pocket Pal ops); `1.0` h/d remote supervision (uncrewed) |
| `sky-island` | `comparative_exploration` | `limited_envelope` | `derived` | `6.0` | `12.0` | `6.0` | Indoor Pocket Pal (12 ops × `0.5` h); heavy outdoor BF-001 excluded |

### Multi-site per-zone baseline allocation (h/day)

Each site applies the same deterministic `allocate-robot-labor` policy
(`priority_then_zone_id`, zone-specialized `bf-001` before general-purpose `pocket-pal`,
strict registry domain eligibility):

| Site | `life-support` | `farm` | `fabrication-yard` | `bio-lab` | Total (h/day) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `earth-subsurface` | `1.5` | `2.171429` | `1.5` | `2.5` | `7.671429` |
| `earth-underwater` | `1.5` | `0.5` | `1.5` | `2.5` | `6.0` |
| `mars-subsurface` | `1.275` | `1.678572` | `1.275` | `2.125` | `6.353572` |
| `moon-subsurface` | `1.2` | `1.486429` | `1.2` | `2.0` | `5.886429` |
| `orbital-station` | `1.5` | `0.0` | `0.5` | `1.0` | `3.0` |
| `satellite-platform` | `0.5` | `0.0` | `0.5` | `0.0` | `1.0` |
| `sky-island` | `1.5` | `0.5` | `1.5` | `2.5` | `6.0` |

## Fabrication-spares request ledger (`examples/settlement-002/spares-requests.json`)

Schema: `humanoid-robotics/fabrication-spares-ledger/1`, directed to
`open-construction-equipment` (`target_zone: "fabrication-yard"`,
`service_id: "fabrication_bay_time"`, `fabrication_release=false`,
`eligible_for_fabrication=false`, `simulation_only=true`).

Four synthetic declared-assumption wear-part categories are modeled from each site's
active weekly robot hours (`mass_kg: null`, `mass_status: "not_assessed"`):

- `actuator_brackets` (`pocket-pal`, `bf-001`): `0.5` parts / 100 robot-h, `2.5` fab-bay h/part
- `cable_guides` (`pocket-pal`, `bf-001`): `1.2` parts / 100 robot-h, `0.5` fab-bay h/part
- `dust_seals` (`pocket-pal`, `bf-001`): `1.5` parts / 100 robot-h, `1.0` fab-bay h/part
- `gripper_pads` (`pocket-pal` only): `2.0` parts / 100 robot-h, `0.75` fab-bay h/part

| Site | `actuator_brackets` (h/wk) | `cable_guides` (h/wk) | `dust_seals` (h/wk) | `gripper_pads` (h/wk) | Total `fabrication_bay_time` (h/wk) | 30-day horizon (h) | Dominant wear driver |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `earth-subsurface` | `0.67125` | `0.3222` | `0.8055` | `0.63` | `2.42895` | `10.409786` | `dust_seals` |
| `earth-underwater` | `0.525` | `0.2772` | `0.756` | `0.693` | `2.2512` | `9.648` | `dust_seals` |
| `mars-subsurface` | `0.555938` | `0.293535` | `1.33425` | `0.615825` | `2.799548` | `11.998062` | `dust_seals` |
| `moon-subsurface` | `0.515063` | `0.296676` | `1.545188` | `0.63` | `2.986927` | `12.801116` | `dust_seals` |
| `orbital-station` | `0.196875` | `0.1449` | `0.1575` | `0.315` | `0.814275` | `3.48975` | `gripper_pads` |
| `satellite-platform` | `0.065625` | `0.0525` | `0.0525` | `0.105` | `0.275625` | `1.18125` | `gripper_pads` |
| `sky-island` | `0.525` | `0.2646` | `0.693` | `0.63` | `2.1126` | `9.054` | `dust_seals` |

Sites are comparative alternatives and are not summed as simultaneous deployments.
Notably, `moon-subsurface` generates the peak workshop demand (`2.986927` h/week) despite
fewer daily operating hours than `earth-subsurface`, because abrasive lunar regolith
drives `dust_seals` to `1.545188` h/week (>51% of total lunar bay demand). On filtered
microgravity sites (`orbital-station` and `satellite-platform`), `gripper_pads` replaces
`dust_seals` as the dominant workshop category.

## Declared services

- **`provides` `robot_labor`** (`counterpart_zone: null`, `status: "derived"`): supervised
  simulation-only multi-site robot labor capacity across all 7 sites.
- **`needs` `power_and_water_utilities`** (`counterpart_zone: "life-support"`,
  `status: "derived"`): shared electrical bus charging demand across all 7 sites; bay
  water remains `not_assessed`.
- **`needs` `fabrication_bay_time`** (`counterpart_zone: "fabrication-yard"`,
  `status: "derived"`): recurring wear-part fabrication bay demand (`0.275625` to
  `2.986927` h/week) citing `examples/settlement-002/spares-requests.json`
  (`fabrication_release=false`, `eligible_for_fabrication=false`).
- **`needs` `equipment_maintenance`** (`counterpart_zone: "fabrication-yard"`,
  `status: "planned"`): future mechanical, actuator, dust-seal, and powertrain repair
  support once subsystem qualification exists.
- **`needs` `crew_training`** (`counterpart_zone: "training-center"`,
  `status: "derived"`): operator supervision, dust-seal inspection, and microgravity
  teleoperation scheduling exercises grounded in `examples/course-scheduling-fixture.json`.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-002/scenario.json` | `9129` | `6ea84242c01b3dfdb44ce62723e6de99651c0ccab531f7f120cfd0ea1b35e9ea` |
| `examples/settlement-002/contribution.json` | `42422` | `692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45` |
| `examples/settlement-002/spares-requests.json` | `91216` | `3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29` |
| `examples/robot-operations-registry.json` (input) | — | `a0242763336b4ecf014d65bda07b6cbd901e0ab6a0d1a80a3f180fbb7e0b6db3` |
| `examples/operating-cycles-reviewed.json` (input) | — | `4925d70bdecb347d9079e073f4c6536a42a0629292e3c41821fb5fb01f0cc8cf` |
| `examples/inert-transfer-sweep-report.json` (input) | — | `ba6859acc868c61736cf9c160bbda17f5a3864eb9c854ff6f24143d938cb92b4` |
