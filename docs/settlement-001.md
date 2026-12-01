# Settlement-001 contribution and `robot_labor` allocation view

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, zones, service links, and allocation
> outputs are synthetic and illustrative. `BG-001..015` remain `UNRESOLVED`,
> `sustainability` remains `not_assessed`, and no physical robot readiness, hardware
> validation, manufacturing release, or autonomous operation is claimed or authorized.

This document records the `settlement-contribution/1` contract emitter and the
deterministic per-zone `robot_labor` allocation view implemented in
`src/humanoid_robotics/settlement.py` for the `robotics-bay` zone (`humanoid-robotics`,
default site `earth-subsurface`).

## Upstream credits and boundaries

- Scenario contract (`settlement-scenario/1`, `settlement-contribution/1`) and balance
  validator: `habitat-resource-sandbox` (vendored byte-exact as
  `examples/settlement-001/scenario.json`).
- BUNKER-01 robot interface register (`RI-015`/`RI-019`/`RI-020`), work breakdown
  (`BW-015`/`BW-019`/`BW-020`), `BG-001..015` human gates, and BF-001 recurring
  operating-cycle ledger (`examples/operating-cycles-reviewed.json`):
  `open-construction-equipment`.
- Pocket Pal CAD concept geometry, unmeasured hardware reference, and symbolic
  inert-transfer sweep report (`examples/inert-transfer-sweep-report.json`):
  `machine-cad-agent`.
- Dry-yard task schedule context: `rural-florida-agriculture`; shared-workspace teaching
  fixtures: `uniStemCourseSimulators` (link-only); inert lab-bench receipt schemas:
  `bioprinting-workbench`, `organoid-phenotyping`, `base-editing-evidence`, and
  `iris-color-without-contacts`.

All three existing interface manifests (`interfaces/portfolio-links.json`,
`interfaces/wave2-portfolio-links.json`, `interfaces/wave4-portfolio-links.json`; 55/55
pins) and existing checked-in fixtures remain untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# Emit the deterministic settlement-contribution/1 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement \
  --out examples/settlement-001/contribution.json --force

# Validate read-only against the hub contract validator
python3 -B ../habitat-resource-sandbox/settlement.py validate-contribution \
  examples/settlement-001/contribution.json

# Run the registry-baseline per-zone robot_labor allocation view (stdout)
PYTHONPATH=src python3 -B -m humanoid_robotics allocate-robot-labor

# Run the multi-zone contention fixture and export the allocation view
PYTHONPATH=src python3 -B -m humanoid_robotics allocate-robot-labor \
  --requests examples/settlement-001/robot-labor-requests.json \
  --out examples/settlement-001/robot-labor-allocation.json --force
```

Both commands decode all JSON inputs strictly via `humanoid_robotics.strict_json`
(rejecting duplicate keys and non-finite constants), enforce simulation-only boundary
flags, serialize canonical UTF-8 LF JSON (`indent=2`, `sort_keys=True`), and refuse
symlinked `--out` targets, symlinked parent directories, directories, and unforced
overwrites.

## Derived resources vs `not_assessed` entries

| Resource | Direction | Value | Status | Source fixtures |
| --- | --- | ---: | --- | --- |
| `electricity_kwh_per_day` | `demand` | `20.380952` | `derived` | `examples/robot-operations-registry.json`, `examples/operating-cycles-reviewed.json`, `examples/inert-transfer-sweep-report.json` |
| `water_l_per_day` | `demand` | `null` | `not_assessed` | `docs/architecture.md` |
| `floor_area_m2` | `demand` | `null` | `not_assessed` | `robots/pocket-pal/profile.json` |
| `crew_hours_per_day` | `demand` | `7.671429` | `derived` | `examples/robot-operations-registry.json`, `examples/operating-cycles-reviewed.json`, `examples/inert-transfer-sweep-report.json` |
| `robot_hours_per_day` | `supply` | `7.671429` | `derived` | `examples/robot-operations-registry.json`, `examples/operating-cycles-reviewed.json`, `examples/inert-transfer-sweep-report.json` |
| `drone_flight_minutes_per_day` | `demand` | `null` | `not_assessed` | `examples/fleet-coverage-check.json` |
| `oxygen_kg_per_day` | `demand` | `null` | `not_assessed` | `docs/architecture.md` |
| `consumables_kg_per_day` | `demand` | `null` | `not_assessed` | `examples/pocket-pal-readiness-check.json` |
| `food_kcal_per_day` | `demand` | `null` | `not_assessed` | `docs/architecture.md` |

Derivation summary (all arithmetic in exact `Decimal`, rounded to 6 decimal places):

- **`robot_hours_per_day` (`supply`: `7.671429`):**
  - `pocket-pal`: 12 registered operations in `examples/robot-operations-registry.json`
    (`construction`: 3, `farm`: 1, `habitat_maintenance`: 3, `lab_bench_receipt`: 5) ×
    `30.0 min / 60 = 0.5 h/cycle` (`baseline_duration_minutes` in
    `examples/inert-transfer-sweep-report.json`) = `6.0` h/day.
  - `bf-001`: recurring daily average across the 7-day `daily_operating_ledger` in
    `examples/operating-cycles-reviewed.json` = `1.671429` h/day (`1.0` dry yard + `0.5`
    agriculture support + `0.171429` utility corridor).
- **`electricity_kwh_per_day` (`demand`: `20.380952`):**
  - `pocket-pal`: 12 registered operations × `1.0 kWh/cycle` (`baseline_energy_kwh` in
    `examples/inert-transfer-sweep-report.json`; no unmodeled charger loss imputed) =
    `12.0` kWh/day.
  - `bf-001`: daily `modeled_charger_input_kwh` from `examples/operating-cycles-reviewed.json`
    = `8.380952` kWh/day (`7.542857` kWh/day delivered at `0.9` charging efficiency;
    one-time construction energy excluded).
- **`crew_hours_per_day` (`demand`: `7.671429`):**
  - Every operation in `examples/robot-operations-registry.json` (14/14) requires
    `human_review_required: true` with `physical_operation_authorized: false`, and
    `examples/operating-cycles-reviewed.json` keeps all 15 `BG-001..015` gates
    `UNRESOLVED`. Under the mandatory 1:1 human-supervision boundary (zero unsupervised
    autonomy), daily supervision demand equals `7.671429` h/day (`6.0` + `1.671429`);
    unmodeled hardware repair hours are not imputed.
- Unmodeled resources (`water_l_per_day`, `floor_area_m2`, `drone_flight_minutes_per_day`,
  `oxygen_kg_per_day`, `consumables_kg_per_day`, `food_kcal_per_day`) remain
  `not_assessed` (`null`) and are never imputed.

## Declared services

- **`provides` `robot_labor`** (`counterpart_zone: null`, `status: "derived"`): supervised
  simulation-only robot labor capacity (`7.671429` h/day) across requesting zones.
- **`needs` `power_and_water_utilities`** (`counterpart_zone: "life-support"`,
  `status: "derived"`): shared electrical bus charging (`20.380952` kWh/day; bay water
  remains `not_assessed`).
- **`needs` `fabrication_bay_time`** (`counterpart_zone: "fabrication-yard"`,
  `status: "planned"`): future humanoid structural spares and fixture machining (Stage 3
  fabrication remains blocked).
- **`needs` `equipment_maintenance`** (`counterpart_zone: "fabrication-yard"`,
  `status: "planned"`): future mechanical, actuator, and powertrain maintenance support.
- **`needs` `crew_training`** (`counterpart_zone: "training-center"`,
  `status: "derived"`): operator supervision training and shared-workspace scheduling
  grounded in `examples/course-scheduling-fixture.json`.

## Per-zone `robot_labor` allocation view

`allocate_robot_labor()` (`allocate-robot-labor` CLI) maps the verified daily platform
pools (`pocket-pal`: `6.0` h/day across `{bio-lab, fabrication-yard, farm, life-support}`;
`bf-001`: `1.671429` h/day restricted to `{farm}`) strictly by registry domain
eligibility, ordering requests by `(priority, zone_id)` and consuming zone-specialized
platforms (`bf-001`) before general-purpose platforms (`pocket-pal`).

### Checked-in contention fixture summary (`examples/settlement-001/robot-labor-allocation.json`)

| Priority | Requesting zone | Registry domain | Eligible platforms | Requested (h/day) | Allocated (h/day) | Platform split | Deficit (h/day) | Status |
| ---: | --- | --- | --- | ---: | ---: | --- | ---: | --- |
| 1 | `life-support` | `habitat_maintenance` | `pocket-pal` | `2.0` | `2.0` | `pocket-pal: 2.0` | `0.0` | `fulfilled` |
| 2 | `farm` | `farm` | `bf-001`, `pocket-pal` | `2.171429` | `2.171429` | `bf-001: 1.671429`, `pocket-pal: 0.5` | `0.0` | `fulfilled` |
| 3 | `fabrication-yard` | `construction` | `pocket-pal` | `2.0` | `2.0` | `pocket-pal: 2.0` | `0.0` | `fulfilled` |
| 4 | `bio-lab` | `lab_bench_receipt` | `pocket-pal` | `2.5` | `1.5` | `pocket-pal: 1.5` | `1.0` | `partial_deficit` |
| **Total** | **4 zones** | — | — | **`8.671429`** | **`7.671429`** | **unallocated: `0.0`** | **`1.0`** | **`deficit`** |

When `--requests` is omitted, the registry-baseline view requests each zone's nominal
registered hours (`life-support: 1.5`, `farm: 2.171429`, `fabrication-yard: 1.5`,
`bio-lab: 2.5`; total `7.671429` h/day), producing `overall_status: "balanced"` with
`0.0` unallocated and `0.0` deficit.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-001/scenario.json` | `6432` | `7f0afd3e4553a3ba2560fba8256aba6ba68c4c8fb0c75b495e51cb2317f73e00` |
| `examples/settlement-001/contribution.json` | `9305` | `1cc00f5c613f776061736ba26a16925565142b673b617b6878c73fb8436d3e61` |
| `examples/settlement-001/robot-labor-requests.json` | `1501` | `c7d7bea1d9a62c002bed7f52b319af477932fe07274bb92bfbe2ede2db9835d6` |
| `examples/settlement-001/robot-labor-allocation.json` | `6440` | `fc81dd06e2704d5d4599faa3a7f3128bd2625b52933544f56dc1ae8f944dc23f` |
| `examples/robot-operations-registry.json` (input) | — | `a0242763336b4ecf014d65bda07b6cbd901e0ab6a0d1a80a3f180fbb7e0b6db3` |
| `examples/operating-cycles-reviewed.json` (input) | — | `4925d70bdecb347d9079e073f4c6536a42a0629292e3c41821fb5fb01f0cc8cf` |
| `examples/inert-transfer-sweep-report.json` (input) | — | `ba6859acc868c61736cf9c160bbda17f5a3864eb9c854ff6f24143d938cb92b4` |
