# Settlement-003 operations contribution and 14-operation skill mapping

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, weekly task hours, humanoid
> capabilities, skill mappings, and wear-part fabrication requests are synthetic and
> illustrative. Pocket Pal remains at `digital_concept` / `R0` with
> `checked_poses == 0`, `simulation_only=true`, `physical_operation_authorized=false`,
> `human_review_required=true`, `manufacturing_release=false`,
> `fabrication_release=false`, and `eligible_for_fabrication=false`. `BG-001..015`
> remain `UNRESOLVED`, `sustainability` remains `not_assessed`, and integrated
> `deep-space-ship` remains `exploratory_deferred` (`0` h/wk). No physical robot,
> fabrication, clinical, wet-lab, habitation, life-support, agronomic, or construction
> readiness is claimed.

This document records the 9-site `operations-contribution/1` emitter implemented in
`src/humanoid_robotics/settlement_003.py` for the `robotics-bay` zone
(`humanoid-robotics`, scenario `settlement-003`), backed by the vendored hub validator
`src/humanoid_robotics/settlement_operations.py` and canonical scenario
`examples/settlement-003/scenario.json`.

## Upstream credits and boundaries

- `settlement-003` operations & longevity contract (`settlement-operations-scenario/1`,
  `operations-contribution/1`) and validator (`settlement_operations.py`):
  `habitat-resource-sandbox` (vendored byte-exact as
  `examples/settlement-003/scenario.json` and
  `src/humanoid_robotics/settlement_operations.py`).
- BUNKER-01 robot interface register (`RI-015`/`RI-019`/`RI-020`), work breakdown
  (`BW-015`/`BW-019`/`BW-020`), `BG-001..015` human gates, BF-001 recurring
  operating cycles (`examples/operating-cycles-reviewed.json`), and `fabrication-yard`
  additive fabrication capacity: `open-construction-equipment`.
- Pocket Pal CAD concept geometry, unmeasured hardware reference, and symbolic
  inert-transfer sweep report: `machine-cad-agent`.
- Terrestrial field-site dry-yard context: `rural-florida-agriculture`; shared-workspace
  supervision lab: `uniStemCourseSimulators` (link-only); inert lab-bench receipt
  schemas: `bioprinting-workbench`, `organoid-phenotyping`, `base-editing-evidence`,
  and `iris-color-without-contacts`.

All three existing interface manifests (`interfaces/portfolio-links.json`,
`interfaces/wave2-portfolio-links.json`, `interfaces/wave4-portfolio-links.json`; 55/55
pins), all `examples/settlement-001/*` files, and all `examples/settlement-002/*` files
remain untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# Emit the deterministic 9-site operations-contribution/1 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-003 \
  --out examples/settlement-003/operations-contribution.json --force

# Validate against the hub settlement-003 validator (with on-disk source_ref checks)
python3 -B ../habitat-resource-sandbox/settlement_operations.py validate-contribution \
  examples/settlement-003/operations-contribution.json \
  --scenario examples/settlement-003/scenario.json \
  --repo-root .
```

`emit-settlement-003` decodes all JSON inputs strictly via `humanoid_robotics.strict_json`
and `settlement_operations.load_scenario` (rejecting duplicate keys and non-finite
constants), enforces simulation-only and `digital_concept` boundary flags, emits canonical
UTF-8 LF JSON (`indent=2`, `sort_keys=True`), and refuses symlinked `--out` targets,
symlinked parent directories, directories, and unforced overwrites.

## Honest 14-operation → skill mapping (`examples/robot-operations-registry.json`)

Every one of the 14 registered operations in `examples/robot-operations-registry.json`
is mapped explicitly in `OPERATION_SKILL_MAPPING` (`src/humanoid_robotics/settlement_003.py`)
onto the 22-skill `settlement-003` vocabulary. All 14 rows retain `simulation_only=true`,
`physical_operation_authorized=false`, `manufacturing_release=false`,
`human_review_required=true`, and `gates_unresolved=true`.

| # | `operation_id` | Domain | Platform | Base mapped skills | Microgravity addition (`0.0 g` sites) | Explicitly not claimed |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `oce-ri015-confined-space-valve-and-tool-handoff` | `construction` | `pocket-pal` | `machine_maintenance`, `manipulation_general`, `material_transport` | `eva_microgravity_servicing` | `earthmoving_bulk`, `lifting_heavy`, `machining_welding` |
| 2 | `oce-ri019-inspection-carry-and-tool-handoff` | `construction` | `pocket-pal` | `manipulation_general`, `material_transport` | — | `instrument_operation` (specialists run diagnostics) |
| 3 | `oce-ri020-inspection-carry-and-sensor-placement` | `construction` | `pocket-pal` | `manipulation_general`, `material_transport` | `eva_microgravity_servicing` | `instrument_operation` (commissioning authorities operate instruments) |
| 4 | `farm-pocket-pal-inert-tote-handoff` | `farm` | `pocket-pal` | `manipulation_general`, `material_transport` | — | `planting_harvesting`, `crop_scouting`, `irrigation_maintenance` (inert dry-yard tote only) |
| 5 | `farm-bf001-dry-yard-loader-staging` | `farm` | `bf-001` | `material_transport` | — | `earthmoving_bulk`, `grading`, `trenching`, `lifting_heavy` (owned by OCE) |
| 6 | `farm-bf001-storm-standby-contrast` | `farm` | `bf-001` | `material_transport` | — | `scheduling_planning` (standby contrast record only; zero active work in storm window) |
| 7 | `habitat-scrubber-spares-restock` | `habitat_maintenance` | `pocket-pal` | `machine_maintenance`, `manipulation_general`, `material_transport` | `eva_microgravity_servicing` | `instrument_operation` (canister/filter swap only) |
| 8 | `habitat-treatment-spares-restock` | `habitat_maintenance` | `pocket-pal` | `machine_maintenance`, `manipulation_general`, `material_transport` | `eva_microgravity_servicing` | `liquid_handling`, `irrigation_maintenance` (mechanical spares restock only) |
| 9 | `habitat-rejection-spares-restock` | `habitat_maintenance` | `pocket-pal` | `machine_maintenance`, `manipulation_general`, `material_transport` | `eva_microgravity_servicing` | `instrument_operation` (thermal-loop spares swap only) |
| 10 | `lab-bioprinting-inert-custody-receipt` | `lab_bench_receipt` | `pocket-pal` | `fine_manipulation_bench`, `material_transport` | — | `liquid_handling`, `sterile_technique`, `instrument_operation`, `additive_fabrication` |
| 11 | `lab-artificial-womb-facilities-custody-chain` | `lab_bench_receipt` | `pocket-pal` | `fine_manipulation_bench`, `material_transport` | — | `liquid_handling`, `sterile_technique`, `instrument_operation` |
| 12 | `lab-organoid-size-interval-handoff` | `lab_bench_receipt` | `pocket-pal` | `fine_manipulation_bench`, `material_transport` | — | `liquid_handling`, `sterile_technique`, `instrument_operation` |
| 13 | `lab-baseevidence-desk-receipt` | `lab_bench_receipt` | `pocket-pal` | `fine_manipulation_bench`, `material_transport` | — | `data_review_evidence` (inert desk handoff only; humans curate evidence) |
| 14 | `lab-iris-desk-receipt` | `lab_bench_receipt` | `pocket-pal` | `fine_manipulation_bench`, `material_transport` | — | `data_review_evidence`, `instrument_operation` (inert barcode handoff only) |

### Union of mapped skills (5 of 22) vs. explicit R0 skill gaps (17 of 22)

- **Mapped R0 humanoid skills (5):** `eva_microgravity_servicing` (microgravity sites
  only), `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`,
  `material_transport`.
- **Deliberately unmapped bio-lab and diagnostics gaps (3):** `liquid_handling`,
  `sterile_technique`, `instrument_operation` — the 5 lab operations in the registry are
  strictly inert custody/barcode receipts and RI-020 only places sensors without
  operating analyzers or microscopes.
- **Deliberately unmapped live-crop agricultural gaps (3):** `planting_harvesting`,
  `irrigation_maintenance`, `crop_scouting` — the farm registry operations rehearse inert
  dry-yard tote handoff and loader staging, not live crop tending or drip-emitter flushing.
- **Other domain-owned / non-humanoid skills (11):** `earthmoving_bulk`, `grading`,
  `trenching`, `lifting_heavy`, `additive_fabrication`, `machining_welding`
  (`open-construction-equipment`), `aerial_survey`, `aerial_spot_inspection` (`drone-ops`),
  and `data_review_evidence`, `scheduling_planning`, `teaching_training` (crew /
  software-agent / `uniStemCourseSimulators`).

Keeping these gaps explicit ensures Phase 3 (`humanoid_skill_gaps`) and Phase 4
(`capability-roadmap`) reflect genuine capability boundaries rather than overclaimed
automation.

## 9-site humanoid capabilities (one capability per site; no double-counting)

Every capability uses `performer_class: "humanoid"`, `readiness: "R0"`, and
`max_safety_class: "S2_human_in_loop"`. For the 7 `settlement-002` sites,
`hours_per_week` is derived directly as `Decimal(str(robot_hours_per_day)) * 7` from
`examples/settlement-002/contribution.json`.

| Site (`site_id`) | Capability ID | `settlement-002` `robot_hours_per_day` | `hours_per_week` | Status | `source_ref` | Mapped skills |
| --- | --- | ---: | ---: | --- | --- | --- |
| `earth-subsurface` | `humanoid-robotics:humanoid-earth-subsurface` | `7.671429` | `53.700003` | `derived` | `examples/settlement-002/contribution.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `earth-underwater` | `humanoid-robotics:humanoid-earth-underwater` | `6.0` | `42` | `derived` | `examples/settlement-002/contribution.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `mars-subsurface` | `humanoid-robotics:humanoid-mars-subsurface` | `6.353572` | `44.475004` | `derived` | `examples/settlement-002/contribution.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `moon-subsurface` | `humanoid-robotics:humanoid-moon-subsurface` | `5.886429` | `41.205003` | `derived` | `examples/settlement-002/contribution.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `orbital-station` | `humanoid-robotics:humanoid-orbital-station` | `3.0` | `21` | `derived` | `examples/settlement-002/contribution.json` | `eva_microgravity_servicing`, `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `satellite-platform` | `humanoid-robotics:humanoid-satellite-platform` | `1.0` | `7` | `derived` | `examples/settlement-002/contribution.json` | `eva_microgravity_servicing`, `machine_maintenance`, `manipulation_general`, `material_transport` (no bio-lab ops) |
| `sky-island` | `humanoid-robotics:humanoid-sky-island` | `6.0` | `42` | `derived` | `examples/settlement-002/contribution.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `earth-surface-rural-florida` | `humanoid-robotics:humanoid-earth-surface-rural-florida` | — | `28` | `declared_assumption` | `examples/robot-operations-registry.json` | `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` |
| `deep-space-ship` | `humanoid-robotics:humanoid-deep-space-ship` | — | `0` | `declared_assumption` | `examples/multisite-rehearsal-matrix.json` | `eva_microgravity_servicing`, `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`, `material_transport` (deferred) |

## Robotics-bay tasks (8 tasks; `longevity_hallmarks: []`)

All tasks belong to `zone_id: "robotics-bay"` with `longevity_hallmarks: []`:

| Task ID | Sites | Required skills | Safety class | `hours_per_week` | Status | `source_ref` |
| --- | --- | --- | --- | ---: | --- | --- |
| `humanoid-robotics:actuator-seal-maintenance` | 7 crewed active sites (`earth-subsurface`, `earth-surface-rural-florida`, `earth-underwater`, `mars-subsurface`, `moon-subsurface`, `orbital-station`, `sky-island`) | `machine_maintenance` | `S2_human_in_loop` | `3` | `declared_assumption` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:satellite-actuator-seal-inspection` | `satellite-platform` | `machine_maintenance` | `S2_human_in_loop` | `1` | `declared_assumption` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-earth-subsurface` | `earth-subsurface` | `additive_fabrication` | `S1_supervised_low_risk` | `2.42895` | `derived` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-earth-underwater` | `earth-underwater` | `additive_fabrication` | `S1_supervised_low_risk` | `2.2512` | `derived` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-mars-subsurface` | `mars-subsurface` | `additive_fabrication` | `S1_supervised_low_risk` | `2.799548` | `derived` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-moon-subsurface` | `moon-subsurface` | `additive_fabrication` | `S1_supervised_low_risk` | `2.986927` | `derived` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-orbital-station` | `orbital-station` | `additive_fabrication` | `S1_supervised_low_risk` | `0.814275` | `derived` | `examples/settlement-002/spares-requests.json` |
| `humanoid-robotics:wear-part-spares-fabrication-sky-island` | `sky-island` | `additive_fabrication` | `S1_supervised_low_risk` | `2.1126` | `derived` | `examples/settlement-002/spares-requests.json` |

Notes on site exclusions for local spares fabrication tasks:
- `satellite-platform` (`0.275625` h/wk in `examples/settlement-002/spares-requests.json`)
  hosts no local fabrication bay (`not_applicable` in `open-construction-equipment`), so
  spares are cargo-resupplied rather than locally fabricated.
- `earth-surface-rural-florida` uses `local_road_and_regional_supply` and was not part of
  the 7-site `settlement-002` spares ledger.
- `deep-space-ship` remains `exploratory_deferred` with zero tasks and zero capability hours.

## Longevity boundary and simulation-only gates

- `longevity_links` is explicitly empty (`[]`), accompanied by a non-empty `longevity_note`
  explaining that `humanoid-robotics` models supervised inert manipulation, spares
  restock, and custody-handoff support rather than biological aging hallmarks directly.
- All 6 gates preserve `BG-001..015` UNRESOLVED, `sustainability=not_assessed`, Pocket Pal
  at `digital_concept` / `R0` (`checked_poses == 0`, `simulation_only=true`,
  `physical_operation_authorized=false`, `human_review_required=true`,
  `manufacturing_release=false`, `fabrication_release=false`,
  `eligible_for_fabrication=false`), explicit R0 skill gaps, `deep-space-ship` deferral,
  and pending owner review.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-003/scenario.json` (vendored hub scenario) | `11221` | `c5ec0463af9f6ed752ff8cb39713ca837bd8c80b98f7d0114fa46f3c4c8219c6` |
| `src/humanoid_robotics/settlement_operations.py` (vendored hub validator) | `43666` | `fb45a5010c0db2917913efa9fc7dfab8d63b81b9a0612ff7718751b9122ec402` |
| `examples/settlement-003/operations-contribution.json` | `14485` | `6fa4d5221a02deea49f2bac3296798a40f910b4d008e919510c3b81d57607be3` |
| `examples/robot-operations-registry.json` (input) | `10620` | `a0242763336b4ecf014d65bda07b6cbd901e0ab6a0d1a80a3f180fbb7e0b6db3` |
| `examples/settlement-002/contribution.json` (input) | `42422` | `692db7ffabc3f8b3ebd01fa485d72b997a527f3aabf3c48f103105d66e888d45` |
| `examples/settlement-002/spares-requests.json` (input) | `91216` | `3ad39720c0bb1ca0698c0b534fb013a7a119c02260619343d765fcd631e23a29` |

## Phase 4 follow-on: Humanoid Capability Gap Roadmap

Phase 4 (`emit-capability-roadmap`, `src/humanoid_robotics/capability_roadmap.py`) consumes
the frozen Phase 3 allocation exports vendored from `habitat-resource-sandbox` (commit
`00508c63`) into `examples/settlement-003/allocation/` (`humanoid-gaps.csv` and
`site-summary.csv`) and turns all 6 ranked skill gaps into ordered R0 proposed capability
increments (`CAP-INC-01`..`CAP-INC-06`, `examples/settlement-003/capability-roadmap.json`)
coupled to `open-construction-equipment`'s weekly `fabrication_bay` schedule and
`spares-requests.json` without modifying `scenario.json` or `operations-contribution.json`.
See [settlement-003 capability roadmap](settlement-003-capability-roadmap.md).
