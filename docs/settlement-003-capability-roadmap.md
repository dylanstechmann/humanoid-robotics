# Settlement-003 Humanoid Capability Gap Roadmap (`CAP-INC-01`..`CAP-INC-06`)

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All proposed capability increments, fabricated part
> lists, workshop hour estimates, and multi-site schedules are synthetic and illustrative.
> Every increment stays strictly at `readiness: "R0"` (Pocket Pal `digital_concept`,
> `checked_poses == 0`), `simulation_only: true`, `physical_operation_authorized: false`,
> `human_review_required: true`, `manufacturing_release: false`,
> `fabrication_release: false`, `eligible_for_fabrication: false`, and
> `sterile_fluid_path: false`. `BG-001..015` remain `UNRESOLVED`, `sustainability`
> remains `not_assessed`, part and consumable masses remain `null` (`not_assessed`), and
> integrated `deep-space-ship` remains `exploratory_deferred`. No physical robot,
> fabrication, clinical, wet-lab, sterile, agronomic, habitation, life-support, or
> construction readiness is claimed.

This document records the Phase 4 capability-gap roadmap emitted by
`src/humanoid_robotics/capability_roadmap.py` (`emit-capability-roadmap`, schema
`humanoid-capability-roadmap/1`) as `examples/settlement-003/capability-roadmap.json`.

## Upstream inputs and credits

- **Phase 3 portfolio allocation (`habitat-resource-sandbox`, commit `00508c63`):**
  vendored byte-exact into `examples/settlement-003/allocation/`:
  - `examples/settlement-003/allocation/humanoid-gaps.csv` (`2770` B, SHA-256 `da9fdaae...`)
  - `examples/settlement-003/allocation/site-summary.csv` (`1371` B, SHA-256 `5d850644...`)
- **Phase 2 frozen contribution and contract (`humanoid-robotics`):**
  `examples/settlement-003/scenario.json`,
  `examples/settlement-003/operations-contribution.json`,
  `examples/settlement-002/spares-requests.json`, and `robots/pocket-pal/profile.json`
  (all untouched).
- **Fabrication-bay schedule reference (`open-construction-equipment`, read-only):**
  weekly `fabrication_bay` capacity envelopes (`35` h/wk Earth terrestrial, `42` h/wk Moon
  subsurface, `40.25` h/wk Mars subsurface, `29.75` h/wk compact indoor; `BAY-FAB-01`
  `17.5` h/wk; `WO-ROB-001` `5.25` h/wk) and workshop slot categories aligned with
  `examples/settlement-002/fab-schedule.json` and
  `examples/settlement-003/operations-contribution.json` without editing OCE.

## CLI command

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
PYTHONPATH=src python3 -B -m humanoid_robotics emit-capability-roadmap \
  --out examples/settlement-003/capability-roadmap.json --force
```

`emit-capability-roadmap` strictly validates `scenario.json`, `profile.json`,
`operations-contribution.json`, `spares-requests.json`, `humanoid-gaps.csv`, and
`site-summary.csv`, verifies all arithmetic conservation and R0 governance invariants via
`validate_capability_roadmap`, writes canonical UTF-8 LF JSON via `Decimal` /
`fmt_decimal` / `canonical_json`, and enforces symlink and overwrite guards on `--out`.

## Six ordered R0 capability increments (`CAP-INC-01`..`CAP-INC-06`)

All 6 ranked gaps from `examples/settlement-003/allocation/humanoid-gaps.csv` map 1-to-1
in exact rank order onto proposed R0 increments:

| Rank | Increment | Target skill | Proposed concept | CSV crew h/wk (non-disjoint) | Standalone h/wk | Cumulative unique h/wk | Sites | Tasks (Longevity) | One-time fab h/site | Total fab h across sites |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `CAP-INC-01` | `instrument_operation` | Optical, microscope, & sensor alignment/calibration probe end-effector | `152.1875` | `128.1875` | `128.1875` | 7 | 8 (5) | `14` | `98` |
| 2 | `CAP-INC-02` | `liquid_handling` | Closed inert-pipette dosing manifold & peristaltic coupler end-effector | `81` | `36` | `188.1875` | 6 | 3 (2) | `14` | `84` |
| 3 | `CAP-INC-03` | `planting_harvesting` | Compliant soft-grip crop harvesting & CEA tray-tending end-effector | `58` | `58` | `246.1875` | 7 | 4 (0) | `10` | `70` |
| 4 | `CAP-INC-04` | `data_review_evidence` | S2-to-S0 software-assisted mask-QC telemetry pre-screening boundary | `35` | `35` | `281.1875` | 6 | 2 (2) | `0` | `0` |
| 5 | `CAP-INC-05` | `irrigation_maintenance` | Quick-disconnect emitter, valve, & irrigation-tubing servicing tool head | `28` | `28` | `309.1875` | 7 | 4 (0) | `7` | `49` |
| 6 | `CAP-INC-06` | `sterile_technique` | Positive-pressure sterile-glovebox docking cuff & sealed-sleeve interface | `21` | `0` | `330.1875` | 6 | 1 (1) | `12` | `72` |
| **Total** | **6 increments** | **6 skills** | **All strictly R0 / `simulation_only: true`** | **`375.1875`** *(non-disjoint)* | — | **`330.1875`** *(ceiling)* | **7 active** | — | **`57`** enclosed / **`31`** FL | **`373`** |

### Key boundary distinctions

- **`CAP-INC-04` (`data_review_evidence`) is a software/governance boundary (`0` fab-bay hours):**
  Both `organoid-phenotyping:mask-qc-provenance-audit-*` tasks (`35` h/wk) are QC and
  SHA-256 provenance reviews, not mechanical manipulation. Modeling `0` workshop hours
  (`process: "software_only"`, `oce_fab_schedule_slot_category: "none_software_boundary"`)
  honestly reflects that reducing crew load requires an approved `S2_human_in_loop` →
  `S0_software_only` triage split while preserving mandatory human evidence sign-off.
- **`CAP-INC-06` (`sterile_technique`) carries the highest bio-containment barrier:**
  Its docking cuff and sealed-sleeve concept stays strictly at `sterile_fluid_path: false`
  (as does `CAP-INC-02`) pending independent sterilization validation, particulate-shedding
  qualification, leak-integrity testing, and biosafety authority sign-off.

## Multi-skill overlap & `330.1875` h/wk ceiling

The 6 rows in `humanoid-gaps.csv` sum naively to **`375.1875` h/wk**, which **must not** be
treated as disjoint freed hours. Two multi-skill bio-lab tasks appear under two missing
prerequisite skills each (`45` h/wk total overlap):

1. `organoid-oxygen-lab:perfusion-oxygen-boundary-setup` (`24` h/wk = `4` h/wk × 6 enclosed
   sites): requires **both** `CAP-INC-01` (`instrument_operation`) and `CAP-INC-02`
   (`liquid_handling`). Delivering `CAP-INC-01` alone unlocks `128.1875` h/wk; adding
   `CAP-INC-02` then unlocks both `water-loop-maintenance` (`36` h/wk) and this `24` h/wk
   task (`+60` h/wk net, reaching `188.1875` h/wk).
2. `organoid-phenotyping:culture-media-exchange` (`21` h/wk = `3.5` h/wk × 6 enclosed sites):
   requires **both** `CAP-INC-02` (`liquid_handling`) and `CAP-INC-06` (`sterile_technique`).
   `CAP-INC-06` unlocks `0` h/wk standalone without `CAP-INC-02`.

Subtracting `45` h/wk from `375.1875` h/wk reconciles exactly to the Phase 3 portfolio
ceiling of **`330.1875` h/wk** across all `<= S2_human_in_loop` crew tasks (out of
`447.6875` h/wk total crew demand; the remaining `117.5` h/wk is irreducible
`S3_crew_judgement_only` work that is intentionally excluded).

## Coupling to OCE `fabrication_bay` schedule & `spares-requests.json`

Across all 6 increments, the conceptual one-time initial hardware build totals **`373` h**
across the 7 active sites (`185` h `additive_fabrication`, `188` h `machining_welding`,
`0` h `software_only`), which conserves identically across sites (`57` h/site × 6 enclosed
sites + `31` h on `earth-surface-rural-florida` = `373` h) and across OCE workshop slot
categories (`humanoid_wear_parts_and_brackets`: `185` h, `scrubber_and_pump_brackets`: `90` h,
`hydroponic_and_irrigation_fixtures`: `77` h, `drone_airframe_and_mount_spares`: `21` h,
`none_software_boundary`: `0` h).

Per `examples/settlement-002/spares-requests.json`, comparative alternative sites are
evaluated **individually** (not as simultaneous multi-planet deployments):

| Site | OCE fab-bay cap (h/wk) | Phase 3 allocated fab (h/wk) | Humanoid recurring spares (h/wk) | Net site fab headroom (h/wk) | Net `WO-ROB-001` (`5.25` h/wk) headroom | Roadmap 1× build (h) | Weeks at full site headroom | Weeks within `WO-ROB-001` only | Phase 3 `settlement-002` crosscheck |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `earth-subsurface` | `35` | `5.74895` | `2.42895` | `29.25105` | `2.82105` | `57` | `1.948648` | `20.205243` | `exceeds_settlement_002_surplus` |
| `moon-subsurface` | `42` | `6.806927` | `2.986927` | `35.193073` | `2.263073` | `57` | `1.619637` | `25.186991` | `within_settlement_002_surplus` |
| `mars-subsurface` | `40.25` | `6.619548` | `2.799548` | `33.630452` | `2.450452` | `57` | `1.694892` | `23.261015` | `within_settlement_002_surplus` |
| `earth-underwater` | `29.75` | `3.0712` | `2.2512` | `26.6788` | `2.9988` | `57` | `2.136528` | `19.007603` | `within_settlement_002_surplus` |
| `orbital-station` | `29.75` | `4.634275` | `0.814275` | `25.115725` | `4.435725` | `57` | `2.269495` | `12.850211` | `exceeds_settlement_002_surplus` |
| `sky-island` | `29.75` | `5.9326` | `2.1126` | `23.8174` | `3.1374` | `57` | `2.393208` | `18.16791` | `within_settlement_002_surplus` |
| `earth-surface-rural-florida` | `35` | `11.25` | `0` *(regional)* | `23.75` | `5.25` | `31` | `1.305263` | `5.904762` | `no_baseline` |
| `satellite-platform` | `0` | `0` | `0` *(`0.275625` cargo)* | `0` | `0` | `0` | — | — | `within_settlement_002_surplus` |
| `deep-space-ship` | `0` | `0` | `0` | `0` | `0` | `0` | — | — | `no_baseline` |

Two planning caveats remain explicit in `capability-roadmap.json`:
1. **Dedicated slot vs. full-bay phasing:** At full site headroom (`23.75`–`35.19` h/wk),
   a site's one-time outfit (`57` h enclosed / `31` h rural Florida) fits in `1.3`–`2.4`
   weeks; confined strictly to `WO-ROB-001` surplus after recurring wear-part spares, it
   phases over `5.9`–`25.2` weeks (`moon-subsurface` is the tightest dedicated slot due to
   peak `2.986927` h/wk lunar regolith dust-seal wear).
2. **Fleet-capacity & energy headroom:** `earth-subsurface` and `orbital-station` already
   flag `exceeds_settlement_002_surplus` for humanoid hours in `site-summary.csv`. Closing
   the 6 skill gaps is necessary but not sufficient to transfer all `330.1875` h/wk off
   crew without future humanoid fleet-sizing and shared-bus energy expansion.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-003/allocation/humanoid-gaps.csv` (vendored Phase 3, hub `00508c63`) | `2770` | `da9fdaae2195b0ce57226c4e484b043a212aa7acfdc6830b1498e79aae0b6605` |
| `examples/settlement-003/allocation/site-summary.csv` (vendored Phase 3, hub `00508c63`) | `1371` | `5d8506448738a1e22b480001dc7b0a85fac595ae87d881731caa9fc5fa060d74` |
| `examples/settlement-003/capability-roadmap.json` | `51697` | `ab1434ba09064fe0dbc0df20cedf1034f9dba9afd232d2c0e269aa2d592ebae4` |
| `examples/settlement-003/operations-contribution.json` (frozen Phase 2, untouched) | `14485` | `6fa4d5221a02deea49f2bac3296798a40f910b4d008e919510c3b81d57607be3` |
| `examples/settlement-003/scenario.json` (frozen Phase 2, untouched) | `11221` | `c5ec0463af9f6ed752ff8cb39713ca837bd8c80b98f7d0114fa46f3c4c8219c6` |
