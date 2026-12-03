# Settlement-007 `CAP-INC` Stage-0 -> Stage-1 Parametric GD&T, `R0` Kinematic Envelope & Bench-Fixture Metrology Guide

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. Every datum reference frame, tolerance band, kinematic
> workstation envelope dimension, payload class, and Stage-1 metrology test case in this
> guide is a synthetic, strictly analytical **`R0`** concept specification. All 4 active
> `CAP-INC` groups (`CAP-INC-01`, `CAP-INC-02`, `CAP-INC-03`, `CAP-INC-05`) and all 10
> parts remain locked at `readiness_level: "R0"`, `checked_poses: 0` (zero URDF/IK solver
> poses executed), `part_mass_kg: null` (zero fabricated CAD masses),
> `sterile_fluid_path: false`, `physical_fabrication_authorized: false`,
> `physical_operation_authorized: false`, `clinical_or_live_tissue_authorized: false`,
> `manufacturing_release: false`, `fabrication_release: false`,
> `eligible_for_fabrication: false`, `simulation_only: true`, `human_review_required: true`,
> `physical_flight_ready: false`, `habitability_assessed: false`,
> `sustainability: "not_assessed"`, and `BG-001..015` `UNRESOLVED`. No physical robot,
> flight, fabrication, clinical, wet-lab, live-tissue, agronomic, habitation, or
> construction readiness is claimed.

This guide documents the Phase 4.3 `settlement-007` deliverable implemented in
`src/humanoid_robotics/stage0_stage1_envelope_spec.py` (schema
`humanoid-settlement-007-cap-inc-stage0-stage1-spec/1`) and emitted deterministically to
`examples/settlement-007/cap-inc-stage0-stage1-spec.json`.

## CLI commands

Run from the `humanoid-robotics/` repository root with Python 3.11 or later:

```sh
# 1. Emit canonical Phase 4.3 Stage-0 -> Stage-1 specification JSON
PYTHONPATH=src python3 -B -m humanoid_robotics.stage0_stage1_envelope_spec emit \
  --out examples/settlement-007/cap-inc-stage0-stage1-spec.json --force

# 2. Verify frozen Phase-2 pins, vendored Hub Phase-3 CSVs, R0 invariants & byte-exact determinism
PYTHONPATH=src python3 -B -m humanoid_robotics.stage0_stage1_envelope_spec check

# 3. Verify frozen Phase-2 operations-contribution/5 remains untouched & run full unit test suite
PYTHONPATH=src python3 -B -m humanoid_robotics.settlement_007 check
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

Equivalent top-level CLI export command:

```sh
PYTHONPATH=src python3 -B -m humanoid_robotics emit-stage0-stage1-spec \
  --out examples/settlement-007/cap-inc-stage0-stage1-spec.json --force
```

## 1. Hub Phase-3 `settlement-007` Allocation Anchor

Anchored to `habitat-resource-sandbox` Phase-3 `settlement-007` allocation
(commit `40d18eaeb1788e1d1f865927a2727a3983df0671`, portable ref
`habitat-resource-sandbox:examples/settlement-007/allocation/allocation.json`, `1728183` B,
SHA-256 `976fc241f35805bfacd279aae05e3f08320effa78396085ef3cec16edd633e7f`), with compact
CSV exports vendored byte-identically under `examples/settlement-007/hub/` for offline
verification:

- **Primary tie-break policy:** `prefer_non_humanoid_stationary_first` (`standard` retained for legacy comparison).
- **`fabrication_bay -> humanoid` displacement:** `0` h/wk across all 4 counterfactual scenarios and all 9 sites (`fabrication_bay` invariant at `80.652354` h/wk).
- **Humanoid utilization under relief:** invariant at `295.5` h/wk (`591` kWh/wk Pocket Pal allocated charging) across both `post_cap_inc_targeted_fleet_relief` and `post_cap_inc_full_fleet_relief`, with `0` crew loss vs legacy `standard` and `378` kWh/wk capacity charging saved by targeted vs full relief.
- **Pocket Pal charging saved vs legacy `standard`:** **`65 / 0 / 6 / 102` kWh/wk** across `baseline_r0`, `post_cap_inc_same_fleet`, `post_cap_inc_targeted_fleet_relief`, and `post_cap_inc_full_fleet_relief`.

| Counterfactual Scenario (`R0`) | Crew (h/wk) | Humanoid Alloc (h/wk) | Fab Bay Alloc (h/wk) | `fab -> hum` Displ. (h/wk) | Pocket Pal Alloc Prim / Std (kWh/wk) | Charging Saved vs Std (kWh/wk) | Saturated Sites |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_r0` | `370.5` | `76` | `80.652354` | `0` | `152` / `217` | `65` | `0` |
| `post_cap_inc_same_fleet` | `174.819993` | `271.680007` | `80.652354` | `0` | `543.360014` / `543.360014` | `0` | `3` |
| `post_cap_inc_targeted_fleet_relief` | `151` | `295.5` | `80.652354` | `0` | `591` / `597` | `6` | `0` |
| `post_cap_inc_full_fleet_relief` | `151` | `295.5` | `80.652354` | `0` | `591` / `693` | `102` | `0` |

### Ranked Hub `settlement-007` skill gaps mapped to active `CAP-INC` groups

Non-disjoint gap sum `221.5` h/wk vs unique `<= S2` ceiling `219.5` h/wk (`2` h/wk overlap on `rural-florida-agriculture:deep-space-capillary-hydroponics-irrigation-maintenance`):

| Rank | Skill ID | Mapped Increment | Gap (h/wk) | Sites | Tasks | Parts | Fab h/site (7-Site / 8-Site) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `instrument_operation` | `CAP-INC-01` | `86.5` | `8` | `5` | `3` | `14` (`98` / `112`) |
| 2 | `planting_harvesting` | `CAP-INC-03` | `61` | `8` | `5` | `2` | `10` (`70` / `80`) |
| 3 | `liquid_handling` | `CAP-INC-02` | `44` | `7` | `3` | `3` | `14` (`84` / `98`) |
| 4 | `irrigation_maintenance` | `CAP-INC-05` | `30` | `8` | `5` | `2` | `7` (`49` / `56`) |

Retired increments `CAP-INC-04` and `CAP-INC-06` remain excluded.

## 2. Stage-0 10-Part Parametric Datum & GD&T Concept Specification

All 10 parts follow ASME Y14.5-2018 analytical `R0` datum precedence **`A | B | C`** across `30` critical-to-function feature tolerances (`3` per part). Wrist-mounted parts (`CAP01-PART-01`, `CAP02-PART-01`, `CAP03-PART-02`, `CAP05-PART-01`) share a conceptual ISO 9409-1-31.5-4-M5 inspired coupling family (`31.5` mm pilot bore, `42` mm bolt circle, `75` mm nominal tool offset). Every part keeps `part_mass_kg: null`, `readiness_level: "R0"`, `checked_poses: 0`, `sterile_fluid_path: false`, `physical_fabrication_authorized: false`, and `clinical_or_live_tissue_authorized: false`.

| Part ID | Group | Process | Datum A (Flatness mm) | Datum B (Axis / Tol mm) | Datum C (Clocking / Tol mm) | Radial Clearance (mm) | Axial Endplay / Ang. Tol | Candidate Material Class (Unqualified Inert Only) | Stage-1 Tests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `CAP01-PART-01` | `CAP-INC-01` | `machining_welding` | Wrist flange (`0.025`) | `31.5` pilot bore (`0.03`) | Dowel slot (`0.05`) | `0.015–0.065` | `0.05` mm / `0.25°` | Anodized 6061/7075 Al + 316L inserts | `MET-01`, `MET-02` |
| `CAP01-PART-02` | `CAP-INC-01` | `additive_fabrication` | Stage base (`0.15`) | Cassette rail (`0.15`) | End stop (`0.2`) | `0.15–0.45` | `0.25` mm / `0.5°` | Matte black CF-PETG/PA12 or ESD ABS/PEEK | `MET-03`, `MET-04` |
| `CAP01-PART-03` | `CAP-INC-01` | `additive_fabrication` | Rear flange (`0.2`) | Probe bore (`0.2`) | Keyway slot (`0.25`) | `0.2–0.55` | `0.3` mm / `1°` | ESD PETG/PC-ABS or FR ULTEM/PA12 | `MET-05`, `MET-06` |
| `CAP02-PART-01` | `CAP-INC-02` | `machining_welding` | Block base (`0.03`) | QD bore (`0.04`) | Pump keyway (`0.06`) | `0.025–0.085` | `0.08` mm / `0.3°` | Passivated 316L SS / hard-anodized Al | `MET-07`, `MET-08` |
| `CAP02-PART-02` | `CAP-INC-02` | `additive_fabrication` | Rear spine (`0.18`) | Guide axis (`0.15`) | Syringe notch (`0.2`) | `0.1–0.35` | `0.2` mm / `0.5°` | Chem-resistant PETG/PP or GF-PA12/PEEK | `MET-09`, `MET-10` |
| `CAP02-PART-03` | `CAP-INC-02` | `additive_fabrication` | Tray underside (`0.3`) | Beaker well (`0.25`) | Clip edge (`0.35`) | `0.3–0.9` | `0.5` mm / `1.5°` | Watertight annealed PETG/PP or sealed HDPE | `MET-11`, `MET-12` |
| `CAP03-PART-01` | `CAP-INC-03` | `additive_fabrication` | Dovetail face (`0.15`) | Mold pin (`0.15`) | Tip rib (`0.2`) | `0.1–0.35` | `0.25` mm / `1°` | Rigid PETG/PA12 mold + Pt-cure silicone (`40±5` Shore A) | `MET-13`, `MET-14` |
| `CAP03-PART-02` | `CAP-INC-03` | `machining_welding` | Wrist flange (`0.05`) | Pivot bore (`0.05`) | Rail guide (`0.1`) | `0.02–0.08` | `0.1` mm / `0.4°` | Anodized 6061 Al + 440C/316L pivot & guard | `MET-15`, `MET-16` |
| `CAP05-PART-01` | `CAP-INC-05` | `machining_welding` | Wrist flange (`0.04`) | Drive axis (`0.05`) | Hex flat (`0.08`) | `0.1–0.35` | `0.15` mm / `1°` | Anodized 6061 Al body + 316L drive jaws | `MET-17`, `MET-18` |
| `CAP05-PART-02` | `CAP-INC-05` | `additive_fabrication` | Seal shoulder (`0.15`) | Port bore (`0.18`) | Clip rail (`0.25`) | `0.12–0.4` | `0.25` mm / `1.5°` | UV-stabilized ASA/PETG or PA12/PP | `MET-19`, `MET-20` |

## 3. Analytical `R0` Kinematic Workstation Target Envelope

Grounded in Pocket Pal's nominal CAD concept dimensions (`machine-cad-agent:configs/pocket_pal.json`, SHA-256 `9823e7208c01e831d9792b1005614dce90d960b28d7627dd8aad990602d3aeeb`, explicitly `nominal_cad_concept_not_measured_hardware`):

- **Nominal link geometry:** `shoulder_height = 330` mm, `shoulder_span = 220` mm, `shoulder_forward = 95` mm, `arm_upper = 180` mm, `arm_lower = 180` mm (`arm_link_sum = 360` mm), `tool_offset = 75` mm -> **`435` mm** theoretical straight-arm shoulder reach singularity limit; `bench_height = 180` mm, `gripper_max_opening = 130` mm.
- **Target reach box (base workstation frame, singularity-derated analytical `R0` box; `checked_poses: 0`):**
  - `X` forward: `160` to `410` mm (`dx = 250` mm)
  - `Y` lateral: `-260` to `+260` mm (`dy = 520` mm; central bimanual overlap `-110` to `+110` mm)
  - `Z` vertical: `180` to `540` mm (`dz = 360` mm)
  - **Box volume:** **`46.8` L** (`250 * 520 * 360 / 10^6`).
- **Scale reconciliation vs symbolic fleet sweep (`examples/inert-transfer-sweep-report.json`):** The symbolic sweep parameterizes `[0.4, 0.6, 0.8]` m reaches and `[2, 4, 6, 8]` kg payloads. Compact Pocket Pal's `410` mm stationary forward target box covers only the `0.4` m cell from a single stance; `0.6–0.8` m habitat racks and `> 1.2` kg payloads require base/rail repositioning or an updated Stage-2 full-scale URDF.
- **4 Approach corridors (`ik_verified: false`, `checked_poses: 0`):**
  - `CORR-CAP01-OPTICAL` (`220x180` mm aperture, `120` mm stroke, `30` mm obstacle / `50` mm microgravity tether clearance)
  - `CORR-CAP02-FLUID-INERT` (`240x220` mm aperture, `140` mm stroke, `35` mm obstacle / `50` mm tether clearance)
  - `CORR-CAP03-CEA-TRAY` (`320x200` mm aperture, `160` mm stroke, `25` mm obstacle / `50` mm tether clearance)
  - `CORR-CAP05-IRRIG-VALVE` (`200x190` mm aperture, `130` mm stroke, `30` mm obstacle / `50` mm tether clearance)
- **5 Fixture clearance zones (`analytical_r0_unverified`):** `ZONE-WRIST-QUICKCHANGE` (`65` mm radius, `25` mm axial stroke), `ZONE-OPTICAL-STAGE-KEEP-OUT` (`30` mm vertical / `25` mm lateral), `ZONE-INERT-SPILL-CONTAINMENT` (`35` mm perimeter / `80` mm shield, `sterile_fluid_path: false`), `ZONE-CEA-TRAY-AND-SHEAR-GUARD` (`15` mm rail / `30` mm guard keep-out), and `ZONE-MICROGRAVITY-ANCHOR-AND-TETHER` (`220x260` mm plate, `50` mm tether sweep).
- **4 Payload class targets (`measured_part_mass_kg: null`, `payload_verified: false`) & wrist torque envelope:**
  - `CLASS-A-LIGHT-INSTRUMENT` (`CAP-INC-01`, `<= 0.5` kg), `CLASS-B-INERT-MANIFOLD` (`CAP-INC-02`, `<= 1.2` kg), `CLASS-C-COMPLIANT-HARVEST` (`CAP-INC-03`, `<= 0.8` kg), `CLASS-D-VALVE-WRENCH` (`CAP-INC-05`, `<= 1` kg).
  - Nominal wrist torque reference: `0.2` Nm min seat, `0.45` Nm target, `0.7` Nm stop, `0.8` Nm reopen, `1` Nm damage limit (`1.5` Nm Stage-1 bench static wrench proof; `torque_limiting_interlock_verified: false`).

### Honest `R0` kinematic limits

`readiness_level: "R0"`, `checked_poses: 0`, `urdf_loaded: false`, `ik_solver_executed: false`, `collision_mesh_checked: false`, `whole_body_balance_simulated: false`, `microgravity_reaction_loads_simulated: false`, `part_mass_kg_all_null: true`, `sterile_fluid_path: false`, `physical_fabrication_authorized: false`, `physical_operation_authorized: false`, `clinical_or_live_tissue_authorized: false`.

## 4. Stage-1 Inert Bench-Fixture Metrology Test Matrix (`MET-01`..`MET-20`)

All `20` test cases (`2` per part across all `10` parts) operate strictly on **inert bench test coupons** (`test_article_scope: "inert_bench_coupon_only"`, `sterile_or_live_tissue_involved: false`, `required_mass_recording: true`, `tests_executed: 0`, `tests_passed: 0`). Both transition gates (`stage0_to_stage1_coupon_fabrication_gate` and `stage1_to_stage2_r1_progression_gate`) remain `status: "blocked"`, `authorized: false`.

| Test ID | Part ID | Category | Primary Quantitative Acceptance Criteria (Inert Bench Only) |
| --- | --- | --- | --- |
| `MET-01` | `CAP01-PART-01` | `dimensional_gdt` | Flatness `<= 0.025` mm; bore `31.5 ± 0.025` mm (`<= 0.03` perp.); bolt circle `<= 0.08` mm; `Ra <= 1.6` um; weigh mass |
| `MET-02` | `CAP01-PART-01` | `interface_repeatability_and_load` | `100` cycles `<= 0.05` mm radial/axial repeatability; `20 N` axial / `1.5 Nm` torque proof zero set |
| `MET-03` | `CAP01-PART-02` | `dimensional_gdt` | Flatness `<= 0.15` mm; pocket `76 ± 0.20` mm (`<= 0.20` par.); aperture `± 0.30` mm; weigh mass |
| `MET-04` | `CAP01-PART-02` | `interface_repeatability_and_load` | `50` dummy-cassette cycles `<= 0.15` mm X/Y drift; seating force `<= 5 N`; zero glass surrogate damage |
| `MET-05` | `CAP01-PART-03` | `dimensional_gdt` | Flange flatness `<= 0.20` mm; bore `28 ± 0.25` mm go/no-go; shroud profile `± 0.35` mm; weigh mass |
| `MET-06` | `CAP01-PART-03` | `interface_repeatability_and_load` | `50` docking cycles within `8–18 N`; `10`-min inverted 1g hold zero release; `<= 15%` wear delta |
| `MET-07` | `CAP02-PART-01` | `dimensional_gdt` | Flatness `<= 0.03` mm; seal bore `16 ± 0.04` mm (`Ra <= 0.8` um); bolt circle `<= 0.08` mm; weigh mass |
| `MET-08` | `CAP02-PART-01` | `inert_fluid_interface_and_pressure` | `150 kPa` inert water/dye `30`-min hold (`<= 2 kPa` drop); `50` disconnects `<= 0.05 mL` mean weep |
| `MET-09` | `CAP02-PART-02` | `dimensional_gdt` | Spine flatness `<= 0.18` mm; guide-rod parallelism `<= 0.15` mm (`90` mm stroke); saddle `<= 0.20` mm; weigh mass |
| `MET-10` | `CAP02-PART-02` | `inert_volumetric_and_stall_check` | `30` inert-water doses `± 2.0%` gravimetric repeatability; hard-stop stall `<= 25 N`; dry electronics housing |
| `MET-11` | `CAP02-PART-03` | `dimensional_gdt` | Underside flatness `<= 0.30` mm; nest `68 ± 0.40` mm; clip slot `7.5 ± 0.25` mm; weigh mass |
| `MET-12` | `CAP02-PART-03` | `inert_containment_and_retention` | `250 mL` inert dyed-water `60`-min hold zero blotter seepage; `>= 15 N` tubing clip pull (`25` cycles) |
| `MET-13` | `CAP03-PART-01` | `dimensional_and_elastomer_metrology` | Parting-line mismatch `<= 0.20` mm; dovetail `0.10–0.35` mm; cured inert pad `40 ± 5` Shore A; weigh mass |
| `MET-14` | `CAP03-PART-01` | `compliant_grasp_and_fatigue` | `200` inert foam-surrogate cycles; pinch force `<= 12 N`; zero tearing/delamination; `<= 5%` compression set |
| `MET-15` | `CAP03-PART-02` | `dimensional_gdt` | Flange `<= 0.05` mm; pivot `8 ± 0.03` mm (`Ra <= 1.6` um); guard slot `6 ± 0.12` mm; rail `20 ± 0.15` mm; weigh mass |
| `MET-16` | `CAP03-PART-02` | `interface_friction_and_guard_check` | `300` mm rail sliding force `<= 8 N`; spring blade-guard closes `50/50` manual cycles; zero guard rub |
| `MET-17` | `CAP05-PART-01` | `dimensional_gdt` | Flange `<= 0.04` mm; socket flats `22 ± 0.10` mm; concentricity `<= 0.08` mm; bolt circle `<= 0.10` mm; weigh mass |
| `MET-18` | `CAP05-PART-01` | `torque_and_wear_proof` | `100` quarter-turn bench cycles within `0.20–1.00 Nm`; `1.50 Nm` static proof zero set; zero collar rounding |
| `MET-19` | `CAP05-PART-02` | `dimensional_gdt` | Shoulder flatness `<= 0.15` mm; port OD `12 ± 0.18` mm; clip slot `14 ± 0.25` mm; weigh mass |
| `MET-20` | `CAP05-PART-02` | `inert_pressure_and_pull_retention` | `200 kPa` inert cold-water `15`-min hold (`<= 3 kPa` drop, zero leak); `>= 20 N` clip axial pull (`25` cycles) |

## 5. Pinned SHA-256 Digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `habitat-resource-sandbox:examples/settlement-007/allocation/allocation.json` (Hub Phase-3 ref) | `1728183` | `976fc241f35805bfacd279aae05e3f08320effa78396085ef3cec16edd633e7f` |
| `examples/settlement-007/hub/counterfactual-cap-inc.csv` (vendored Hub Phase-3) | `11704` | `bc39b6f51908caf6dbcbe7c8473b204e8fa582f126d1e1a22d8274f9923d794f` |
| `examples/settlement-007/hub/humanoid-skill-gaps.csv` (vendored Hub Phase-3) | `1972` | `9b7fb1d1f3ff490c8da1d4c50ba555e72c2c9fb7c65058e142b2d1213d8d1019` |
| `examples/settlement-007/cap-inc-stage0-stage1-spec.json` (Phase 4.3 deliverable) | `120545` | `11e202944b1236cc0f75dfb76895b50fed4bf3a255db234251880ef444b52767` |
| `examples/settlement-007/operations-contribution.json` (frozen Phase 2, untouched) | `17255` | `8da209b41f0b838e1df8ca5aef4c2bd12fc552948bba807d27b1d732922f0695` |
| `examples/settlement-007/scenario.json` (frozen Phase 2, untouched) | `16908` | `c116fd948ed6bd31aa4b4f4145330ab20ae06b77cb656273a021050c145ab475` |
| `src/humanoid_robotics/settlement_007_contract.py` (frozen Phase 2, untouched) | `107744` | `90c3245a41067833281c309ffb885be0e30c7be7a5256885f92b5f444c2f511e` |
