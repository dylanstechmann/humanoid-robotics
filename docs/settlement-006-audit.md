# Settlement-006 Site-Matched Payback, Burst-Thermal Smoothing & `CAP-INC` `R0` Readiness Audit

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All counterfactual scenarios, weekly task hours,
> site-matched payback ratios, least-displacement charging savings, `deep-space-ship`
> burst-thermal radiator areas, and `CAP-INC-01/02/03/05` readiness gate checklists are
> synthetic and illustrative. Every increment and part stays strictly at
> `current_readiness: "R0"` (Pocket Pal `digital_concept`, `checked_poses == 0`),
> `simulation_only: true`, `counterfactual_simulation_only: true`,
> `physical_operation_authorized: false`, `sterile_fluid_path: false`,
> `manufacturing_release: false`, `fabrication_release: false`,
> `eligible_for_fabrication: false`, `human_review_required: true`,
> `physical_flight_ready: false`, `habitability_assessed: false`,
> `sustainability: "not_assessed"`, and `BG-001..015` `UNRESOLVED`. No physical robot,
> flight, fabrication, clinical, wet-lab, sterile, agronomic, habitation, life-support,
> or construction readiness is claimed.

This document records the Phase 4.2 `settlement-006` audit implemented in
`src/humanoid_robotics/settlement_006_audit.py` (`emit-settlement-006-audit`, schema
`humanoid-settlement-006-matched-payback-burst-thermal-readiness/1`) as
`examples/settlement-006/matched-payback-burst-thermal-and-readiness.json`.

## Upstream inputs and credits

- **Phase 3 `settlement-006` 14-active-repo allocation (`habitat-resource-sandbox`,
  commit `27b8ed8c7a21daa17795bd61fb21335ac5a94143`, `allocation.json` `1592555` B,
  SHA-256 `c0ba3a89a0501267e5c3a54ebf138d2a6adfd78c59292f9a857c6e4ace77c7c9`):**
  four compact CSV exports vendored byte-identically under `examples/settlement-006/hub/`
  so re-emission, `check`, and unit tests execute 100% offline inside `humanoid-robotics`:
  - `examples/settlement-006/hub/site-summary.csv` (`2203` B)
  - `examples/settlement-006/hub/counterfactual-cap-inc.csv` (`11704` B)
  - `examples/settlement-006/hub/energy-thermal-overlay.csv` (`5981` B)
  - `examples/settlement-006/hub/closure-trade-summary.csv` (`8409` B)
- **Frozen Phase 1/2 `settlement-006` & prior artifacts inside `humanoid-robotics`
  (read-only, byte-untouched):**
  - `examples/settlement-006/operations-contribution.json` (`17132` B, Phase-2 pin untouched)
  - `examples/settlement-006/scenario.json` (`16069` B) and
    `src/humanoid_robotics/settlement_006_contract.py` (`96957` B)
  - `examples/settlement-003/capability-roadmap.json` (`CAP-INC-01/02/03/05` 10-part definitions)
  - `examples/settlement-004/fleet-relief-analysis.json` (Pocket Pal `2` kWh/robot-h and
    `deep-space-ship` anchored unit profile)
  - `robots/pocket-pal/profile.json` (`digital_concept` evidence baseline)
- **Pinned Hub closure-study references (`habitat-resource-sandbox`, read-only):**
  - `examples/settlement-006/deep-space-radiator-o2-closure.json` (`110129` B, SHA-256
    `b1bf34a7712a2a0507f8b34c53a48408ff60173cffa70f97eca0225ade607fa6`; CODATA 2018
    Stefan-Boltzmann `sigma = 5.670374419e-8 W/(m^2 K^4)`, emissivity `eps = 0.85`,
    passive radiator temperature `T_rad = 290 K`, sink temperatures `50 K` / `200 K` / `240 K`).
  - `examples/settlement-006/habitat-bus-closure-study.json` (`35029` B, SHA-256
    `56b808f8bb82fdecefa9cb1d95e271379a0da8b214777a9e7b1ae2253742a9a6`).

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# 1. Emit the canonical Phase 4.2 matched-payback, burst-thermal & R0 readiness audit
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-006-audit \
  --out examples/settlement-006/matched-payback-burst-thermal-and-readiness.json --force

# 2. Verify all 4 vendored Hub Phase-3 CSV pins, frozen Phase-2 inputs, physics/payback
#    invariants, R0 readiness bounds, and byte-exact determinism
PYTHONPATH=src python3 -B -m humanoid_robotics.settlement_006_audit check

# 3. Verify frozen Phase-2 operations-contribution/4 remains untouched & run full test suite
PYTHONPATH=src python3 -B -m humanoid_robotics.settlement_006 check
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

## 1. Site-Matched Payback Reconciliation (`Decimal`, `ROUND_HALF_EVEN`)

In `settlement-005`, reporting `301 / 219.5 = 1.371298` wk (`301 / 195.680007 = 1.538226`
wk same-fleet) mixed a **7-site OCE fabrication numerator** (`301` h across the 6 enclosed
habitats + `earth-surface-rural-florida`) with an **8-site portfolio crew-freed
denominator** (`219.5` / `195.680007` h/wk, which included `deep-space-ship`'s `15` h/wk
crew freed without its `45` h kit in the numerator).

`settlement-006` eliminates that cross-scope mismatch by enforcing strict numerator /
denominator site matching across all 4 active hardware increments (`CAP-INC-01` `98` h,
`CAP-INC-02` `84` h, `CAP-INC-03` `70` h, `CAP-INC-05` `49` h; `10` active parts; retired
`CAP-INC-04` and `CAP-INC-06` excluded):

| Scope (Numerator & Denominator Strictly Site-Matched) | Sites | One-Time Fab (h) | Additive / Machining (h) | Crew Freed Targeted (h/wk) | **Payback Targeted (wk)** | Crew Freed Same-Fleet (h/wk) | **Payback Same-Fleet (wk)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **7-site OCE-supported scope** *(excl. `deep-space-ship`, `satellite-platform`)* | 7 | `301` | `161` / `140` | `204.5` | **`1.471883`** | `180.680007` | **`1.665929`** |
| **8-site full scope** *(7 OCE sites + `deep-space-ship` `45` h kit)* | 8 | `346` | `185` / `161` | `219.5` | **`1.57631`** | `195.680007` | **`1.768193`** |
| Standalone `deep-space-ship` kit *(optional onboard/tanked kit)* | 1 | `45` | `24` / `21` | `15` | **`3`** | `15` | **`3`** |
| *Legacy `settlement-005` mismatched comparison (superseded)* | *7 / 8* | *`301`* | — | *`219.5`* | *`1.371298` (`-0.100584` wk)* | *`195.680007`* | *`1.538226` (`-0.127703` wk)* |

- Correcting the cross-scope mismatch restores **`+0.100584` wk (`+7.334963%`)** on targeted
  relief (`1.371298 -> 1.471883` wk) and **`+0.127703` wk (`+8.30197%`)** on same-fleet
  (`1.538226 -> 1.665929` wk).
- Uncrewed `satellite-platform` (`4/4` h/wk already automated, `0` `<= S2` gap, `0` fab h)
  is explicitly excluded from both crewed payback ratios.

### Per-site breakdown

| Site | Tier | In 7-Site OCE? | In 8-Site Full? | Fab (h) | Freed Same-Fleet (h/wk) | Freed Targeted (h/wk) | Payback Same-Fleet (wk) | Payback Targeted (wk) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `earth-subsurface` | `priority_integrated` | yes | yes | `45` | `39.5` | `39.5` | `1.139241` | `1.139241` |
| `moon-subsurface` | `priority_integrated` | yes | yes | `45` | `30.205003` | `36` | `1.489819` | `1.25` |
| `mars-subsurface` | `priority_integrated` | yes | yes | `45` | `33.475004` | `36` | `1.344287` | `1.25` |
| `earth-underwater` | `comparative_exploration` | yes | yes | `45` | `27` | `27` | `1.666667` | `1.666667` |
| `orbital-station` | `comparative_exploration` | yes | yes | `45` | `7` | `22.5` | `6.428571` | `2` |
| `satellite-platform` | `comparative_exploration` | no | no | `0` | `0` | `0` | `n/a` | `n/a` |
| `sky-island` | `comparative_exploration` | yes | yes | `45` | `26` | `26` | `1.730769` | `1.730769` |
| `earth-surface-rural-florida` | `terrestrial_field_site` | yes | yes | `31` | `17.5` | `17.5` | `1.771429` | `1.771429` |
| `deep-space-ship` | `comparative_transit_ledger` | no | yes | `45` | `15` | `15` | `3` | `3` |

### Least-displacement verification (`prefer_non_humanoid_stationary_first`)

Verified directly from vendored `examples/settlement-006/hub/counterfactual-cap-inc.csv`
and cross-checked against `site-summary.csv` and `energy-thermal-overlay.csv`:

| Counterfactual Scenario (`R0`) | Crew (h/wk) | Crew Delta vs Legacy `standard` | Humanoid Alloc Prim / Std (h/wk) | Fab Bay Prim / Std (h/wk) | Pocket Pal Alloc Prim / Std (kWh/wk) | **Charging Saved vs Legacy `standard` (kWh/wk)** | Primary `fab -> hum` Displacement (h/wk) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_r0` | `370.5` | `0` | `76` / `108.5` | `80.652354` / `48.152354` | `152` / `217` | **`65`** | **`0`** |
| `post_cap_inc_same_fleet` | `174.819993` | `0` | `271.680007` / `271.680007` | `80.652354` / `80.652354` | `543.360014` / `543.360014` | **`0`** | **`0`** |
| `post_cap_inc_targeted_fleet_relief` | `151` | `0` | **`295.5`** / `298.5` | `80.652354` / `77.652354` | `591` / `597` | **`6`** | **`0`** |
| `post_cap_inc_full_fleet_relief` | `151` | `0` | **`295.5`** / `346.5` | `80.652354` / `29.652354` | `591` / `693` | **`102`** | **`0`** |

- **`65 / 0 / 6 / 102` kWh/wk** Pocket Pal charging saved vs legacy `standard`.
- **`0` `fabrication_bay -> humanoid` displacement** (`fabrication_bay` invariant at
  `80.652354` h/wk across all 4 scenarios and every site).
- **`humanoid` invariant at `295.5` h/wk (`591` kWh/wk)** across both targeted and full
  relief, with **`0` crew loss** across every site and scenario (`378` kWh/wk capacity
  charging saved by targeted vs full relief).

## 2. Staggered vs Simultaneous Burst-Thermal Radiator Smoothing (`deep-space-ship`)

Each anchored microgravity Pocket Pal unit draws `2` kWh/robot-h = **`2.0 kW`** during
active charging/operation (`3` h/d = `21` h/wk, `6` kWh/d = `0.25` kW daily average).
Under `post_cap_inc_targeted_fleet_relief`, `deep-space-ship` stays on 1 unit (`18/21`
h/wk, `3` h/wk spare). Whenever a 2-unit fleet is carried (e.g., `post_cap_inc_full_fleet_relief`
or redundant transit backup: `42` h/wk = `6` h/d combined, `84` kWh/wk = `12` kWh/d = `0.5`
kW daily average), running or charging both units simultaneously imposes a **`4.0 kW`**
unbuffered instantaneous burst load on the passive `290 K` thermal rejection loop.

Staggering the two units into non-overlapping `3` h/d 1-unit shifts (`6` h/d active, `18`
h/d thermal-idle recovery) preserves 100% of daily energy (`12` kWh/d capacity; `5.142857`
kWh/d post-`CAP-INC` allocated) while cutting instantaneous peak burst load **`2x`
(`4.0 kW -> 2.0 kW`, saving `2.0 kW` peak thermal rejection)**.

Using CODATA 2018 `sigma = 5.670374419e-8 W/(m^2 K^4)`, `eps = 0.85`, `T_rad = 290 K`
(`A = Q_W / (eps * sigma * (T_rad^4 - T_sink^4))`), cross-checked against
`examples/settlement-006/hub/closure-trade-summary.csv` (`14`-repo augmented heat load
`18.367228` kW; nominal `50` m^2 radiator):

| Sink Case (`T_sink`) | `q_net` (W/m²) | Baseline +L4 `A_req` (m²) | Sim. 2-Unit Burst `4.0 kW` (m²) | Stag. 1-Unit Burst `2.0 kW` (m²) | **Radiator Area Saved (m²)** | Rounded (2 dp) | Peak Combined Sim / Stag (m²) | Dry Mass Saved @ `5 / 8 / 10 / 12` kg/m² (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deep_space_cruise_nominal_50K` (`50 K`) | `340.595349` | `53.926833` | `11.744142` | `5.872071` | **`5.872071`** | **`5.87`** | `65.670975` / `59.798904` | `29.360354` / `46.976566` / `58.720708` / `70.464849` |
| `sunlit_near_planet_conservative_200K` (`200 K`) | `263.779496` | `69.630994` | `15.164181` | `7.58209` | **`7.58209`** | **`7.58`** | `84.795175` / `77.213084` | `37.910452` / `60.656724` / `75.820905` / `90.985086` |
| `warm_planetary_high_beta_stress_240K` (`240 K`) | `180.986585` | `101.483921` | `22.101086` | `11.050543` | **`11.050543`** | **`11.05`** | `123.585007` / `112.534464` | `55.252714` / `88.404342` / `110.505428` / `132.606513` |

- Nominal `50 m^2` radiator peak margin improves by `+2.0 kW` at every sink temperature
  (`-5.337461 -> -3.337461` kW @ `50 K`, `-9.178254 -> -7.178254` kW @ `200 K`,
  `-13.317899 -> -11.317899` kW @ `240 K`).
- For contrast, steady-state daily-average two-unit heat (`0.5 kW`) corresponds to only
  `1.468018` / `1.895523` / `2.762636` m² — showing why shift staggering (or thermal
  capacitance buffering) is mandatory whenever peak charging/operation loads are rejected
  directly by the passive `290 K` radiator.
- **Conservative baseline-superposition note:** The `Peak Combined Sim / Stag` totals above
  add the full instantaneous `4.0 kW` / `2.0 kW` burst directly on top of the `18.367228 kW`
  14-repo augmented baseline (which already carries the 1-unit `0.25 kW` daily-average robot
  heat allowance, `0.734009` / `0.947761` / `1.381318` m² across `50 / 200 / 240 K`). That
  `+0.25 kW` superposition is a conservative upper bound on combined peak area and cancels
  out identically in the `2.0 kW` peak reduction and **`5.87 / 7.58 / 11.05` m²**
  (`5.872071` / `7.58209` / `11.050543` m²) staggering savings.
- Governance boundary preserved: `physical_flight_ready=false`,
  `habitability_assessed=false`, `sustainability=not_assessed`, `BG-001..015 UNRESOLVED`.

## 3. `CAP-INC-01/02/03/05` (`10` Parts) Stage-0 -> Stage-4 `R0` Readiness Checklist

Every active hardware increment (`CAP-INC-01`, `CAP-INC-02`, `CAP-INC-03`, `CAP-INC-05`;
`10` parts total) is governed by a fail-closed sequential five-stage engineering gate
checklist:

- **`STAGE-0` (CAD, Tolerance Stackup & Material Specification):** `concept_only_unreleased`
  (`gate_passed: false` — `part_mass_kg: null`, unmeasured hardware references, zero released
  drawings/BOMs, `manufacturing_release: false`, `fabrication_release: false`).
- **`STAGE-1` (Bench Fixture & Prototype Verification):** `blocked` (`gate_passed: false` —
  no fabricated bench coupon, no metrology/fitment/leak/wear verification,
  `eligible_for_fabrication: false`).
- **`STAGE-2` (Whole-Body Reachability, IK Poses & Contact Simulation):** `blocked`
  (`gate_passed: false` — `checked_poses: 0`, `whole_body_simulation: "missing"`,
  `balance_and_contact: "missing"` in `robots/pocket-pal/profile.json`).
- **`STAGE-3` (Safety-Rated Force/Torque Limiting & Interlock Qualification):** `blocked`
  (`gate_passed: false` — `measured_stopping: "missing"`, `protective_functions: "missing"`,
  no calibrated wrist F/T limiting or hardware E-stop/interlock certification).
- **`STAGE-4` (Sterile, Bio-Containment, Orbital/Microgravity & Site-Authority Qualification):**
  `blocked` (`gate_passed: false` — `sterile_fluid_path: false`, `physical_flight_ready: false`,
  `habitability_assessed: false`, `physical_operation_authorized: false`, `BG-001..015 UNRESOLVED`).

| Part ID | Increment | Skill | Process | Fab h/site (7-Site Total) | `part_mass_kg` | Readiness | `checked_poses` | `sterile_fluid_path` | `physical_op_auth` | Stage 0–4 Passed |
| --- | --- | --- | --- | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| `CAP01-PART-01` | `CAP-INC-01` | `instrument_operation` | `machining_welding` | `6` (`42`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP01-PART-02` | `CAP-INC-01` | `instrument_operation` | `additive_fabrication` | `5` (`35`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP01-PART-03` | `CAP-INC-01` | `instrument_operation` | `additive_fabrication` | `3` (`21`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP02-PART-01` | `CAP-INC-02` | `liquid_handling` | `machining_welding` | `7` (`42`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP02-PART-02` | `CAP-INC-02` | `liquid_handling` | `additive_fabrication` | `5` (`30`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP02-PART-03` | `CAP-INC-02` | `liquid_handling` | `additive_fabrication` | `2` (`12`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP03-PART-01` | `CAP-INC-03` | `planting_harvesting` | `additive_fabrication` | `6` (`42`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP03-PART-02` | `CAP-INC-03` | `planting_harvesting` | `machining_welding` | `4` (`28`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP05-PART-01` | `CAP-INC-05` | `irrigation_maintenance` | `machining_welding` | `4` (`28`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |
| `CAP05-PART-02` | `CAP-INC-05` | `irrigation_maintenance` | `additive_fabrication` | `3` (`21`) | `null` | `R0` | `0` | `false` | `false` | `0 / 5` |

Summary invariants: `current_readiness="R0"`, `checked_poses=0`, `sterile_fluid_path=false`,
`physical_operation_authorized=false`, `simulation_only=true`, `parts_at_r0=10`,
`parts_passing_stage_0..4=0`, `parts_authorized_for_fabrication=0`,
`parts_authorized_for_physical_operation=0`.

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-006/hub/site-summary.csv` (vendored Hub Phase 3) | `2203` | `1b05b34a101a60f4ce982014cd9f19d3675774213e8256dca9b7b25a39923a34` |
| `examples/settlement-006/hub/counterfactual-cap-inc.csv` (vendored Hub Phase 3) | `11704` | `bc39b6f51908caf6dbcbe7c8473b204e8fa582f126d1e1a22d8274f9923d794f` |
| `examples/settlement-006/hub/energy-thermal-overlay.csv` (vendored Hub Phase 3) | `5981` | `91258a6c29a733860122159c8f7932dad87f58c2677cd7331429af1a7cfe512c` |
| `examples/settlement-006/hub/closure-trade-summary.csv` (vendored Hub Phase 3) | `8409` | `35b575569169488e8d92e5d7fadd0c59c5988b72dbea6f9f9d8eb27b41210338` |
| `examples/settlement-006/matched-payback-burst-thermal-and-readiness.json` | `93533` | `e2e5fd1b3e4e309bf5ea40d135ecbafc76da92f48e43192e5d339a0d9a4b29fa` |
| `examples/settlement-006/operations-contribution.json` (frozen Phase 2, untouched) | `17132` | `279e6b7857cc9a92f2965f5ba5693f741b17430031f57c1fdff7a89581a9cdc3` |
| `examples/settlement-006/scenario.json` (frozen Phase 2, untouched) | `16069` | `ede4fbba0218b1fc2a05c4cf329e0730f952c81094161a45395d13ed16e92ff8` |
| `src/humanoid_robotics/settlement_006_contract.py` (frozen Phase 2, untouched) | `96957` | `334ecabac318a5b1de02e80c9c0de48862f680bea3ca8269428d02e5cadc6aca` |
