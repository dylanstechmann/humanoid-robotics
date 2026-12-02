# Settlement-005 Targeted Fleet-Relief, Orbital-Station Closure & Payback

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All counterfactual scenarios, weekly task hours,
> targeted fleet-relief pools, analytical duty-cycle lower bounds, Ledger 1 radiator
> thermal deltas, cross-class displacement sensitivity checks, OCE fabrication-bay
> handoff schedules, and simulated payback ratios are synthetic and illustrative. Every
> scenario and capability increment stays strictly at `readiness: "R0"` (Pocket Pal
> `digital_concept`, `checked_poses == 0`), `simulation_only: true`,
> `counterfactual_simulation_only: true`, `physical_operation_authorized: false`,
> `sterile_fluid_path: false`, `manufacturing_release: false`,
> `fabrication_release: false`, `eligible_for_fabrication: false`,
> `human_review_required: true`, `physical_flight_ready: false`,
> `habitability_assessed: false`, `sustainability: "not_assessed"`, and `BG-001..015`
> `UNRESOLVED`. No physical robot, flight, fabrication, clinical, wet-lab, sterile,
> agronomic, habitation, life-support, or construction readiness is claimed.

This document records the Phase 4.2 `settlement-005` analysis emitted by
`src/humanoid_robotics/cap_inc_impact_v2.py` (`emit-targeted-fleet-relief`, schema
`humanoid-targeted-fleet-relief-and-orbital-closure/1`) as
`examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json`.

## Upstream inputs and credits

- **Phase 3 `settlement-005` 14-active-repo portfolio allocation (`habitat-resource-sandbox`,
  commit `77cce813e8e77cc1556fadc1c169bbdbab8464cf`, `allocation.json` `1468270` B, SHA-256
  `9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178`):**
  compact CSV exports vendored byte-exact under `examples/settlement-005/allocation/` so
  re-emission and unit tests execute 100% offline inside `humanoid-robotics`:
  - `examples/settlement-005/allocation/counterfactual-cap-inc.csv` (`9175` B, SHA-256 `2bdaa2ff...`)
  - `examples/settlement-005/allocation/energy-thermal-overlay.csv` (`4311` B, SHA-256 `ddea3d44...`)
  - `examples/settlement-005/allocation/site-summary.csv` (`1841` B, SHA-256 `e81a89b9...`)
  - `examples/settlement-005/allocation/humanoid-skill-gaps.csv` (`1972` B, SHA-256 `9b7fb1d1...`)
- **Cross-referenced frozen artifacts (`humanoid-robotics`, completely untouched):**
  - `examples/settlement-005/scenario.json` (`15581` B) and
    `examples/settlement-005/operations-contribution.json` (`16659` B, SHA-256 `3f6b1a3c...`, byte-frozen)
  - `examples/settlement-004/cap-inc-simulation-impact.json` (`68236` B, 20-repo comparison baseline)
  - `examples/settlement-004/fleet-relief-analysis.json` (`27796` B, Option B `+1` unit charging/spares)
  - `examples/settlement-003/capability-roadmap.json` (`51697` B, `CAP-INC-01..06` build-hour definitions)
  - `examples/settlement-002/spares-requests.json` (`91216` B, per-site wear-part fab rates)
  - `robots/pocket-pal/profile.json`
- **Pinned thermal physics reference (`habitat-resource-sandbox`, read-only):**
  `examples/settlement-004/deep-space-ship-ledgers-v2.json` (SHA-256 `a454387f...`,
  CODATA 2018 Stefan-Boltzmann `sigma = 5.670374419e-8 W/(m^2 K^4)`, emissivity `0.85`,
  `T_rad = 290 K`, sink temperatures `50 K` / `200 K` / `240 K`).

## CLI command

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
PYTHONPATH=src python3 -B -m humanoid_robotics emit-targeted-fleet-relief \
  --out examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json --force
```

`emit-targeted-fleet-relief` parses and cross-validates all four vendored Phase 3 CSVs
against `examples/settlement-005/scenario.json`, `operations-contribution.json`,
`settlement-004/cap-inc-simulation-impact.json`, `fleet-relief-analysis.json`,
`settlement-003/capability-roadmap.json`, `settlement-002/spares-requests.json`, and
`robots/pocket-pal/profile.json`; enforces `Decimal` conservation, 4-scenario
monotonicity, CSV cross-parity, and `R0` governance boundaries via
`validate_targeted_fleet_relief_and_orbital_closure`; writes canonical UTF-8 LF JSON; and
enforces symlink and unforced-overwrite guards on `--out`.

## 1. 4-Way Portfolio Relief Comparison (+ Analytical Duty-Cycle Bound)

Across all 9 sites in the 14-active-repo portfolio (`718.152354` h/wk total demand,
`151` h/wk irreducible `S3_crew_judgement_only` floor, `219.5` h/wk unique
`<= S2_human_in_loop` baseline crew ceiling):

| Relief Configuration (all `R0`, `counterfactual_simulation_only: true`) | Automated (h/wk) | Crew (h/wk) | Auto % (Lift vs. Base) | Added Hum Cap (h/wk) | Added Cap Charging (kWh/wk) | Hum Alloc / Cap (h/wk) | Alloc Charging (kWh/wk) | Crew Freed (h/wk) | Residual `<= S2` (h/wk) | Sat Sites |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_r0` | `347.652354` | `370.5` | `48.4093%` (`+0`) | `0` | `0` | `108.5 / 300.38001` | `217` | `0` | `219.5` | `0` |
| `post_cap_inc_same_fleet` | `543.332361` | `174.819993` | `75.657%` (`+27.2477` pp) | `0` | `0` | `271.680007 / 300.38001` | `543.360014` | `+195.680007` | `23.819993` | `3` |
| **`post_cap_inc_targeted_fleet_relief`** *(Moon/Mars/Orbital ONLY)* | **`567.152354`** | **`151`** | **`78.9738%` (`+30.5645` pp)** | **`+105`** | **`+210`** | **`298.5 / 405.38001`** | **`597`** | **`+219.5`** | **`0`** | **`0`** |
| **`duty_cycle_extension_bound`** *(analytical min on 3 sites)* | **`567.152354`** | **`151`** | **`78.9738%` (`+30.5645` pp)** | **`+23.819993`** | **`+47.639986`** | **`295.5 / 324.200003`** *(0-disp)* | **`591`** | **`+219.5`** | **`0`** | `0` *(0 margin)* |
| `post_cap_inc_full_fleet_relief` *(8 sites)* | `567.152354` | `151` | `78.9738%` (`+30.5645` pp) | `+294` | `+588` | `346.5 / 594.38001` | `693` | `+219.5` | `0` | `0` |

### Key findings

- **Same-fleet saturation drops from 6 sites (`111.30749` h/wk) in `settlement-004` to
  ONLY 3 sites (`23.819993` h/wk) in `settlement-005`:** `moon-subsurface` (`5.794997` h/wk
  overflow), `mars-subsurface` (`2.524996` h/wk overflow), and `orbital-station` (`15.5`
  h/wk overflow). All 6 other sites (`earth-subsurface`, `earth-underwater`, `sky-island`,
  `earth-surface-rural-florida`, `deep-space-ship`, `satellite-platform`) reach their exact
  `S3` floor without adding a single humanoid unit.
- **Targeted 3-site relief dominates full 8-site relief:** adding `+1` Pocket Pal unit ONLY
  to `moon-subsurface` (`+42` h/wk), `mars-subsurface` (`+42` h/wk), and `orbital-station`
  (`+21` h/wk) = **`+105` h/wk (`+210` kWh/wk)** achieves **`0` saturated sites**, **`0` h/wk
  overflow**, and the **exact `151` h/wk `S3` floor** (`+219.5` crew h/wk freed). Compared to
  full 8-site relief (`+294` h/wk / `+588` kWh/wk, which frees **`0` extra crew hours**),
  targeted relief **saves `189` h/wk = `378` kWh/wk (`54` kWh/d) = `64.2857%` (`0.642857`)
  of added capacity charging** and **`96` kWh/wk (`13.714286` kWh/d) of allocated charging**.
- **Analytical `duty_cycle_extension_bound` (`+23.819993` h/wk / `+47.639986` kWh/wk):**
  adding the exact minimum overflow hours on those 3 sites (`+5.794997` Moon = `+14.0638%`
  stretch, `+2.524996` Mars = `+5.6773%` stretch, `+15.5` Orbital = `+73.8095%` stretch)
  saves `270.180007` h/wk (`540.360014` kWh/wk = `91.898%`) vs. full relief and `81.180007`
  h/wk (`162.360014` kWh/wk = `77.3143%`) vs. targeted relief, with `1.208676` h/wk total
  incremental wear-part spares load — at the cost of zero operational margin on the 3
  stretched sites. On `orbital-station`, stretching 1 unit from `3` to `5.214286` h/d
  (`+73.81%`) motivates a discrete 2nd anchored unit (`42` h/wk, `5.5` h/wk spare), whereas
  Moon and Mars could alternatively absorb small overflow via modest duty-cycle extensions.

### Per-site 4-scenario breakdown

| Site | Demand (h/wk) | `S3` Floor | `baseline_r0` Auto % (`Hum`) | `same_fleet` (`<=S2` Rem, `Hum`, Sat?) | `targeted_relief` (`<=S2` Rem, `Hum`, Spare) | `full_relief` (`Hum`, Fab Disp vs. Targ) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `earth-subsurface` | `120.198568` | `21.5` | `49.2506%` (`24.75/53.700003`) | `0`, `50.5/53.700003`, ok | `0`, `50.5/53.700003`, `3.200003` | `67.75/95.700003`, `17.25` |
| `moon-subsurface` | `91.486927` | `20.5` | `38.2425%` (`11/41.205003`) | `5.794997`, `41.205003/41.205003`, **SAT** | `0`, `47/83.205003`, `36.205003` | `47/83.205003`, `0` |
| `mars-subsurface` | `95.299548` | `21` | `40.1886%` (`11/44.475004`) | `2.524996`, `44.475004/44.475004`, **SAT** | `0`, `50/86.475004`, `36.475004` | `50/86.475004`, `0` |
| `earth-underwater` | `81.7512` | `20.5` | `41.8969%` (`14/42`) | `0`, `38/42`, ok | `0`, `38/42`, `4` | `41/84`, `3` |
| `orbital-station` | `81.814275` | `21` | `46.8308%` (`14/21`) | `15.5`, `21/21`, **SAT** | `0`, `36.5/42`, **`5.5`** | `36.5/42`, `0` |
| `satellite-platform` | `4` | `0` | `100%` (`4/7`) | `0`, `4/7`, ok | `0`, `4/7`, `3` | `4/7`, `0` |
| `sky-island` | `95.132218` | `21.5` | `50.0695%` (`17/42`) | `0`, `37/42`, ok | `0`, `37/42`, `5` | `43/84`, `6` |
| `earth-surface-rural-florida` | `89.769618` | `10.5` | `68.809%` (`5.25/28`) | `0`, `17.5/28`, ok | `0`, `17.5/28`, `10.5` | `34.75/70`, `17.25` |
| `deep-space-ship` | `58.7` | `14.5` | `49.7445%` (`7.5/21`) | `0`, `18/21`, ok | `0`, `18/21`, `3` | `22.5/42`, `4.5` |
| **Portfolio Total** | **`718.152354`** | **`151`** | **`48.4093%` (`108.5/300.38001`)** | **`23.819993`, `271.680007/300.38001`, 3 SAT** | **`0`, `298.5/405.38001`, `106.88001`** | **`346.5/594.38001`, `48`** |

## 2. `orbital-station` Closure Analysis (`20 → 14` Repo Delta)

In `settlement-004` (20 repos), `orbital-station` carried `52.3125` h/wk of post-`CAP-INC`
humanoid demand against `42` h/wk (2 anchored microgravity units), leaving `10.3125` h/wk
residual `<= S2` overflow (`4.8125` h/wk longevity + `5.5` h/wk non-longevity) and implying
a 3rd orbital unit.

In `settlement-005` (14 active repos), pruning the 6 retired repos removes `14` task units
(`31.8825` h/wk total) while 5 newly added active-repo task units (`4.5` h/wk total: `4`
h/wk `S0_software_only` + `0.5` h/wk `S3_crew_judgement_only`) add **`0` h/wk of humanoid
demand** (net `-27.3825` h/wk demand: `109.196775 → 81.814275` h/wk, `44 → 35` units,
`S3` floor `22.5 → 21` h/wk):

- **Exact retired humanoid-bound hours removed (`15.8125` h/wk):**
  - `open-perfusion-rig:benchtop-carriage-pump-assembly`: `1.5` h/wk *(baseline humanoid)*
  - `open-perfusion-rig:flow-rate-pressure-calibration`: `2` h/wk *(`CAP-INC-01`)*
  - `organoid-oxygen-lab:perfusion-oxygen-boundary-setup`: `4` h/wk *(`CAP-INC-01` + `CAP-INC-02`)*
  - `organoid-phenotyping:brightfield-organoid-imaging-limited-envelope`: `4.8125` h/wk *(`CAP-INC-01`)*
  - `organoid-phenotyping:culture-media-exchange`: `3.5` h/wk *(`CAP-INC-02` + `CAP-INC-06`)*
- **Exact closure algebra:**
  - Post-`CAP-INC` humanoid demand: `52.3125 - 15.8125 = 36.5` h/wk (`14` baseline + `22.5`
    unlocked `<= S2`).
  - Under `same_fleet` (1 unit = `21` h/wk): `15.5` h/wk overflow (`21/21` saturated).
  - Under `targeted_fleet_relief` (2 anchored units = `42` h/wk): **`36.5 / 42` h/wk
    (`86.9048%` utilization), `5.5` h/wk spare (`15.8125 - 10.3125 = 5.5`), `0` h/wk
    overflow, exact `21` h/wk `S3` floor — NO 3rd orbital unit needed.**
- **2nd anchored unit electrical, Ledger 1 thermal radiator, and wear-part fab delta:**
  - **Charging load:** `+21` h/wk (`+3` h/d) = **`+42` kWh/wk = `+6` kWh/d = `+0.25` kW**
    (`250` W daily average; allocated delta `same → targeted` is `+31` kWh/wk = `+4.428571`
    kWh/d = `+0.184524` kW). Note that pruning retired `organoid-oxygen-lab` and
    `organoid-phenotyping` frees `6.98875` kWh/d (`318.036569 → 311.047819` kWh/d), while
    `orbital-station` remains in a `-207.047819` kWh/d shared-bus deficit (`104` kWh/d supply).
  - **Ledger 1 radiator area delta (`eps = 0.85`, `T_rad = 290 K`, `sigma = 5.670374419e-8`):**
    - At `T_sink = 50 K` (`340.595349` W/m²): **`+0.734009` m²** for `+0.25` kW capacity
      (`+0.541768` m² for `+0.184524` kW allocated delta).
    - At `T_sink = 200 K` (`263.779496` W/m²): **`+0.947761` m²** for `+0.25` kW capacity
      (`+0.699538` m² for `+0.184524` kW allocated delta).
    - At `T_sink = 240 K` (`180.986585` W/m²): **`+1.381318` m²** for `+0.25` kW capacity
      (`+1.019544` m² for `+0.184524` kW allocated delta).
  - **Recurring wear-part spares fabrication load:** **`+0.814275` h/wk** (`0.94605` parts/wk;
    `part_mass_kg: null`), lifting station fab allocation from `3.814275` to `4.62855` h/wk
    within `29.75` h/wk OCE capacity (`25.12145` h/wk site headroom; `3.62145` h/wk
    `WO-ROB-001` headroom).

## 3. Cross-Class Performer Displacement & Least-Displacement Check

Under the standard `(-remaining_capacity, capability_id)` deterministic tie-breaker,
adding humanoid capacity onto unsaturated sites shifts dual-eligible `machine_maintenance`
tasks from `fabrication_bay` to `humanoid`, freeing **`0` extra crew hours** while adding
`+2` kWh/robot-h charging:

- **`same_fleet → targeted_fleet_relief`:** `3` h/wk shifted (`mars-subsurface`:
  `humanoid-robotics:actuator-seal-maintenance`, `5.799548 → 2.799548` h/wk), adding `+6`
  kWh/wk charging for `0` extra crew hours freed.
- **`targeted_fleet_relief → full_fleet_relief`:** **`48` h/wk shifted** across 5
  already-unsaturated sites (`earth-subsurface` `17.25`, `earth-surface-rural-florida`
  `17.25`, `earth-underwater` `3`, `sky-island` `6`, `deep-space-ship` `4.5`; 15 task
  units), wasting **`+96` kWh/wk (`+13.714286` kWh/d)** charging for `0` extra crew hours
  freed.
- **`baseline_r0 → full_fleet_relief`:** `18.5` h/wk of baseline `fabrication_bay` work
  displaced (`+37` kWh/wk charging; 6 task units).
- **Read-only Phase 3 least-displacement sensitivity (`retain_baseline_non_humanoid`):**
  confirms **`0` baseline non-humanoid displacement** and **identical per-site and
  portfolio crew hours freed** across all 4 scenarios (`0`, `195.680007`, `219.5`, `219.5`
  h/wk), saving `6` kWh/wk under targeted relief (`295.5` vs. `298.5` humanoid h/wk) and
  `37` kWh/wk under full relief (`328` vs. `346.5` h/wk; or `102` kWh/wk under
  `prefer_non_humanoid_stationary_first` at `295.5` vs. `346.5` h/wk).

## 4. Updated 4-Increment `CAP-INC` Simulated `R0` Fab Payback

With `organoid-phenotyping` retired, `CAP-INC-04` (`data_review_evidence`, `0` h) and
`CAP-INC-06` (`sterile_technique`, `72` h across 6 enclosed sites) drop out, leaving 4
active hardware increments (`CAP-INC-01` `98` h, `CAP-INC-02` `84` h, `CAP-INC-03` `70` h,
`CAP-INC-05` `49` h → **`301` h** across 7 roadmap sites = `373 - 72`; `161` h
`additive_fabrication` + `140` h `machining_welding`; `45` h/site × 6 enclosed sites + `31`
h `earth-surface-rural-florida`), plus `45` h optional `deep-space-ship` kit (`346` h
extended 8-site total). The 4 ranked skills sum to `221.5` h/wk non-disjoint (`86.5 + 61 +
44 + 30`), minus `2` h/wk multi-skill overlap
(`rural-florida-agriculture:deep-space-capillary-hydroponics-irrigation-maintenance`) =
**`219.5` h/wk unique `<= S2` ceiling**:

- **7-site `same_fleet`:** `301 / 195.680007` = **`1.538226` weeks equivalent**
- **7-site `targeted_fleet_relief` (and `full_fleet_relief` / `duty_cycle_extension_bound`):**
  `301 / 219.5` = **`1.371298` weeks equivalent**
- **8-site extended (incl. optional `45` h `deep-space-ship` kit):**
  `346 / 219.5` = **`1.57631` (`1.576310`) weeks equivalent** (`346 / 195.680007 = 1.768193` wk at `same_fleet`)
- **Single-habitat ratios (comparative sites individually):** `1.139241` wk
  (`earth-subsurface`: `45 / 39.5`), `1.25` wk (`moon-subsurface` & `mars-subsurface`: `45 /
  36`), `1.666667` wk (`earth-underwater`: `45 / 27`), `1.730769` wk (`sky-island`: `45 /
  26`), `1.771429` wk (`earth-surface-rural-florida`: `31 / 17.5`), `2` wk
  (`orbital-station`: `45 / 22.5`), and `3` wk optional kit (`deep-space-ship`: `45 / 15`).

All payback ratios remain strictly synthetic `R0` bookkeeping excluding `R1`–`R5`
qualification, `checked_poses == 0` whole-body reach/contact testing, null hardware/feedstock
masses, shared-bus charging expansion, recurring spares, `sterile_fluid_path=false`, and
unresolved `BG-001..015`.

## 5. Dual `settlement-002` Robot Surplus Clearance (`7/7` Clear Adjusted Surplus)

Adding back frozen `settlement-002` robot demand of pruned `organoid-phenotyping` (`9.625`
h/wk on `earth-subsurface`; `4.8125` h/wk on the other 5 enclosed sites) without mutating
`examples/settlement-002/*` clears both formerly pinched sites so **7 of 7 baseline sites**
sit inside `active_14_repo_adjusted_surplus` (`earth-surface-rural-florida` and
`deep-space-ship` remain `no_baseline`):

| Site | Alloc Hum (h/wk) | Frozen `s002` Surplus (h/wk) | Frozen Status | Pruned `organoid-phenotyping` (h/wk) | Adjusted 14-Repo Surplus (h/wk) | Adjusted Margin (h/wk) | Adjusted Status |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **`earth-subsurface`** | **`24.75`** | `24.581718` | `exceeds_settlement_002_surplus` | `+9.625` | **`34.206718`** | **`+9.456718`** | `within_active_14_repo_adjusted_surplus` |
| `moon-subsurface` | `11` | `14.611926` | `within_settlement_002_surplus` | `+4.8125` | `19.424426` | `+8.424426` | `within_active_14_repo_adjusted_surplus` |
| `mars-subsurface` | `11` | `20.315533` | `within_settlement_002_surplus` | `+4.8125` | `25.128033` | `+14.128033` | `within_active_14_repo_adjusted_surplus` |
| `earth-underwater` | `14` | `27.990186` | `within_settlement_002_surplus` | `+4.8125` | `32.802686` | `+18.802686` | `within_active_14_repo_adjusted_surplus` |
| **`orbital-station`** | **`14`** | `13.219472` | `exceeds_settlement_002_surplus` | `+4.8125` | **`18.031972`** | **`+4.031972`** | `within_active_14_repo_adjusted_surplus` |
| `satellite-platform` | `4` | `7` | `within_settlement_002_surplus` | `0` | `7` | `+3` | `within_active_14_repo_adjusted_surplus` |
| `sky-island` | `17` | `28.865186` | `within_settlement_002_surplus` | `+4.8125` | `33.677686` | `+16.677686` | `within_active_14_repo_adjusted_surplus` |

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| Hub `allocation.json` (pinned upstream, `habitat-resource-sandbox` `77cce813e8e77cc1556fadc1c169bbdbab8464cf`) | `1468270` | `9fb0aadcd290c60f155ef4da096dcb9b797b63fb6bf743c3ead6e6d26f18d178` |
| `examples/settlement-005/allocation/counterfactual-cap-inc.csv` (vendored Phase 3) | `9175` | `2bdaa2ff855fbb68b980bcdedbb961bbfa1a27d60372391f6ccf218fec711ba4` |
| `examples/settlement-005/allocation/energy-thermal-overlay.csv` (vendored Phase 3) | `4311` | `ddea3d440b0652ba734f93030590a1f3311d415f5f1f3940abb4d1ea7c190df3` |
| `examples/settlement-005/allocation/site-summary.csv` (vendored Phase 3) | `1841` | `e81a89b9531c046f522dccbdb310d5dde5e80d1d0f9692a23ff97f3fc81e0c98` |
| `examples/settlement-005/allocation/humanoid-skill-gaps.csv` (vendored Phase 3) | `1972` | `9b7fb1d1f3ff490c8da1d4c50ba555e72c2c9fb7c65058e142b2d1213d8d1019` |
| `examples/settlement-005/targeted-fleet-relief-and-orbital-closure.json` | `124930` | `824e606aba3ab792854a3dd79015267069552525b8473dc947c0f8c37a4667e2` |
| `examples/settlement-005/operations-contribution.json` (frozen Phase 2, untouched) | `16659` | `3f6b1a3c3f39d2541d4e30654e9d9a42c540683af22f149d58886838a3904dc0` |
| `examples/settlement-005/scenario.json` (frozen Phase 2, untouched) | `15581` | `0be359efe13d7fd471f9e825d8a384507638dda0080895e984ff94ad61611217` |
