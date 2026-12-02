# Settlement-004 Fleet-Relief Analysis & Operations Contribution (`operations-contribution/2`)

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All quantities, weekly task hours, humanoid
> capabilities, fleet-relief options, charging loads, and wear-part fabrication requests
> are synthetic and illustrative. Pocket Pal remains strictly at `digital_concept` / `R0`
> with `checked_poses == 0`, `simulation_only=true`,
> `physical_operation_authorized=false`, `human_review_required=true`,
> `manufacturing_release=false`, `fabrication_release=false`, and
> `eligible_for_fabrication=false`. `BG-001..015` remain `UNRESOLVED`, `sustainability`
> remains `not_assessed`, and on `deep-space-ship` `physical_flight_ready=false` and
> `habitability_assessed=false`. No flight, physical robot, fabrication, clinical,
> wet-lab, habitation, life-support, agronomic, or construction readiness is claimed.

This document records the Phase 2 `settlement-004` deliverables implemented in
`src/humanoid_robotics/settlement_004.py` for the `robotics-bay` zone
(`humanoid-robotics`), backed by the vendored hub contract
`src/humanoid_robotics/settlement_004_contract.py` and canonical 9-site / 20-repo
scenario `examples/settlement-004/scenario.json`.

## Upstream inputs, credits, and non-regression boundary

- **`settlement-004` contract & scenario (`habitat-resource-sandbox`):**
  vendored byte-exact as `examples/settlement-004/scenario.json` (`12094` B,
  `settlement-operations-scenario/2`) and `src/humanoid_robotics/settlement_004_contract.py`
  (`47100` B, `operations-contribution/2` validator). Upgrades `deep-space-ship` to
  `comparative_transit_ledger` via 5/5 synthetic physical ledgers
  (`examples/settlement-004/deep-space-ship-ledgers-v2.json` in `habitat-resource-sandbox`)
  and extends the portfolio to 20 repositories with `evidence_depth` grading on longevity
  links.
- **Frozen `settlement-003` allocation & roadmap inputs (untouched):**
  `examples/settlement-003/allocation/site-summary.csv` (hub commit `00508c63`),
  `examples/settlement-003/capability-roadmap.json`, and `settlement-002` baseline net
  robot surpluses (`allocation.json` SHA-256 `03122bf6...`).
- **Frozen `settlement-002` fleet & wear-part spares inputs (untouched):**
  `examples/settlement-002/contribution.json`, `examples/settlement-002/spares-requests.json`,
  `examples/robot-operations-registry.json`, and `robots/pocket-pal/profile.json`.
- **Untouched prior waves:** All files under `examples/settlement-001/*`,
  `examples/settlement-002/*`, `examples/settlement-003/*`, and
  `src/humanoid_robotics/settlement_operations.py` (`fb45a5010c0d...`) remain completely
  untouched.

## CLI commands

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
# 1. Emit the deterministic fleet-relief and deep-space transit unit analysis
PYTHONPATH=src python3 -B -m humanoid_robotics emit-fleet-relief \
  --out examples/settlement-004/fleet-relief-analysis.json --force

# 2. Emit the deterministic 9-site operations-contribution/2 artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-settlement-004 \
  --out examples/settlement-004/operations-contribution.json --force

# 3. Validate against the hub settlement-004 contract (with on-disk source_ref checks)
python3 -B ../habitat-resource-sandbox/settlement_004_contract.py validate-contribution \
  examples/settlement-004/operations-contribution.json \
  --scenario examples/settlement-004/scenario.json \
  --repo-root .

# 4. Phase 4: emit the deterministic CAP-INC simulation impact & OCE fab handoff artifact
PYTHONPATH=src python3 -B -m humanoid_robotics emit-cap-inc-impact \
  --out examples/settlement-004/cap-inc-simulation-impact.json --force
```

Both commands decode inputs strictly (rejecting duplicate keys and non-finite constants),
validate `R0` and `simulation_only` governance boundaries, emit canonical UTF-8 LF JSON
(`indent=2`, `sort_keys=True`), and enforce symlink, symlink-parent, directory, and
unforced-overwrite guards on `--out`.

## Fleet-relief analysis (`examples/settlement-004/fleet-relief-analysis.json`)

Schema: `humanoid-fleet-relief-analysis/1`.

### 1. Two `settlement-003` informational humanoid pinch points

Reading directly from `examples/settlement-003/allocation/site-summary.csv` and
`examples/settlement-003/capability-roadmap.json`, exactly two sites flag
`exceeds_settlement_002_surplus` on humanoid hours (both remain well below gross weekly
humanoid capability, because the `settlement-002` net surplus already subtracted earlier
other-repo `settlement-002` demand):

| Site | Tier | Gross humanoid cap (h/wk) | `settlement-002` other-repo demand (h/wk) | `settlement-002` net robot surplus (h/wk) | Phase 3 allocated humanoid (h/wk) | Excess over net surplus (h/wk) | Gross headroom (h/wk) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `earth-subsurface` | `priority_integrated` | `53.700003` | `29.118285` | `24.581718` | `27.25` | `+2.668282` | `26.450003` |
| `orbital-station` | `comparative_exploration` | `21` | `7.780528` | `13.219472` | `15.5` | `+2.280528` | `5.5` |

### 2. Two transparent `R0` relief options per pinched site

Both options are evaluated with exact `Decimal` arithmetic (`2` kWh/robot-h charging rate
and exact per-site 4-category wear-part formulas from `examples/settlement-002/spares-requests.json`;
part masses remain `null` / `not_assessed`) and **both clear the surplus threshold in
simulation** (`post_relief_net_surplus >= phase3_allocated_humanoid`,
`post_relief_crosscheck_status: "within_settlement_002_surplus"`):

| Site | Relief option (all `R0`, `simulation_only: true`) | Added duty pool (h/wk) | Post-relief net surplus (h/wk) | Post-relief margin vs. allocated (h/wk) | Additional charging load (kWh/wk) | Additional spares fab-bay penalty (h/wk) | Remaining site fab-bay / `WO-ROB-001` headroom (h/wk) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `earth-subsurface` | **Option A:** Schedule / duty-cycle shift (`~+2.67` h/wk exact) | `+2.668282` *(6×0.5h = `3` discrete)* | `27.25` *(`27.581718` discrete)* | `0` *(`+0.331718` discrete)* | `+5.336564` *(or `0` via cross-zone reallocation)* | `+0.129412` *(or `0` via reallocation)* | `29.121638` / `2.691638` |
| `earth-subsurface` | **Option B:** `+1` terrestrial Pocket Pal unit | `+42` | `66.581718` | `+39.331718` | `+84` (`+12` kWh/day) | `+2.037` (`2.184` parts/wk) | `27.21405` / `0.78405` |
| `orbital-station` | **Option A:** Schedule / duty-cycle shift (`~+2.28` h/wk exact) | `+2.280528` *(5×0.5h = `2.5` discrete)* | `15.5` *(`15.719472` discrete)* | `0` *(`+0.219472` discrete)* | `+4.561056` *(or `0` via cross-zone reallocation)* | `+0.088427` *(or `0` via reallocation)* | `25.027298` / `4.347298` |
| `orbital-station` | **Option B:** `+1` anchored microgravity Pocket Pal unit | `+21` | `34.219472` | `+18.719472` | `+42` (`+6` kWh/day) | `+0.814275` (`0.94605` parts/wk) | `24.30145` / `3.62145` |

Trade-study summary:
- **Option A (schedule / duty-cycle shift)** clears both informational pinch points with
  minimal or zero additional charging load (important because both `earth-subsurface` and
  `orbital-station` already carry `settlement-002` shared electrical bus deficits) and
  minimal workshop wear impact, but leaves negligible surplus headroom for future
  `CAP-INC-01..06` roadmap workloads.
- **Option B (`+1` Pocket Pal unit)** clears both pinch points with large positive surplus
  headroom (`+39.331718` h/wk Earth, `+18.719472` h/wk Orbital) capable of absorbing
  future counterfactual `CAP-INC-01..06` tasks once qualified, and its recurring spares
  penalties (`+2.037` / `+0.814275` h/wk) fit inside both full site fab-bay headroom and
  the dedicated `5.25` h/wk `WO-ROB-001` slot — at the explicit cost of `+84` / `+42`
  kWh/wk charging power and full Stage 1–4 / `BG-001..015` hardware qualification.
- Neither relief option is pre-applied to the 8 non-ship capabilities in
  `examples/settlement-004/operations-contribution.json`, keeping the baseline clean for
  Phase 3 baseline vs. counterfactual evaluation.

### 3. Unlocked `deep-space-ship` anchored microgravity humanoid transit unit

With `habitat-resource-sandbox` upgrading `deep-space-ship` to
`comparative_transit_ledger` (5/5 synthetic physical ledgers in
`examples/settlement-004/deep-space-ship-ledgers-v2.json`), `fleet-relief-analysis.json`
documents one anchored microgravity Pocket Pal transit unit at `R0`:

- **Duty pool:** `21` h/wk (`3` h/day × 7, mirroring the 6-op `orbital-station` anchored
  microgravity benchmark; `1:1` mandatory crew supervision = `21` crew-h/wk).
- **Electrical charging:** `42` kWh/wk (`6` kWh/day at `2` kWh/robot-h).
- **Skills (`5`, `S2_human_in_loop`, `R0`):** `eva_microgravity_servicing`,
  `fine_manipulation_bench`, `machine_maintenance`, `manipulation_general`,
  `material_transport`.
- **Zero local ISRU resupply (`tanked_zero_isru_discrete_docking`):** wear-part spares are
  carried in the pre-loaded tanked spares manifest and supplemented by an onboard compact
  additive fabrication bay (`1.2` h/wk = `0.814275` h/wk orbital baseline + `0.385725`
  h/wk zero-ISRU transit contingency between discrete 90–180 day docking windows; part
  masses remain `null` / `not_assessed`), alongside `2.5` h/wk anchored-unit
  self-maintenance.
- **Governance:** `readiness: "R0"`, `simulation_only: true`,
  `physical_operation_authorized: false`, `human_review_required: true`,
  `manufacturing_release: false`, `fabrication_release: false`,
  `eligible_for_fabrication: false`, `physical_flight_ready: false`,
  `habitability_assessed: false`, `sustainability: "not_assessed"`, `BG-001..015`
  UNRESOLVED.

## Operations contribution (`examples/settlement-004/operations-contribution.json`)

Schema: `operations-contribution/2`, `scenario_id: "settlement-004"`,
`repo: "humanoid-robotics"`, `zone_id: "robotics-bay"`.

- **Capabilities (9 total — one per site):**
  - Exact same 8 non-ship site capabilities and honest 5-skill `R0` mapping as
    `settlement-003` (`earth-subsurface` `53.700003`, `earth-underwater` `42`,
    `mars-subsurface` `44.475004`, `moon-subsurface` `41.205003`, `orbital-station` `21`,
    `satellite-platform` `7`, `sky-island` `42`, `earth-surface-rural-florida` `28` h/wk).
  - **`deep-space-ship` unlocked** to `21` h/wk (`declared_assumption`, `readiness: "R0"`,
    `max_safety_class: "S2_human_in_loop"`, 5 microgravity-enabled skills,
    `source_ref: "examples/settlement-004/fleet-relief-analysis.json"`).
- **Tasks (10 total — 8 from `settlement-003` + 2 `deep-space-ship` tasks):**
  - `humanoid-robotics:deep-space-anchored-unit-self-maintenance`: `deep-space-ship`,
    `machine_maintenance`, `S2_human_in_loop`, `2.5` h/wk, `declared_assumption`,
    `source_ref: "examples/settlement-004/fleet-relief-analysis.json"`.
  - `humanoid-robotics:wear-part-spares-fabrication-deep-space-ship`: `deep-space-ship`,
    `additive_fabrication`, `S1_supervised_low_risk`, `1.2` h/wk, `declared_assumption`,
    `source_ref: "examples/settlement-004/fleet-relief-analysis.json"`.
- **Longevity boundary:** `longevity_links: []` with an honest non-empty `longevity_note`
  confirming all 5 lab-bench registry operations remain strictly inert logistics receipts.

## Phase 4 CAP-INC simulation impact & OCE fab handoff

Following the Phase 3 20-repo hub allocation (`habitat-resource-sandbox` commit `6bc04917`),
the three frozen Phase 3 allocation CSVs are vendored byte-exact under
`examples/settlement-004/allocation/`, and `emit-cap-inc-impact`
(`src/humanoid_robotics/cap_inc_impact.py`) emits
`examples/settlement-004/cap-inc-simulation-impact.json`
(`humanoid-cap-inc-simulation-impact/1`) quantifying the counterfactual lift across
`baseline_r0` (`44.0568%` auto, `117.5 / 300.38001` humanoid h/wk),
`post_cap_inc_same_fleet` (`69.7274%` auto, `+233.88001` crew h/wk freed, `283.88001 / 300.38001`
humanoid h/wk, all 6 crewed enclosed habitats saturated), and
`post_cap_inc_with_fleet_relief` (`80.8126%` auto, `+334.875` crew h/wk freed,
`420.875 / 594.38001` humanoid h/wk, isolating `orbital-station`'s `10.3125` h/wk residual
`<= S2` overflow above the `164.5` h/wk `S3` floor), together with the synthetic `R0`
`~1.11` weeks equivalent (`373 / 334.875 = 1.113848` wk) OCE fab-bay payback bookkeeping.
See [settlement-004 CAP-INC simulation impact & OCE fab handoff](settlement-004-cap-inc-impact.md).

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-004/scenario.json` (vendored hub scenario) | `12094` | `a6294aebab8d506ac3039c3cfb3256060952581cf8ce54d9908264246b12846b` |
| `src/humanoid_robotics/settlement_004_contract.py` (vendored hub contract) | `47100` | `79caca0e4e5c874382bf08ba822a8ce6b73cd934e2cd99ef1244705afa416a47` |
| `examples/settlement-004/fleet-relief-analysis.json` | `27796` | `fb7c85e9f906e94247d39d94aa9dc43efa4baf068e39b3d8821ec1f7dc0c0f89` |
| `examples/settlement-004/operations-contribution.json` | `16473` | `c243654677ad27f87a828e32302cdc852876332722f772db21de208bae757629` |
| `examples/settlement-004/allocation/counterfactual-cap-inc.csv` (vendored Phase 3, hub `6bc04917`) | `6279` | `dda2488f7ee05d3e9878482934e469fc5c8245400f486cda65e166008ebf0776` |
| `examples/settlement-004/allocation/humanoid-gaps.csv` (vendored Phase 3, hub `6bc04917`) | `3226` | `defe90eb3ca043705a3e7e70615d07c49797d7683213d4c200d59b37da5a3624` |
| `examples/settlement-004/allocation/site-summary.csv` (vendored Phase 3, hub `6bc04917`) | `1432` | `14bfa63719dc28f845a0505269a60aeffb91675e274f39c168cc789db6f5aac2` |
| `examples/settlement-004/cap-inc-simulation-impact.json` | `68236` | `605a1b909733c90e34646ac5174e24ea4bd9b415b48ee46679afa559065a28c8` |
