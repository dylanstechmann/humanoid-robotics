# Settlement-004 Humanoid CAP-INC Simulation Impact & OCE Fab Handoff

> **Provenance & scope:** Personal hobby and learning project; AI-assisted, agent-run
> analysis pending owner review. All counterfactual scenarios, weekly task hours,
> fleet-relief pools, capability lifts, OCE fabrication-bay handoff schedules, and
> simulated payback ratios are synthetic and illustrative. Every scenario and increment
> stays strictly at `readiness: "R0"` (Pocket Pal `digital_concept`, `checked_poses == 0`),
> `simulation_only: true`, `counterfactual_simulation_only: true`,
> `physical_operation_authorized: false`, `sterile_fluid_path: false`,
> `manufacturing_release: false`, `fabrication_release: false`,
> `eligible_for_fabrication: false`, `human_review_required: true`,
> `physical_flight_ready: false`, `habitability_assessed: false`,
> `sustainability: "not_assessed"`, and `BG-001..015` `UNRESOLVED`. No physical robot,
> flight, fabrication, clinical, wet-lab, sterile, agronomic, habitation, life-support,
> or construction readiness is claimed.

This document records the Phase 4 `settlement-004` simulation impact and OCE fabrication
handoff artifact emitted by `src/humanoid_robotics/cap_inc_impact.py`
(`emit-cap-inc-impact`, schema `humanoid-cap-inc-simulation-impact/1`) as
`examples/settlement-004/cap-inc-simulation-impact.json`.

## Upstream inputs and credits

- **Phase 3 `settlement-004` portfolio allocation (`habitat-resource-sandbox`, commit `6bc04917`):**
  vendored byte-exact into `examples/settlement-004/allocation/`:
  - `examples/settlement-004/allocation/counterfactual-cap-inc.csv` (`6279` B, SHA-256 `dda2488f...`)
  - `examples/settlement-004/allocation/humanoid-gaps.csv` (`3226` B, SHA-256 `defe90eb...`)
  - `examples/settlement-004/allocation/site-summary.csv` (`1432` B, SHA-256 `14bfa637...`)
- **Cross-referenced frozen artifacts (`humanoid-robotics`, untouched):**
  - `examples/settlement-003/capability-roadmap.json` (`373` h one-time OCE fab-bay build
    across `CAP-INC-01..06` on 7 roadmap sites; `57` h/site × 6 enclosed habitats + `31` h
    on `earth-surface-rural-florida`)
  - `examples/settlement-004/fleet-relief-analysis.json` (Option B `+1` Pocket Pal unit
    trade study on `earth-subsurface` and `orbital-station`, plus anchored `deep-space-ship`
    `21` h/wk unit)
  - `examples/settlement-004/operations-contribution.json`,
    `examples/settlement-004/scenario.json`, and `robots/pocket-pal/profile.json`
- **Fabrication-bay schedule reference (`open-construction-equipment`, read-only):**
  weekly `fabrication_bay` capacity envelopes (`35` h/wk Earth terrestrial, `42` h/wk Moon,
  `40.25` h/wk Mars, `29.75` h/wk compact indoor, `14` h/wk `deep-space-ship` onboard
  compact bay; `BAY-FAB-01` `17.5` h/wk; `WO-ROB-001` `5.25` h/wk). OCE files remain
  untouched.

## CLI command

Run from the repository root (`humanoid-robotics/`) with Python 3.11 or later:

```sh
PYTHONPATH=src python3 -B -m humanoid_robotics emit-cap-inc-impact \
  --out examples/settlement-004/cap-inc-simulation-impact.json --force
```

`emit-cap-inc-impact` parses and cross-validates all three vendored Phase 3 CSVs against
`scenario.json`, `capability-roadmap.json`, `fleet-relief-analysis.json`,
`operations-contribution.json`, and `robots/pocket-pal/profile.json`; enforces row-level
`Decimal` conservation, cross-scenario monotonicity, `site-summary.csv` parity, and `R0`
governance boundaries via `validate_cap_inc_simulation_impact`; writes canonical UTF-8 LF
JSON via `Decimal` / `fmt_decimal` / `canonical_json`; and enforces symlink and unforced
overwrite guards on `--out`.

## Portfolio counterfactual lift (`baseline_r0` → `same_fleet` → `with_fleet_relief`)

Across all 9 sites (`911.079854` h/wk total weekly demand, `164.5` h/wk irreducible
`S3_crew_judgement_only` floor, `345.1875` h/wk unique `<= S2_human_in_loop` baseline
crew ceiling):

| Scenario (all `R0`, `counterfactual_simulation_only: true`) | Automated (h/wk) | Crew (h/wk) | Auto % (Lift vs. Base) | Humanoid Alloc / Cap (h/wk) | Crew Freed vs. Base (h/wk) | Residual `<= S2` Above `164.5` `S3` Floor (h/wk) | Saturated Sites | Unique Longevity Auto % (Crew h/wk) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_r0` | `401.392354` | `509.6875` | `44.0568%` (`+0.0000` pp) | `117.5 / 300.38001` (`39.12%`) | `0` | `345.1875` | `0` | `40.8533%` (`268.1875`) |
| `post_cap_inc_same_fleet` | `635.272364` | `275.80749` | `69.7274%` (`+25.6706` pp) | `283.88001 / 300.38001` (`94.51%`) | `+233.88001` | `111.30749` | `6` | `63.8338%` (`163.987497`) |
| `post_cap_inc_with_fleet_relief` | `736.267354` | `174.8125` | `80.8126%` (`+36.7558` pp) | `420.875 / 594.38001` (`70.81%`) | `+334.875` | `10.3125` | `1` | `72.8044%` (`123.3125`) |

## Per-site counterfactual comparison, saturation & `orbital-station` overflow

| Site | Demand (h/wk) | `S3` Floor (h/wk) | `baseline_r0` Auto % (`Hum Alloc/Cap`) | `post_cap_inc_same_fleet` Auto % (`Hum Alloc/Cap`, Sat?) | `post_cap_inc_with_fleet_relief` Auto % (`Hum Alloc/Cap`, Sat?) | Crew Freed Same / Relief (h/wk) | Residual `<= S2` After Relief (h/wk) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `earth-subsurface` | `157.893568` | `23.5` | `42.4454%` (`26.25/53.700003`) | `74.0806%` (`53.700003/53.700003`, **SAT**) | `85.1166%` (`76.375/95.700003`, ok) | `49.950003` / `67.375` | `0` |
| `moon-subsurface` | `121.869427` | `22.5` | `35.9458%` (`12.5/41.205003`) | `63.8076%` (`41.205003/41.205003`, **SAT**) | `81.5376%` (`62.8125/83.205003`, ok) | `33.955003` / `55.5625` | `0` |
| `mars-subsurface` | `125.682048` | `23` | `37.4911%` (`12.5/44.475004`) | `67.1095%` (`44.475004/44.475004`, **SAT**) | `81.6999%` (`62.8125/86.475004`, ok) | `37.225004` / `55.5625` | `0` |
| `earth-underwater` | `112.1337` | `22.5` | `38.4106%` (`15.5/42`) | `69.4004%` (`42/42`, **SAT**) | `79.9347%` (`56.8125/84`, ok) | `34.75` / `46.5625` | `0` |
| `orbital-station` | `109.196775` | `22.5` | `40.8751%` (`15.5/21`) | `50.7197%` (`21/21`, **SAT**) | `69.951%` (`42/42`, **SAT**) | `10.75` / `31.75` | **`10.3125`** |
| `satellite-platform` | `4` | `0` | `100%` (`4/7`) | `100%` (`4/7`, ok) | `100%` (`4/7`, ok) | `0` / `0` | `0` |
| `sky-island` | `124.514718` | `23.5` | `44.5347%` (`18.5/42`) | `72.443%` (`42/42`, **SAT**) | `81.1267%` (`58.8125/84`, ok) | `34.75` / `45.5625` | `0` |
| `earth-surface-rural-florida` | `87.769618` | `10.5` | `68.0983%` (`5.25/28`) | `88.0369%` (`17.5/28`, ok) | `88.0369%` (`34.75/70`, ok) | `17.5` / `17.5` | `0` |
| `deep-space-ship` | `68.02` | `16.5` | `53.6901%` (`7.5/21`) | `75.7424%` (`18/21`, ok) | `75.7424%` (`22.5/42`, ok) | `15` / `15` | `0` |
| **Portfolio Total** | **`911.079854`** | **`164.5`** | **`44.0568%` (`117.5/300.38001`)** | **`69.7274%` (`283.88001/300.38001`, 6 SAT)** | **`80.8126%` (`420.875/594.38001`, 1 SAT)** | **`233.88001` / `334.875`** | **`10.3125`** |

### Key bottlenecks exposed

1. **Same-fleet saturation on all 6 crewed enclosed habitats:**
   Unlocking `CAP-INC-01..06` without fleet expansion saturates all 6 crewed enclosed
   habitats (`earth-subsurface`, `moon-subsurface`, `mars-subsurface`, `earth-underwater`,
   `orbital-station`, `sky-island`) at `100%` humanoid utilization (`283.88001 / 300.38001`
   h/wk portfolio-wide; the remaining `16.5` h/wk sits stranded on `satellite-platform` `3`,
   `earth-surface-rural-florida` `10.5`, and `deep-space-ship` `3`). That leaves `111.30749`
   h/wk of `<= S2` work still stuck on crew (`67.7545%` capture of the `345.1875` h/wk
   `<= S2` ceiling).
2. **`orbital-station` `10.3125` h/wk residual `<= S2` overflow above the `164.5` h/wk `S3` floor:**
   Adding `+1` Pocket Pal unit (`+42` h/wk gravity / `+21` h/wk microgravity; `+294` h/wk
   portfolio-wide to `594.38001` h/wk) frees an additional `+100.99499` crew h/wk (reaching
   `+334.875` h/wk = `97.0125%` of the `<= S2` ceiling) and brings **8 of 9 sites** down to
   their exact irreducible `S3_crew_judgement_only` floor. **Only `orbital-station` remains
   saturated** (`42 / 42` h/wk), holding the entire **`10.3125` h/wk** portfolio residual
   `<= S2` overflow (`32.8125` crew h/wk vs. `22.5` h/wk `S3` floor = `4.8125` h/wk
   longevity-linked + `5.5` h/wk non-longevity). Clearing it in simulation would require a
   3rd anchored microgravity unit (`+21` h/wk, `+42` kWh/wk) or `+10.3125` h/wk duty-cycle
   extension, constrained by `orbital-station`'s `settlement-002` shared electrical bus
   deficit (`104` vs. `318.036569` kWh/day) and rack mass/volume envelope.

## Skill-gap evolution (`settlement-003` → `settlement-004`)

Unlocking `deep-space-ship` (`comparative_transit_ledger`) adds `+15` h/wk of unique `<= S2`
crew demand across 4 transit tasks (`330.1875` → **`345.1875` h/wk** unique ceiling), while
the 6 ranked `humanoid-gaps.csv` rows sum to **`392.1875` h/wk** non-disjoint (with `47` h/wk
multi-skill overlap across 3 tasks: `24` h/wk `organoid-oxygen-lab:perfusion-oxygen-boundary-setup`,
`21` h/wk `organoid-phenotyping:culture-media-exchange`, and `2` h/wk
`rural-florida-agriculture:deep-space-capillary-hydroponics-irrigation-maintenance`):

| Rank | Increment | Target skill | `s003` gap (h/wk) | `s004` gap (h/wk) | Delta (`deep-space-ship`) | `s004` Sites (Tasks / Longevity) | Roadmap fab h/site | `s003` 7-site fab total (h) |
| ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | `CAP-INC-01` | `instrument_operation` | `152.1875` | `156.1875` | `+4` | `8` (`9` / `5`) | `14` | `98` |
| 2 | `CAP-INC-02` | `liquid_handling` | `81` | `89` | `+8` | `7` (`5` / `2`) | `14` | `84` |
| 3 | `CAP-INC-03` | `planting_harvesting` | `58` | `61` | `+3` | `8` (`5` / `0`) | `10` | `70` |
| 4 | `CAP-INC-04` | `data_review_evidence` | `35` | `35` | `0` | `6` (`2` / `2`) | `0` *(software)* | `0` |
| 5 | `CAP-INC-05` | `irrigation_maintenance` | `28` | `30` | `+2` | `8` (`5` / `0`) | `7` | `49` |
| 6 | `CAP-INC-06` | `sterile_technique` | `21` | `21` | `0` | `6` (`1` / `1`) | `12` | `72` |

## Simulated payback ratio & non-authorizing OCE fab handoff

Cross-referencing `examples/settlement-003/capability-roadmap.json`'s **`373` h** one-time
OCE fabrication-bay initial build (`185` h `additive_fabrication`, `188` h `machining_welding`,
`0` h `software_only`; `57` h × 6 enclosed sites + `31` h `earth-surface-rural-florida`):

- **Portfolio with fleet relief (`post_cap_inc_with_fleet_relief`):**
  `373` one-time OCE fab-bay hours ÷ `334.875` crew h/wk freed = **`1.113848` weeks
  equivalent (`~1.11` weeks)** once fabricated and verified.
- **Portfolio at same fleet (`post_cap_inc_same_fleet`):**
  `373` ÷ `233.88001` = **`1.594835` weeks equivalent (`~1.59` weeks)**.
- **Optional 8-site extended reference (adding `45` h for `deep-space-ship`'s 4 applicable
  increments `CAP-INC-01/02/03/05` = `418` h total):**
  `418` ÷ `334.875` = **`1.248227` weeks equivalent**.
- **Single-habitat ratios (comparative alternative sites evaluated individually):**
  `0.846011` wk (`earth-subsurface`: `57 / 67.375`), `1.025872` wk (`moon-subsurface` and
  `mars-subsurface`: `57 / 55.5625`), `1.224161` wk (`earth-underwater`: `57 / 46.5625`),
  `1.251029` wk (`sky-island`: `57 / 45.5625`), `1.771429` wk (`earth-surface-rural-florida`:
  `31 / 17.5`), `1.795276` wk (`orbital-station`: `57 / 31.75`), and `3` wk optional kit
  reference (`deep-space-ship`: `45 / 15`).

### Mandatory synthetic `R0` bookkeeping caveats

1. **Strictly synthetic `R0` bookkeeping:** `~1.11` weeks equivalent measures modeled workshop
   build hours divided by modeled weekly crew hours freed **only after** hardware is fabricated,
   integrated, and verified.
2. **Excludes unmodeled `R1`–`R5` qualification & testing:** whole-body reach/contact
   simulation (`checked_poses == 0`), benchtop force/leak/E-stop qualification, reliability
   growth, and human-authority sign-off on `BG-001..015` (all `UNRESOLVED`).
3. **Excludes hardware, feedstock, tooling & consumable mass:** `part_mass_kg` and
   `consumable_mass_kg` remain `null` (`not_assessed`), never imputed.
4. **Excludes fleet-relief power & recurring spares overhead:** `post_cap_inc_with_fleet_relief`
   adds `+294` h/wk of humanoid fleet capacity across 8 active sites, carrying matching
   shared-bus charging loads (see `examples/settlement-004/fleet-relief-analysis.json`) and
   recurring wear-part spares beyond the one-time `373` h end-effector build.
5. **Non-authorizing OCE fab handoff:** `fabrication_release: false`,
   `eligible_for_fabrication: false`, `manufacturing_release: false`, `sterile_fluid_path: false`.
   All 9 sites stay well inside OCE's weekly `fabrication_bay` capacity in `settlement-004`
   (`53.892354` h/wk allocated total; `19.98`–`35.19` h/wk remaining headroom on the 7 roadmap
   sites, `11.98` h/wk remaining on `deep-space-ship`'s `14` h/wk onboard compact bay).

## Pinned SHA-256 digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `examples/settlement-004/allocation/counterfactual-cap-inc.csv` (vendored Phase 3, hub `6bc04917`) | `6279` | `dda2488f7ee05d3e9878482934e469fc5c8245400f486cda65e166008ebf0776` |
| `examples/settlement-004/allocation/humanoid-gaps.csv` (vendored Phase 3, hub `6bc04917`) | `3226` | `defe90eb3ca043705a3e7e70615d07c49797d7683213d4c200d59b37da5a3624` |
| `examples/settlement-004/allocation/site-summary.csv` (vendored Phase 3, hub `6bc04917`) | `1432` | `14bfa63719dc28f845a0505269a60aeffb91675e274f39c168cc789db6f5aac2` |
| `examples/settlement-004/cap-inc-simulation-impact.json` | `68236` | `605a1b909733c90e34646ac5174e24ea4bd9b415b48ee46679afa559065a28c8` |
| `examples/settlement-003/capability-roadmap.json` (frozen cross-reference, untouched) | `51697` | `ab1434ba09064fe0dbc0df20cedf1034f9dba9afd232d2c0e269aa2d592ebae4` |
| `examples/settlement-004/fleet-relief-analysis.json` (frozen Phase 2, untouched) | `27796` | `fb7c85e9f906e94247d39d94aa9dc43efa4baf068e39b3d8821ec1f7dc0c0f89` |
| `examples/settlement-004/operations-contribution.json` (frozen Phase 2, untouched) | `16473` | `c243654677ad27f87a828e32302cdc852876332722f772db21de208bae757629` |
| `examples/settlement-004/scenario.json` (frozen Phase 2, untouched) | `12094` | `a6294aebab8d506ac3039c3cfb3256060952581cf8ce54d9908264246b12846b` |
