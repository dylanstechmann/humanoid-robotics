# Anthro-01 Multi-Task RL & Embodied Skills Roadmap (Milestones 21-37)

> **Scope & Safety Notice:** This repository is a personal hobby and learning
> project developed with AI assistance. All simulation benchmarks, neural
> policies, and task environments described below are strictly simulation-only
> (`simulation_only: true`, `physical_operation_authorized: false`,
> `manufacturing_release: false`) with all physical hardware build gates
> (`BG-001..015`) remaining `UNRESOLVED`. No simulation policy or harness in
> this roadmap authorizes physical robot operation.

## Purpose & Design Choices

Milestone 20 establishes the locomotion v2 baseline, zero-reset
walk-to-workbench loco-manipulation, non-biological physical covering overlays
(`none`, `printed_polymer`, `printed_metal`, `elastomer_rubber`) across Earth
(`1.000 g`), Mars (`0.378 g`), and Moon (`0.165 g`), and the GPU-accelerated
`mujoco_warp 4.1.0` (`AnthroMJWarpVecEnv`) + `F0`-weighted DAgger/PPO training
engine.

This roadmap organizes the follow-on embodied RL task suite (Milestones 21-23)
for future Colab GPU training campaigns and eventual showcase playback inside
`living-settlement-sim`, reflecting two explicit owner design decisions:

1. **Printable / modular materials only (wood workflow removed):** All
   construction and assembly tasks use printable and modular materials
   (printed polymer/plastic, compliant elastomer/rubber, and CNC/printed metal)
   rather than tree felling, lumber sawing, or wooden carpentry.
2. **Biological skin deferred:** Physical covering evaluations focus on
   non-biological polymer, metal, and elastomer overlays; `bioprinted_skin`
   physical dynamics remain deferred pending progress in
   `bioprinting-workbench`.

---

## Milestone 21: Physical-First Sports Pilots & Safety Harness Rig -- Completed (Simulation Only)

> **Status (2026-12-13, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (`6/6`
> `SafetyHarnessRig`, `8/8` floating-base `soccer_goalie` QP, `7/7`
> floating-base `tennis_rally` QP including a `3`-ball zero-reset `11.6 s`
> rally, `17` MuJoCo Studio presets with `<= 1e-12` `SimHistory` scrub/resume
> parity, `24` CI test modules, and 4-CPU `OPENBLAS_CORETYPE` SHA-256
> determinism). Colab GPU RL campaigns (`3.92 CU` total spend, `0` active
> sessions) produced two promoted zero-QP neural policies verified locally on
> float64 CPU: `robots/anthro-01/policies/trained_stand_balance_multigrav_colab.json`
> (`12/12` Earth/Mars/Moon x `4` coverings + `6/6` `55-60 N` pushes + `10.0 s`
> survival on all 3 gravities, `8.15e-6` parity) and
> `robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json` (`10/10`
> saves = `5/5` canonical + `5/5` unseen randomized shots, `0.0 N` tether, `0`
> non-rubber floor contacts, `3.13e-6` parity). Honest boundaries: `14`-round
> feedforward `bipedal_step` DAgger reached `6.89 s` survival but still
> collapsed before `7.2 s` (NOT promoted); neural `tennis_rally` distillation
> remains follow-up work; all safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

**Goal:** Build the highest-priority physical-experimentation candidates first
(`soccer_goalie` and `tennis_rally`) around a shared, reusable
`SafetyHarnessRig` so safety constraints are baked into the reward, physics,
and telemetry from day one.

### Shared Safety Rig (`tools/anthro/safety_harness_rig.py`)

| Safety Feature | Simulation Implementation | Target Guardrail |
| :--- | :--- | :--- |
| Overhead fall-arrest tether | Damped overhead gantry `tendon` / shock-absorbing wire attached to dorsal `torso` harness anchor (`solref="0.03 1.0"`, deadband slack zone for normal play) | Arrests falls before pelvis height drops below `0.60 m`; logs peak tether impulse |
| Forearm racket anchor (`tennis_rally`) | Compliant cuff attached to `radius_r` + `weld` constraint locking racket handle to right palm/forearm frame | Zero unplanned racket release under high-speed swing acceleration |
| Court surface protection | `elastomer_rubber` non-marking sole overlay (`geom_priority=1`, `friction=1.25`, `solref=(0.021, 1.2)`) + live tangential shear/slip monitor | Bounded court tangential shear impulse and zero hard-edge scuff contacts |
| Emergency stop & energy cap | Actuator torque/velocity envelope + soft power limiter on hip/shoulder drives | Zero NaN/Inf states; bounded peak joint velocities during dives or swings |

### Tasks

1. **`soccer_goalie` (Goalie Lateral Shuffle & Block/Catch):**
   - **Physics:** `dt = 0.002 s` (`frame_skip = 5`), regulation mass `0.43 kg`,
     radius `0.11 m` soccer ball launched along randomized 3D goal-mouth
     trajectories (`6-14 m/s`, ground rollers to mid-height shots).
   - **Skills:** Ready crouch, rapid lateral shuffle along the goal line while
     preserving bilateral stance width, bimanual parry/catch with compliant
     wrist damping, and harness-arrested recovery on extreme lateral dives.
   - **Metrics:** Shot block/catch rate, post-save upright recovery rate, peak
     tether load, court scuff/slip score (`0` non-rubber floor contacts).

2. **`tennis_rally` (Novice/Intermediate Ball-Feed Rally):**
   - **Physics:** `dt = 0.001 s` (higher substep rate to prevent fast ball
     tunneling through the racket stringbed), `0.058 kg` tennis ball
     (`r = 0.0335 m`, restitution `e ~= 0.75` calibrated via contact `solref`),
     `0.30 kg` composite racket anchored to right hand + `radius_r` cuff.
   - **Skills:** Split-step timing, footwork adjustment to bounce landing zone,
     forehand and backhand groundstroke swing returning novice/intermediate
     feeds (`10-18 m/s`) back over a regulation `0.914 m` net into the
     opponent court box.
   - **Metrics:** In-bounds rally return rate, consecutive rally length, racket
     cuff load margin, zero floor scrape by racket frame, upright balance
     retention.

---

## Milestone 22: Kitchen & Laundry Domestic Suite -- Completed (Simulation Only)

> **Status (2026-12-14, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` and `mujoco_warp`
> `4.1.0` (`6/6` floating-base `fruit_juicing` QP, `6/6` floating-base
> `pancake_cooking` QP including plate flip and two-sided griddle cook with `0`
> hot-zone contacts, `6/6` floating-base `laundry_handling` QP across Tier 1
> hinged garment AND Tier 2 genuine `6x6 <flexcomp>` deformable cloth with
> `36/36` vertices deposited into `laundry_basket` and `mujoco_warp`
> `max_nacon = 108 < 450`, `max_nefc = 284 < 2200`, `overflow_bits = 0`, `20`
> MuJoCo Studio presets with `<= 1e-12` `SimHistory` scrub/resume parity, `25`
> CI test modules, and 4-CPU `OPENBLAS_CORETYPE` SHA-256 bit-identical
> determinism across all four tracks/tiers). Colab GPU RL campaigns
> (`rl/domestic_env.py`, `rl/distill_domestic_policy.py`, `7.88 CU` total spend
> across A100/L4, `0` active sessions) unlocked the first zero-QP floating-base
> domestic manipulation passes (`pancake_cooking`: `3/3` upright with `0.0 N`
> tether and `0` hot contacts across Rounds 6-12, `1/3` full pass on `+35 N`
> nudge flip-to-plate at `-1.0000`; `laundry_handling`: `1/2` full pass on Tier
> 1 nominal with `100%` basket deposit and `0.0 N` tether; `fruit_juicing`:
> `0/3` pass, fruit loaded on perturbed trial). Honest boundaries: none reached
> our strict `100%` multi-trial float64 + `< 1e-5` parity promotion bar, so
> zero domestic neural policies were promoted into `robots/anthro-01/policies/`
> (decoupled lower/upper-body or recurrent/PPO architectures remain follow-up
> work); all safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

**Goal:** Expand dexterous whole-body manipulation from rigid vials/totes into
force-sensitive kitchen preparation and deformable fabric handling.

| Task | Physics & Asset Strategy | Core Loco-Manipulation Skills | Key Verification Gates |
| :--- | :--- | :--- | :--- |
| **`fruit_juicing`** | Whole citrus/fruit proxy with force-threshold crush core + hinged manual press/juicer lever (`0.25-0.45 m` stroke) on workbench | Bimanual stabilization of juicer base, fruit placement in press cup, controlled downward forearm/trunk force application, cup pouring | Zero workbench/base tip-over, target juice-yield force integral achieved, zero finger-pinch penetration |
| **`pancake_cooking`** | Static griddle/skillet with thermal-timer state machine, ladle + batter disc proxy, thin beveled spatula (`mass = 0.12 kg`) | Ladle dip & pour onto griddle target zone, low-clearance spatula slide under cooked pancake disc, wrist pronation/supination flip onto plate | Batter centered inside skillet, flip inversion (`cos(theta) < -0.95`) without floor drop, zero hot-zone hand contact |
| **`laundry_handling`** | Two-tier progression: **Tier 1** hinged 4-panel rigid garment proxy for fast MJWarp PPO curriculum; **Tier 2** MuJoCo 4.1.0 `6x6` `<flexcomp>` cloth sheet with explicit MJWarp capacities (`nconmax >= 350`, `njmax >= 1800`) | Bimanual edge pinch grasp, lift-and-shake unfold, two-fold tabletop tuck, and transfer into laundry basket | Zero MJWarp contact/constraint overflow (`overflow_bits == 0`), fold aspect ratio convergence, garment fully inside basket |

---

## Milestone 23: Printable-Material Modular Assembly & Optional Sapling Planting -- Completed (Simulation Only)

> **Status (2026-12-14, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` and `mujoco_warp`
> `4.1.0` (`8/8 + MJWarp` floating-base `modular_plastic_assembly` QP across
> Earth `1.000 g` nominal/heavy `1.80 kg`/perturbed+`30 N` nudge/4-step
> zero-reset `walk_to_jig`, Mars `0.378 g` `printed_polymer`, Moon `0.165 g`
> `elastomer_rubber`, `2/2` fail-closed, and `mujoco_warp` `max_nacon=48 < 256`,
> `max_nefc=193 < 1200`, `overflow_bits=0`, strictly `WOOD_USED=False`; `6/6`
> floating-base non-destructive `sapling_planting` QP across Earth
> nominal/perturbed+wet/mid-tamp `+30 N` nudge, Mars `0.378 g`, and `2/2`
> fail-closed with `WOOD_CUTTING_USED=False`, knee-flexion crouch `12.3-13.5 mm`,
> and bilateral soil-collar tamping; `22` MuJoCo Studio presets with `<= 1e-12`
> `SimHistory` scrub/resume parity; `26` CI test modules; and 4-CPU
> `OPENBLAS_CORETYPE` SHA-256 bit-identical determinism for both tracks).
> Colab **NVIDIA L4** GPU campaigns (`rl/decoupled_actor.py`, `rl/assembly_env.py`,
> `rl/distill_assembly_policy.py`, `7.89 CU` total spend across Campaigns 5A-5D,
> `0` active sessions) validated the block-diagonal `DecoupledAnthroMLP`
> (`290` Leg+Trunk / `126` Arm+Hand, `max_offdiag=0.0`, `9.24e-7-6.31e-6`
> parity at `192+192`), doubling `pancake_cooking` to `2/3` full local float64
> passes (`3/3` upright `0.0 N` tether across Rounds 4-12, `2.56e-6` parity),
> achieving `3/3` upright `0.0 N` tether across Rounds 4-11 and `+30 N` nudge
> (`3.28 mm` XY, `1.76e-6` parity) / nominal (`3.12 mm` XY) zero-QP passes on
> `modular_plastic_assembly`, `1/2` pass on `laundry_handling` (`2.78e-6`
> parity), and `401k`-step `mujoco_warp` GPU PPO (`12,312 phys/s`,
> `overflow_bits=0`) on `bipedal_step`. Honest boundaries: none reached our
> strict `100%` multi-trial float64 + `< 1e-5` parity promotion bar, so **zero**
> candidates were promoted into `robots/anthro-01/policies/` (recurrent or
> history-window decoupled actors remain follow-up work for `10-18 s` stateful
> manipulation); all safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

**Goal:** Train whole-body loco-manipulation for modular habitat construction
using printable/reusable materials (plastic/polymer panels, elastomer gaskets,
and metal brackets -- zero wood, tree felling, or lumber sawing), plus an
optional low-force biological stewardship task (sapling planting).

1. **`modular_plastic_assembly` (Printable Snap-Fit / Bolted Shelter Modules):**
   - **Materials:** Interlocking 3D-printed polymer wall/frame struts
     (`0.8-2.0 kg`), compliant elastomer corner gaskets, and printed-metal
     alignment pins/brackets.
   - **Workflow:** Walk from staging rack to assembly jig -> bimanual panel
     pick & carry -> precision slot alignment (`<= 8 mm` XY tolerance) ->
     controlled snap-fit insertion or captive-pin seating -> repeat across
     Earth (`1.000 g`), Mars (`0.378 g`), and Moon (`0.165 g`) gravity regimes.
   - **Verification:** Multi-panel structural alignment tolerance, zero panel
     drop, bilateral upright balance throughout heavy carry, and Mars/Moon
     gravity-scaled success rate.

2. **`sapling_planting` (Optional Low-Force Environmental Stewardship Task):**
   - **Scope:** Strictly non-destructive planting (zero tree cutting/sawing):
     carry potted nursery sapling container to prepared soil planter box, tilt
     and seat rootball upright into cavity, and perform gentle bilateral
     surface tamping.
   - **Verification:** Upright stem alignment (`cos(tilt) >= 0.96`), bounded
     rootball contact force (no crush), clean upright recovery from kneeling or
     deep-squat posture.

---

## Cross-Repo Showcase Integration Pulse (Phase 5 -- Separate Sync)

During active feature waves inside `humanoid-robotics`, single-repo spoke
isolation keeps all code, policy, and test changes strictly inside this
repository. Once Milestone 21-23 neural policies pass independent float64 CPU
verification:

1. Export compact `(qpos + prop_pose)` showcase motion clips preserving the
   downstream `living-settlement-sim` `motion-clips.json <= 250 KiB` bundle
   budget -- **Completed in Milestone 24** (`robots/anthro-01/showcase/motion-clips.json`,
   `167,633` bytes / `163.70 KiB <= 250 KiB`, `9/9` verified floating-base
   clips including `3` promoted zero-QP neural policies: `soccer_goalie_save`,
   `laundry_handling_gru`, and `modular_plastic_assembly_gru`, plus `6` QP
   reference clips; max quantization error `3.47e-5` rad/m, pure-stdlib
   validated via `tools/anthro/export_showcase_clips.py validate`).
2. Run a dedicated Integration Pulse against `living-settlement-sim` to preview
   the verified `soccer_goalie` and `tennis_rally` clips on the existing Sports
   Court (`project/scripts/world_builder.gd`) and the domestic / printable
   assembly clips inside the Earth, Mars, and Moon habitat scenes, keeping
   `simulation_only: true` badges visible in all UI overlays.

---

## Milestone 24: Recurrent Decoupled GRU RL & Compact Showcase Motion Clips -- Completed (Simulation Only)

> **Status (2026-12-15, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (`rl/recurrent_actor.py`
> `DecoupledAnthroGRU`, schema `humanoid-robotics/anthro-recurrent-policy/1`,
> `tools/anthro/export_showcase_clips.py`, `robots/anthro-01/showcase/motion-clips.json`
> `163.70 KiB <= 250 KiB` with `9/9` passing floating-base clips, and `27` CI
> unit test modules). Colab **NVIDIA L4** GPU campaigns (about `5.5 CU`
> estimated from L4 runtime across Campaigns 6A and 6B; balance delta `6.21 CU`
> from `2,438.40` to `2,432.19 CU`, possibly including a concurrent foreign
> session) validated the Residual-Skip `DecoupledAnthroGRU` (`192+192`,
> `y = head(e_t + g_t)`) and promoted the repository's **first two `100%`-passing
> zero-QP floating-base 416-muscle manipulation policies** verified locally on
> float64 CPU:
> `robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`
> (`3/3` canonical pass: `5.093 mm` nominal, `4.619 mm` `+30 N` nudge, `4.085 mm` `1.8 kg`
> heavy, `0.0 N` tether, `2.712e-6` 16-step parity; held-out report-only `4/12`,
> `12/12` upright `0.0 N` tether) and
> `robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`
> (`2/2` canonical pass: `100%` basket deposit on both nominal and perturbed, `0.0296` /
> `0.3216` fold ratio, `0.0 N` tether, `2.146e-6` 16-step parity; held-out
> report-only `1/12`, `6/12` upright `0.0 N` tether). Honest
> boundaries: `pancake_cooking` (`3/3` upright, `1/3` pass) and `bipedal_step`
> (`4.953 s` Colab / `4.817 s` local, `3/3` collapsed before `7.2 s`) were NOT
> promoted; all safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 25: Studio Zero-QP Neural Playback, Unseen Held-Out Gate & Full-Cycle 7.2 s Neural Bipedal Walk -- Completed (Simulation Only)

> **Status (2026-12-15, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0`
> (`rl/heldout_eval.py`, `tools/anthro/promote_recurrent_policy.py`,
> `rl/neural_obs.py`, `tools/anthro/studio/neural_task_controller.py`, `25`
> MuJoCo Studio presets including `3` zero-QP recurrent GRU presets with
> `0.000e+00` `SimHistory` scrub/resume parity, `10/10` showcase clips in
> `robots/anthro-01/showcase/motion-clips.json` at `179.45 KiB <= 250 KiB`, and
> `28` CI unit test modules). Colab **NVIDIA L4** GPU campaigns (`12.11 CU`
> account balance delta from `2,426.78` to `2,414.67 CU`, `12.30 CU`
> runtime-estimated across Campaigns 7A, 7B, 7C probe, and 7C-v2; `0` active
> sessions verified) added transition-weighted BPTT, rescue-handoff DAgger,
> round-selection held-out checks (`seed+5000`), and anchor-preserving episode
> buffers (`cap=400`/`300`, `ep_batch=16`), promoting the repository's **first
> full-cycle `7.2 s` zero-QP 416-muscle bipedal walking GRU**:
> `robots/anthro-01/policies/trained_bipedal_step_gru_colab.json` (`256+256`,
> `3/3` canonical `7.20 s` / `0` collapses / `+0.3881 m` / `7.73 deg` tilt,
> **`12/12` (`100%`) unseen `seed=9001` held-out pass** up to `25 N` torso
> pushes, `4.888e-6` 16-step parity). Honest boundaries: `pancake_cooking`
> achieved the first-ever `3/3` (`100%`) canonical zero-QP flip (`0.0 N` tether,
> `0` hot contacts, `3.815e-6` parity) but was held back at `2/12` unseen
> held-out (fixed-trajectory QP teacher ceiling `5/12`); `laundry_handling`
> improved `5x` over M24 (`1/12 -> 5/12` unseen held-out, `9/12` upright, `7/12`
> in basket, `2/2` canonical, `4.530e-6` parity) and was held back at `5/12 < 9`;
> `sapling_planting` (`2/3` upright, `0/3` pass) and `tennis_rally` (`0/3` pass)
> were NOT promoted. Next direction (M26): upgrade fixed-trajectory QP teachers
> for `pancake_cooking`, `sapling_planting`, and `modular_plastic_assembly`
> (`5/12` and `2/12` teacher ceilings on simultaneous worst-case combos), add
> closed-loop corner/ball-intercept features and residual RL fine-tuning for
> `laundry_handling` and `tennis_rally`, and run an explicit cross-repo
> Integration Pulse to preview the `10`-clip showcase bundle in
> `living-settlement-sim`. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 26: Physics-Informed ML, Adaptive Teachers & Promoted Lunar (0.165 g) Bipedal Walk -- Completed (Simulation Only)

> **Status (2026-12-16, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0`
> (`rl/physics_ml_utils.py`, GPU muscle-torque-consistency loss in
> `rl/recurrent_actor.py` and all four distillers, opt-in adaptive QP teachers,
> `fruit_juicing` + `multigravity_bipedal_specs` in `rl/heldout_eval.py`,
> `--gravity-g` in `tools/anthro/promote_recurrent_policy.py`, `26` MuJoCo
> Studio presets including `unwelded_lunar_step_neural` with `0.000e+00`
> `SimHistory` scrub/resume parity, `11/11` showcase clips in
> `robots/anthro-01/showcase/motion-clips.json` at `195.21 KiB <= 250 KiB`, and
> `29` CI unit test modules). Colab **NVIDIA L4** + **Tesla T4 High-RAM** GPU
> campaigns (`34.44 CU` account balance delta from `2,413.08` to `2,378.64 CU`
> across Campaigns 8A-8K, strictly under the `45 CU` cap, `0` active sessions
> verified) promoted the repository's **first reduced-gravity Lunar (`0.165 g`)
> zero-QP `7.2 s` floating-base 416-muscle bipedal walking GRU**:
> `robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json`
> (`256+256`, `3/3` canonical `7.20 s` / `0` collapses / `9.71 deg` tilt /
> `min_pz = 0.9192 m` / `+0.2046 m` including exact zero-noise Studio `ep=0`,
> **`10/12` (`83.3% >= 9/12`) unseen `seed=9001` held-out** under the tightened
> planetary uprightness gate `min_pz >= 0.80 m` & `max_tilt <= 25 deg`,
> `3.185e-6` 16-step parity). Honest non-promoted advances: `bipedal_step` Mars
> (`0.378 g`) reached `8/12` strict upright (`11/12` full `7.20 s` survival on
> v3); `tennis_rally` jumped from `0/12` (`~2050 N` tether) in M25 to **`6/12`
> (`50%`) unseen `seed=9001`** (`12/12` struck, `11/12` over net, `12/12`
> `0.0 N` tether, `2/3` canonical on v6); `pancake_cooking` hit `3/3` canonical
> (`0.0 N` tether, `2/12` held-out on v3; `4/6` selection held-out on v4);
> ultra-long 2-stage tasks (`fruit_juicing` `18.6 s` and `sapling_planting`
> `16.5 s`) hit `0/3` end-to-end single-GRU distillation due to the mid-episode
> balance-controller handoff. Next direction (M27): hierarchical 2-skill /
> stage-conditioned distillation for `fruit_juicing` and `sapling_planting`,
> strike-window weighted BPTT for `tennis_rally` (`6/12 -> >= 9/12`), focused
> Mars (`0.378 g`) zero-noise polish (`8/12 -> >= 9/12`), and an explicit
> cross-repo Integration Pulse to preview the `11`-clip showcase bundle in
> `living-settlement-sim`. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 27: Mars (0.378 g) Bipedal Triad Completion, Window-Weighted BPTT & Hierarchical 2-Skill Architecture -- Completed (Simulation Only)

> **Status (2026-12-17, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0`
> (`ep_step_weights` + `humanoid-robotics/anthro-hierarchical-recurrent-policy/1`
> in `rl/recurrent_actor.py`, window-weighted distillers across
> `distill_qp_policy.py`, `distill_sports_policy.py`, `distill_domestic_policy.py`,
> and `distill_assembly_policy.py`, `FruitJuicingObsBuilder` cup-bounds alignment
> in `rl/neural_obs.py`, `_compile_retry` in `rl/heldout_eval.py`, `27` MuJoCo
> Studio presets including `unwelded_martian_step_neural` with `0.000e+00`
> `SimHistory` scrub/resume parity, `12/12` showcase clips in
> `robots/anthro-01/showcase/motion-clips.json` at `210.99 KiB <= 250 KiB`, and
> `30` CI unit test modules). Colab **Tesla T4 High-RAM** GPU campaigns
> (`16.04 CU` account balance delta from `2,378.64` to `2,362.60 CU`, including
> `~1.5 CU` from a concurrent unrelated session on the shared account; `~14.5 CU`
> M27 runtime spend, strictly under the `45 CU` cap with `0` active sessions
> verified) promoted the **Martian (`0.378 g`) zero-QP `7.2 s` floating-base
> 416-muscle bipedal walking GRU**, completing the Earth (`1.000 g`, `12/12`,
> M25) / Mars (`0.378 g`, `9/12`, M27) / Moon (`0.165 g`, `10/12`, M26) neural
> bipedal walking triad:
> `robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json`
> (`256+256`, `3/3` canonical `7.20 s` / `0` collapses / `5.482 deg` mean max
> tilt / `min_pz = 0.9279 m` / `+0.2874 m`, Studio `ep=0` `5.31 deg` /
> `+0.355 m`, **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out** under
> the tightened planetary uprightness gate, `5.126e-6` 16-step parity). Honest
> non-promoted advances: `pancake_cooking` `--flip-window-weight 4.0` jumped to
> **`4/12` (`33.3%`) unseen `seed=9001`** (`2/3` canonical, `3/3` upright
> `0.0 N` tether, `1.973e-6` parity; teacher ceiling `8/12`); `tennis_rally`
> strike-weighted (`v8`) and full-BPTT `chunk_len=300` (`v10`) lifted backhand
> from `0/4 -> 2/4` plus canonical backhand pass (`6/12` unseen `seed=9001`,
> `12/12` struck, `12/12` `0.0 N` tether, `2/3` canonical; missed forehands
> `5-73 cm` wide in `+x`); hierarchical 2-skill (`handoff_step=1070`) unlocked
> `3/3` upright Stage-1 on `fruit_juicing` (`2.91-4.36 deg`, `0.0 N` tether,
> `2.79e-6` parity) and `2/3` full `16.5 s` (`1,650`-step) end-to-end upright
> crouch+tamp on `sapling_planting` (`5.63 deg`, `0.0 N` tether, `4.77e-6`
> cross-handoff parity; single-hand left-finger pinch missed `2.8 cm` stem by
> `~2-3 cm`). Next direction (M28): center-box aiming margin / closed-loop
> residual RL for `tennis_rally` forehand width (`6/12 -> >= 9/12`), wrist/torso
> tilt-compensated pinch targeting for hierarchical `fruit_juicing` &
> `sapling_planting`, `pancake_cooking` adaptive-teacher ceiling expansion, and
> an explicit cross-repo Integration Pulse to preview the `12`-clip showcase
> bundle (full Earth/Mars/Moon neural triad + sports/domestic/assembly suite)
> in `living-settlement-sim`. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 28: Promoted Tennis Rally GRU, Pancake 7/12 Advance & 13-Clip Showcase -- Completed (Simulation Only)

> **Status (2026-12-18, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (opt-in
> `aim_center_court` tennis teacher in `tools/anthro/tennis_rally_qp.py`,
> balanced 3-stroke sampling + all-3-stroke canonical anchors in
> `rl/distill_sports_policy.py`, `--pinch-window-weight` / `--stage1-gate-min`
> in domestic/assembly distillers, `TennisObsBuilder` `launch_time_s=0.80` +
> scrub-safe `ball_contacted` in `rl/neural_obs.py`, `28` MuJoCo Studio presets
> including `unwelded_tennis_rally_neural` with `0.000e+00` on-grid/launch/mid-hold
> `SimHistory` scrub/resume parity, `13/13` showcase clips in
> `robots/anthro-01/showcase/motion-clips.json` at `228.61 KiB <= 250 KiB`, and
> `31` CI unit test modules). Colab **NVIDIA L4** GPU campaigns (`14.49 CU`
> account balance delta from `2,362.42` to `2,347.93 CU` across Campaigns 10A
> `4.00 CU`, 10C `5.77 CU`, and 10B `4.72 CU`, strictly under the `45.00 CU`
> cap with `0` active sessions verified) promoted the repository's **first
> zero-QP floating-base 416-muscle tennis rally recurrent GRU**:
> `robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json`
> (`192+192`, `3/3` canonical `forehand_straight_return` `[1.658, -4.658]` /
> `forehand_crosscourt_return` `[1.057, -4.753]` / `backhand_return`
> `[0.062, -5.022]`, **`9/12` (`75.0% >= 9/12`) unseen `seed=9001` held-out**
> evenly balanced `3/4` FH-ST / `3/4` FH-CC / `3/4` BH, `12/12` struck, `12/12`
> `0.0 N` tether, `0` scrapes, `5.841e-6` fixture / `5.858e-6` gate parity;
> `7` total promoted zero-QP policies in showcase with zero M24-M27 demotions).
> Honest non-promoted advances: `pancake_cooking` (Campaign 10A) jumped from
> `4/12` to **`3/3` canonical + `7/12` (`58.3%`) unseen `seed=9001`** (`87.5%`
> of the `8/12` adaptive teacher ceiling, `12/12` `0.0 N` tether, `0` hot
> contacts, `6.944e-6` parity; held back at `7/12 < 9/12`); hierarchical
> `fruit_juicing` & `sapling_planting` (Campaign 10B) stopped cleanly at Stage 1
> (`--stage1-gate-min 3`, `hybrid_canon=0/3`), revealing that shared
> `ep_step_weights` with `4.0x` pinch weighting destabilized Stage-1 balance.
> Next direction (M29): branch-split `(bal_step_weights, man_step_weights)` +
> torso-tilt-compensated pinch features for hierarchical `fruit_juicing` &
> `sapling_planting`, and multi-angle pancake teacher/RL expansion beyond `8/12`.
> Paired with a cross-repo Integration Pulse syncing the `13`-clip showcase
> bundle into `living-settlement-sim`. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 29: Branch-Split BPTT & 12/12 (100%) Laundry Handling v2 GRU Upgrade -- Completed (Simulation Only)

> **Status (2026-12-20, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (branch-split
> `ep_bal_step_weights` / `ep_man_step_weights` BPTT in `rl/recurrent_actor.py`,
> `--fold-window-weight` & `--dock-window-weight` in domestic/assembly
> distillers, opt-in high-clearance `use_initial_pose_feedback=True` laundry
> teacher `+190..+201 mm` above `board_left_lever_site` at `k=105..155`, opt-in
> `d3` pancake teacher `10/12` `seed=9001` leaving default `fb=False` suites
> 100% invariant, refreshed `13/13` showcase bundle at `228.61 KiB <= 250 KiB`
> SHA-256 `2211f00d40a9ca001a4c6e974d71a00ee080307ebcf7f7e089070a8726b7e039`, and
> `32` CI unit test modules). Colab **NVIDIA L4** GPU campaigns (`25.71 CU`
> account balance delta from `2,347.93` to `2,322.22 CU`, strictly under the
> `45.00 CU` cap with `0` active sessions verified) promoted an upgraded
> `224+224` zero-QP floating-base `laundry_handling` v2 GRU
> (`robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json`,
> `policy_quality: "distilled_qp_laundry_handling_gru_colab_m29"`, `3.576e-6`
> 16-step parity), jumping **`12x`** from M24's `1/12` (`8.3%`) to **`12/12`
> (`100.0%`) unseen `seed=9001` + `12/12` unseen `seed=7777` + `12/12`
> selection `seed=7933` + `2/2` canonical = `38/38` (`100.0%`)** with `100%`
> basket deposit and `0.0 N` tether across all 38 trials (`<= 1e-12` Studio
> scrub/resume parity, zero demotions across all 6 promoted recurrent policies).
> Honest non-promoted manipulation findings: `pancake_cooking` reached `3/3`
> canonical + `7/12` selection + `5/12` `seed=9001` (Session 8, `10/12` plate
> landings, `0` drops, `0` hot contacts, `0.0 N` tether; Session 6 `9/12`
> selection / `6/12` `seed=9001`), with impact-angle sweeps confirming beveled
> spatula static-friction roll-off stays near the `90 deg` knife-edge;
> hierarchical `fruit_juicing` proved branch-split BPTT cured M28's Stage-1
> balance collapse (`up=3/3`, `0.0 N` tether at `mse=0.001322`), while 4 mm
> 5-finger sphere pinch remained `0/3`. Next direction (M30): closed-loop
> RL/evolutionary fine-tuning on top of the `0.002`-MSE `pancake_cooking` GRU
> and tactile closed-loop RL for 5-finger `fruit_juicing` / `sapling_planting`
> pinch grasps. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 30: Physics-Informed Bilateral-SVD Closed-Loop ES & 9/12 (75%) Modular Polymer Assembly GRU -- Completed (Simulation Only)

> **Status (2026-12-21, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0`
> (`build_manip_torque_synergy_basis` in `rl/physics_ml_utils.py`, bilateral-SVD
> frozen-balance ES/ARS fine-tuner `rl/finetune_recurrent_es.py` compressing
> search space `21.4x` from `10,784 -> 504` parameters with bit-exact
> `0.000e+00` state-checkpointed rollout parity and zero-schema-change algebraic
> folding, refreshed `13/13` showcase bundle at `228.61 KiB <= 250 KiB` SHA-256
> `3fac80161988fc8be0e9574b3d0dd51b4dcfbe1811e0e46c8619a6fce84483a9`, and `33` CI
> unit test modules). Colab **NVIDIA L4** & **Tesla T4 High-RAM** campaigns
> (`18.92 CU` total account balance delta from `2,322.22` to `2,303.30 CU`,
> `46%` below the `35.00 CU` budget cap with `0` active sessions verified)
> promoted an upgraded `192+192` zero-QP floating-base
> `modular_plastic_assembly` GRU
> (`robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json`,
> `policy_quality: "distilled_es_modular_plastic_assembly_gru_colab_m30"`,
> `6.080e-6` 16-step parity), jumping **`2.25x`** from M24's `4/12` (`33.3%`)
> (and beating the `4/12` adaptive QP teacher by `2.25x`) to **`3/3` canonical +
> `9/12` (`75.0% >= 9/12`) unseen `seed=9001` + `8/12` `seed=30502` + `7/12`
> `seed=7777`** (`12/12` upright `0.0 N` tether, `12/12` dead-flat `0.99999`,
> `12/12` sub-mm Z `0.596-0.690 mm`, intact Studio scrub/resume parity, zero
> demotions across all 6 promoted recurrent policies). Honest non-promoted ES
> advances: `pancake_cooking` jumped to `3/3` canonical + `9/12` `seed=30501` +
> `8/12` `seed=9001` (`11/12` plate landings, `12/12` `0.0 N` tether, `0` drops,
> `0` hot contacts, `4.560e-6` parity; held back 1 trial short of `>= 9/12` due
> to a `7-19 deg` wrist-flip tipping bifurcation); `fruit_juicing` Stage-1 ES
> (`2.17 CU`) cut canonical pinch distance `-42.6%` (`66.68 -> 38.29 mm`) and
> achieved `+25.0 mm` upward citrus lift (`3/3` upright `0.0 N` tether, `0/3`
> cup loading). Next direction (M31): higher-impulse wrist-snap pancake flip
> teacher or recurrent-weight (`gru_w_ih/hh`) ES for `pancake_cooking` (`8/12 ->
> >= 9/12`) and tactile closed-loop Stage-1 pinch-to-cup ES/RL for
> `fruit_juicing` and `sapling_planting`. All safety checks remain
> simulation-only (`protective_functions_qualified: false`, `BG-001..015`
> `UNRESOLVED`).

---

## Milestone 31: Promoted 9/12 Pancake Cooking GRU, First 3/3 Canonical End-to-End 18.6 s Fruit Juicing Breakthrough, Studio Preset #29 & 14-Clip Showcase Bundle -- Completed (Simulation Only)

> **Status (2026-12-22, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (`62`-muscle
> `apply_hand_muscle_weight_boost`, unclamped `man_weight_cap`, `--resume-stage1`,
> `--stage2-man-ema-alpha`, Stage-2 handoff balance weighting, and opt-in
> `936`-dim `--adapt-gru-hh` recurrent ES; MuJoCo Studio Preset #29
> `unwelded_pancake_cooking_neural` with `<= 1e-12` scrub/resume parity;
> `14/14` showcase bundle at `226.25 KiB <= 250 KiB` SHA-256
> `564087599a61143d3eefed37ebbb4753cf30f1d04b121612c857c6d276f512f6`; and `34`
> CI unit test modules). Colab **NVIDIA L4** + local 12-core float64 campaigns
> (`23.65 CU` total account balance delta from `2,303.30` to `2,279.65 CU`,
> strictly below the `35.00 CU` budget cap with `0` active sessions verified)
> promoted the repository's **seventh zero-QP floating-base recurrent GRU**:
> `pancake_cooking`
> (`robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json`,
> `policy_quality: "distilled_es_pancake_cooking_gru_colab_m31"`, `3.159e-6`
> 16-step parity), passing **`3/3` (`100%`) canonical + `9/12` (`75.0% >= 9/12`)
> unseen `seed=9001`** (`11/12` plate landings, `10/12` inverted, `12/12`
> upright `0.0 N` tether, `0` hot contacts, `0` drops) via two-round ultra-gentle
> `504`-dim full-horizon low-norm ES with zero demotions across all 7 promoted
> recurrent policies. Honest non-promoted breakthroughs: `fruit_juicing`
> shattered the 5-milestone `0/3` 5-finger pinch barrier (`--hand-muscle-weight
> 6.0` + `enc_w[:, 1515:]` servo ES -> **`9/12` `seed=9001` and `8/12` `seed=7777`
> Stage-1 cup loads**, `19/24` `seed=30603`, `3/3` canonical hybrid) and with
> `--stage2-man-ema-alpha 0.30` + `--bal-pinch-weight 1.80` achieved the
> repository's **first-ever `3/3` (`100%`) canonical end-to-end `18.6 s` zero-QP
> floating-base juicing** (`85.0 mL`, `0.0 N` tether, `0` pinches, `1.848e-6`
> parity) and **`5/12` (`41.7%`) unseen `seed=9001` (`9/12` loaded, `7/12`
> juiced `>= 50 mL`) + `3/12` `seed=7777`**; `sapling_planting` stretch hit
> `3/3` upright (`0.0 N` tether) with `+31.55 mm` sapling lift on `perturbed_wet`.
> Next direction (M32): Stage-2 balance recovery ES/DAgger on `fruit_juicing`
> (`5/12 -> >= 9/12` using `servo3`'s `9/12` Stage-1 base), `sapling_planting`
> Stage-1 stem-pinch servo ES, and a cross-repo Integration Pulse to sync the
> 14-clip showcase bundle into `living-settlement-sim`. All safety checks remain
> simulation-only (`protective_functions_qualified: false`, `BG-001..015`
> `UNRESOLVED`).

---

## Milestone 32: Full-Body Balance+Manip SVD ES, First Promoted 2-Skill Hierarchical GRU (`fruit_juicing`, 8/9 Promoted), Studio Preset #30 & 15-Clip Showcase Bundle -- Completed (Simulation Only)

> **Status (2026-12-22, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (`290`-muscle
> `build_balance_torque_synergy_basis`, `load_branches_from_policy` +
> `--init-stage1` / `--init-stage2`, full-body Stage-2 `--adapt-balance`
> bilateral-SVD ES with parallel checkpoint pre-capture, opt-in
> `stage2_high_clearance` sapling teacher, MuJoCo Studio Preset #30
> `unwelded_fruit_juicing_neural` with `0.000e+00 <= 1e-12` cross-handoff
> scrub/resume parity, `15/15` showcase bundle at `232.09 KiB <= 250 KiB`
> SHA-256 `0ccadad5b72277af957d5941209f07dbef0eccf4e5857a46705c4e35ddfd3ece`,
> and `35` CI unit test modules). Colab **Tesla T4 High-RAM** / **NVIDIA L4**
> + local 12-core float64 campaigns (`24.84 CU` total account balance delta
> from `2,279.65` to `2,254.81 CU`, strictly below the `70.00 CU` ceiling with
> `0` active sessions verified) promoted the repository's **eighth zero-QP
> floating-base recurrent GRU and first promoted 2-skill hierarchical GRU**:
> `fruit_juicing`
> (`robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json`,
> `policy_quality: "distilled_es_fruit_juicing_hier_gru_m32"`, `handoff_step=1070`,
> `3.636e-6` cross-handoff 16-step parity), passing **`3/3` (`100%`) canonical
> + `9/12` (`75.0% >= 9/12`) unseen `seed=9001`** (`12/12` loaded & juiced
> `85.0 mL`, `12/12` `0.0 N` tether, `12/12` `min_base_upright_cos >= 0.964`;
> plus `6/12` and `12/12` `0.0 N` tether on `seed=7777` = `27/27` `100%`
> upright across all 3 seeds), bringing `SUPPORTED_HELDOUT_TASKS` to **`8/9`
> (`88.9%`) promoted** with zero demotions. Honest non-promoted `sapling_planting`
> advances: disabling mid-pinch Stage-1 DART slams (`12-17.5 deg -> 1.6-2.8 deg`),
> fixing ES parity bugs, and tiny-sigma Stage-1 ES achieved **`3/3` canonical
> dead-center Stage-1 seating (`xy_err = 7.55 / 11.01 / 7.55 mm`, `upright_cos=1.0`,
> `0.0 N` tether, `2.32e-6` parity; `12/12` upright & `8/12` lifts `>= 100 mm`
> & `1/12` seated on `seed=9001`)**, and opt-in `stage2_high_clearance=True`
> eliminated the `1.0 mm` `distph4_l` graze at `k=1136` to unlock **`3/3`
> canonical hybrid pass** (`13.72-14.58 mm` crouch, bilateral `tamp_l/r > 0`,
> `0.0 N` tether); held back honestly below `>= 9/12`. Next direction (M33):
> adaptive closed-loop Stage-1 sapling grasp-pose & upright-release teacher +
> Stage-2 crouch-tamp ES to close the final `8/9 -> 9/9` (`100%`) milestone,
> plus a cross-repo Integration Pulse to sync the `15`-clip showcase bundle
> into `living-settlement-sim`. All safety checks remain simulation-only
> (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 33: Sapling Planting Infrastructure Upgrades, Multi-Grasp Root-Cause Diagnostics & Honest Fail-Closed Hold-Back (8/9 Preserved) -- Completed (Simulation Only)

> **Status (2026-12-23, Agent-Run, Simulation Only):** Implemented and
> independently verified on local float64 CPU MuJoCo `4.1.0` (Track A opt-in
> `stage1_squeeze_n` / `stage1_lift_height_m` / `stage1_reactive_grasp` and
> `stage2_high_clearance` deeper bilateral tamp in `sapling_planting_qp.py`;
> `_sapling_stage1_clean_seated`, `--filter-s1-success`, `--best-of-teacher-s1`,
> and clean `stage2_rounds <= 0` return in `rl/distill_assembly_policy.py`;
> Stage-1 force-margin ES reward shaping and `--enc-obs-cols` encoder slicing
> in `rl/finetune_recurrent_es.py`; hierarchical schema recognition in
> `tests/test_anthro_m23.py`; `tests/test_anthro_m33.py`; and `36` CI test
> modules across 4 balanced MuJoCo RL shards). Colab **Tesla T4 High-RAM** /
> **NVIDIA L4** campaigns (`20.90 CU` total account balance delta from
> `2,254.81` to `2,233.91 CU`, `44.10 CU` below the `65.00 CU` ceiling with `0`
> active sessions verified) plus local float64 multi-grasp prototyping
> (`0.00 CU`) across all three non-oracle grasp families confirmed that no
> zero-QP candidate cleared the unmodified promotion gate (`3/3` canonical +
> `>= 9/12` `seed=9001` + `<= 85.0 N` rootball force + `< 1e-5` parity):
> (1) default 2-finger pinch (`for_vial_to_tote`) exhibits Lyapunov chaos and
> `1e-7` AVX2 cross-CPU sensitivity on the `58 mm x 140 mm` rootball (best
> disjoint multi-seed GRU `15O_gen6` `41/72 = 56.9%` across 4 seeds, `15L_gen9`
> `8/12` on `9001` / `4/12` on `7777`, `--adapt-gru-hh` `17b` `3/3` canon +
> `6/12` on `9001` / `5/12` on `7777`, oracle `ipf=True` teacher `13/24` on
> `34101`); (2) 4-finger tripod lifted `6/6` trials but spiked crush force to
> `101-122 N > 85 N` and inverted on release, while 5-finger left-hand power
> grasp hit `MyoHub/myo_sim 0.2.5` `cmc_flexion_l < 0` non-opposing thumb
> kinematics around `58 mm`; (3) bimanual vertical-palm bookend (`v24`) lifted
> `+97.6 mm` and seated at `xy=16.2 mm`, `up=1.000` (`0.0 N` tether) but hit a
> hard slip (`62-67 N`) vs crush (`87-112 N > 85 N`) trade-off due to the
> `+175 mm` left-offset pickup geometry (`370 mm` across the chest from the
> right shoulder). Under the approved fail-closed promotion policy,
> **`sapling_planting` was honestly held back without weakening any gate** --
> preserving **`8/9` (`88.9%`)** zero-QP recurrent promotion with zero
> demotions, `30` MuJoCo Studio presets, and the `15`-clip `<= 250 KiB`
> showcase bundle (`sapling_planting_tamp` QP reference intact). Next
> directions: (1) cross-repo `living-settlement-sim` Integration Pulse syncing
> the verified `15`-clip showcase bundle; (2) optional future M34 scene/hand
> ergonomics study (e.g., centered sapling pickup tray or explicit multi-finger
> grasp curriculum) while preserving all unmodified safety and crush gates. All
> safety checks remain simulation-only (`protective_functions_qualified: false`,
> `BG-001..015` `UNRESOLVED`).

---

## Milestone 34: Ergonomic `sapling_planting` Layout Study, Pre-Registered QP-Teacher Sweep & Honest Fail-Closed Hold-Back (8/9 Preserved) -- Completed (Simulation Only)

> **Status (2026-12-24, Agent-Run, Simulation Only, 0.00 Colab CU):**
> In this personal hobby and learning repository (AI-assisted development;
> built on `MyoHub/myo_sim` `0.2.5`, Apache-2.0, and MuJoCo `4.1.0`, Apache-2.0;
> all sweep and verification analyses below are agent-run and distinct from
> owner-reviewed work), Milestone 34 shipped opt-in ergonomic scene-layout
> infrastructure for `sapling_planting` and ran a pre-registered 16-layout
> local float64 CPU QP-teacher sweep (`464` Stage A + `29` `v1 --no-hc`
> baseline + `48` Stage B = `541` rollouts, `0` crashes, `0` non-finite states,
> `0.00` Colab CU used) before deciding whether to invest training compute.
>
> **Shipped Infrastructure (Zero Regression, `v1` Bit-Exact Default):**
> - `tools/anthro/sapling_planting_qp.py`: opt-in `scene_layout` registry with
>   `16` declared layouts (`v1` plus `15` `ergo_<tray>_<pot>_<planter>`
>   combinations across `4` pickup trays `t0=(0.175,-0.400)`,
>   `t1=(0.145,-0.400)`, `t2=(0.175,-0.345)`, `t3=(0.130,-0.460)` x `cylinder`
>   or printed-PETG `flanged` pot x `plain` or printed-PETG `funnel` planter
>   guide), `resolve_sapling_scene_layout`, `layout_change_rank`,
>   `sapling_scene_layout_from_policy`, and `sapling_pot_geom_ids` so flange
>   contacts count toward the unmodified `85.0 N` crush ceiling. `v1` remains
>   the bit-exact default everywhere (verified exact baseline equality on
>   nominal + wet trials and `max |qpos diff| == 0.0` across 300 QP steps).
> - `rl/distill_assembly_policy.py`, `rl/finetune_recurrent_es.py`,
>   `rl/heldout_eval.py`, and `rl/assembly_env.py`: full `--sapling-scene-layout`
>   and `training_metadata.sapling_scene_layout` plumbing plus `sapling_pot_geom_ids`
>   crush-force accounting.
> - `tools/anthro/sapling_layout_sweep.py`: pre-registered local float64 CPU
>   QP-teacher sweep harness with static settle feasibility check and explicit
>   rejection of reserved held-out seeds `9001` and `7777`.
> - `tests/test_anthro_m34.py` and `.github/workflows/ci.yml`: `37` standalone
>   stdlib CI modules (`shard-4-m27-m28-m31-m33-m34`).
>
> **Pre-Registered Selection Rule & Outcome (`NO QUALIFYING LAYOUT`):**
> Requiring `3/3` canonical pass + Mars pass + `blocked_cavity` rejected +
> `>= 42/48` sweep passes across disjoint seeds `35101` (Stage A) and `35201`
> (Stage B) + `peak_rb_n <= 80 N` in `>= 90%` of trials, **no layout qualified**
> (`v1` led at `21/48 = 43.8%`; `ergo_t0_cylinder_funnel` was second at
> `19/48 = 39.6%`). Per the approved fail-closed stop-and-report policy, no
> neural training was launched, `0.00` Colab CU was spent, no pass threshold,
> canonical trial, or perturbation range was weakened, and `sapling_planting`
> stays honestly held back on its verified QP reference (`8/9 = 88.9%` zero-QP
> coverage preserved with zero demotions, `30` Studio presets, and the
> `15`-clip `<= 250 KiB` showcase bundle untouched).

#### Stage A QP-Teacher Sweep (`seed=35101`, `hc=True`, 16 Layouts x 29 Trials)

| Layout | Rank | Sweep (`35101`) | Canon | Mars | Blocked | Med `rb` (N) | `rb <= 80 N` | Top Sweep Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1` | 0 | `9/24` | `3/3` | PASS | REJ | `62.12` | `87.5%` | `outside_cavity_xy:11, stem_tilt:9, insufficient_lift:4` |
| `ergo_t0_cylinder_funnel` | 3 | `8/24` | `3/3` | PASS | REJ | `58.04` | `87.5%` | `outside_cavity_xy:11, stem_tilt:9, missing_bilateral_tamp:4` |
| `ergo_t0_flanged_plain` | 2 | `0/24` | `0/3` | FAIL | REJ | `132.16` | `41.7%` | `outside_cavity_xy:24, stem_tilt:21, rootball_crush_gt_85n:13` |
| `ergo_t0_flanged_funnel` | 4 | `0/24` | `0/3` | FAIL | REJ | `132.16` | `41.7%` | `outside_cavity_xy:24, stem_tilt:21, rootball_crush_gt_85n:13` |
| `ergo_t1_cylinder_plain` | 1 | `6/24` | `0/3` | FAIL | REJ | `59.34` | `91.7%` | `outside_cavity_xy:13, not_seated_z:10, stem_tilt:7` |
| `ergo_t1_cylinder_funnel` | 4 | `7/24` | `0/3` | PASS | REJ | `59.34` | `91.7%` | `outside_cavity_xy:15, not_seated_z:14, stem_tilt:10` |
| `ergo_t1_flanged_plain` | 4 | `0/24` | `0/3` | FAIL | REJ | `60.34` | `62.5%` | `outside_cavity_xy:24, stem_tilt:17, insufficient_lift:11` |
| `ergo_t1_flanged_funnel` | 4 | `0/24` | `0/3` | FAIL | REJ | `60.34` | `62.5%` | `outside_cavity_xy:24, stem_tilt:17, insufficient_lift:11` |
| `ergo_t2_cylinder_plain` | 1 | `4/24` | `0/3` | FAIL | REJ | `55.55` | `95.8%` | `outside_cavity_xy:20, insufficient_lift:16, not_seated_z:14` |
| `ergo_t2_cylinder_funnel` | 4 | `5/24` | `0/3` | FAIL | REJ | `55.55` | `95.8%` | `outside_cavity_xy:18, insufficient_lift:16, not_seated_z:15` |
| `ergo_t2_flanged_plain` | 4 | `0/24` | `0/3` | FAIL | REJ | `66.70` | `70.8%` | `outside_cavity_xy:24, not_seated_z:18, insufficient_lift:16` |
| `ergo_t2_flanged_funnel` | 4 | `0/24` | `0/3` | FAIL | REJ | `66.70` | `70.8%` | `outside_cavity_xy:24, not_seated_z:18, insufficient_lift:16` |
| `ergo_t3_cylinder_plain` | 1 | `1/24` | `2/3` | FAIL | REJ | `66.25` | `87.5%` | `outside_cavity_xy:22, stem_tilt:14, insufficient_lift:13` |
| `ergo_t3_cylinder_funnel` | 4 | `1/24` | `2/3` | FAIL | REJ | `66.25` | `87.5%` | `outside_cavity_xy:22, stem_tilt:14, insufficient_lift:13` |
| `ergo_t3_flanged_plain` | 4 | `0/24` | `0/3` | FAIL | REJ | `139.78` | `29.2%` | `outside_cavity_xy:24, stem_tilt:23, rootball_crush_gt_85n:17` |
| `ergo_t3_flanged_funnel` | 4 | `0/24` | `0/3` | FAIL | REJ | `139.78` | `29.2%` | `outside_cavity_xy:24, stem_tilt:23, rootball_crush_gt_85n:17` |

- **Baseline reference (`v1`, `--no-hc`, `seed=35101`):** `8/24` (`33.3%`), `3/3` canon, Mars PASS, blocked REJ, median `rb = 62.98 N`, `rb <= 80 N = 79.2%` (`outside_cavity_xy:14, stem_tilt:12, insufficient_lift:4`).
- **Stage B (`seed=35201`, `hc=True`, only 2 fixed-passing layouts):**
  - `v1`: `12/24` (`med_rb = 63.48 N`, `rb <= 80 N = 95.8%`) -> combined **`21/48` (`43.8%`)**, `med_rb = 62.49 N`, `rb <= 80 N = 44/48` (`91.7%`).
  - `ergo_t0_cylinder_funnel`: `11/24` (`med_rb = 61.09 N`, `rb <= 80 N = 95.8%`) -> combined **`19/48` (`39.6%`)**, `med_rb = 59.80 N`, `rb <= 80 N = 44/48` (`91.7%`).
- **Agent-Run Physical Findings:**
  1. The printed top flange (`r = 37 mm`) conflicts with the unchanged `for_vial_to_tote` pinch/release trajectory, spiking crush forces up to `106-140 N > 85 N` and tipping (`0/24` across all 8 flanged layouts).
  2. Moving the pickup tray (`t1`/`t2`/`t3`) degrades the unmodified QP teacher because its fixed `TRIM_XY` and finger-midpoint offsets are calibrated specifically around `t0 = (0.175, -0.400)`.
  3. The printed planter funnel guide helps seating as designed (rescuing `ergo_t1_cylinder_funnel` on Mars from `293.6 mm` tipped to `27.8 mm` PASS, and reducing nominal `v1` `peak_rb_n` from `62.8` to `55.6 N` and Mars `xy` from `32.2` to `27.0 mm`), but cannot overcome dominant Stage-1 pinch drops (`outside_cavity_xy` / `stem_tilt`).
  4. The binding constraint is the QP teacher's own `~44%` unseen perturbation robustness ceiling, not the neural student alone. Note also a wording correction from M33: Stage 1's picking hand is the **left hand**, carrying the sapling `~255 mm` from `x = +175 mm` to the planter at `x = -80 mm` (the earlier M33 right-shoulder distance note applied only to the exploratory bimanual prototype).
- **Optional Future Directions:** (a) a layout-aware QP teacher (re-calibrating pinch offsets per tray or flange-aware grasp/release height) followed by a re-sweep; or (b) accepting `8/9` (`88.9%`) zero-QP coverage with `sapling_planting` on its verified QP reference and moving on. All safety checks remain simulation-only (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`).

---

## Milestone 35: Pinch-Neck Pot, Tapered Planting Well, `nursery_v2` Teacher & `9/9` (`100%`) Zero-QP Recurrent Promotion -- Completed (Simulation Only)

> **Status (2026-12-25, Agent-Run, Simulation Only, `16.07 CU` Colab T4 High-RAM Spend, `0` Active Sessions):**
> In this personal hobby and learning repository developed with AI assistance
> (crediting `MyoHub/myo_sim 0.2.5`, Apache-2.0, and `MuJoCo 4.1.0`, Apache-2.0;
> distinct from owner-reviewed checks), Milestone 35 broke the M34 `~44%`
> `sapling_planting` QP-teacher bottleneck without weakening a single threshold
> or perturbing the bit-exact `v1` default, unlocking **`9/9` (`100.0%`)**
> promoted zero-QP floating-base recurrent policies across all 9 Anthro-01 RL
> slots:
>
> - **Gate 1 Passed (`47/48 = 97.9% >= 42/48`, `0.00 CU`, [`experiments/sapling_layout_sweep_m35.json`](../experiments/sapling_layout_sweep_m35.json)):**
>   Added `6` opt-in M35 layouts (`M35_SAPLING_LAYOUTS`, `22` total layouts)
>   pairing a printable stepped PETG pinch-neck nursery pot (`r_base=29 mm`,
>   `r_neck=22/23/24 mm`, same total mass, both geoms counted in
>   `sapling_pot_geom_ids <= 85.0 N`), a `4.5 deg`-tapered smooth-PETG octagonal
>   planting well (`h=58 mm`, `r_bot=31.5 mm`, `mu=0.06`, all corners `< 0.088 m`
>   clear of tamp pads), and the opt-in zero-oracle `nursery_v2` teacher profile.
>   `ergo_t0_pinch24_well` + `nursery_v2` cleared `24/24` on `seed=35101`,
>   `23/24` on disjoint `seed=35201`, `3/3` canonical, Mars PASS (`xy=2.6 mm,
>   up=1.000, rb=48.6 N`), and `blocked_cavity` rejected (median `rb=64.97 N`,
>   `97.9%` passing `<= 80 N`), while `v1` stayed `0.0` drift bit-exact.
> - **Gate 2 Passed (`10/12` `seed=9001` + `9/12` `seed=7777`, `--workers 1` Float64 CPU):**
>   Smooth Markovian Stage-1 DAgger (`--no-stage1-reactive-grasp`) + local
>   15-core Stage-1 ES (`0.00 CU`, `63/72 = 87.5%` unseen) + two-pass warm-started
>   Stage-2 DAgger on Colab T4 (`95.8%` upright, `100%` bilateral tamp) + local
>   15-core Stage-2 Full-Body Balance+Manip ES (`0.00 CU`, `78/96 = 81.2%` across
>   `36501-36504`) produced `robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json`
>   (`handoff_step=1070`, `sapling_scene_layout="ergo_t0_pinch24_well"`,
>   `3/3` canonical, **`10/12` (`83.3% >= 9/12`)** on `seed=9001`, **`9/12`
>   (`75.0% >= 8/12`)** on anti-lucky-seed `seed=7777`, and **`2.51e-6`**
>   cross-handoff stdlib parity).
> - **Studio Preset #31, 16-Clip Showcase & `38`-Module CI:** Wired MuJoCo
>   Studio Preset #31 (`unwelded_sapling_planting_neural`, `<= 1e-12`
>   cross-handoff `SimHistory` parity), expanded `robots/anthro-01/showcase/motion-clips.json`
>   to `16/16` clips (`<= 250 KiB`, adding `sapling_planting_gru` while keeping
>   `sapling_planting_tamp` `v1` QP intact), and added `tests/test_anthro_m35.py`
>   (`38` standalone stdlib modules). All boundaries remain simulation-only
>   (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`,
>   `wood_used: false`, `bioprinted_skin_used: false`).

---

## Milestone 36: Cross-Gravity Off-World Zero-QP Manipulation (`modular_plastic_assembly_mars` Policy #10) -- Completed (Simulation Only)

> **Status (2026-12-28, Agent-Run, Simulation Only, `13.63 CU` Colab GPU Spend, `0` M36 Active Sessions):**
> In this personal hobby and learning repository developed with AI assistance
> (crediting `MyoHub/myo_sim 0.2.5`, Apache-2.0, and `MuJoCo 4.1.0`, Apache-2.0;
> distinct from owner-reviewed checks), Milestone 36 extended zero-QP
> floating-base recurrent manipulation to reduced-gravity off-world environments
> with strict per-slot fail-closed gating:
>
> - **Gate 1 Off-World Sweep (`0.00 CU`, [`experiments/offworld_manip_sweep_m36.json`](../experiments/offworld_manip_sweep_m36.json)):**
>   Added gravity-aware horizons in `rl/neural_obs.py` (`1093`/`1753`/`1883` for
>   modular assembly, `1070`/`1652` handoff and `1650`/`2370` total for sapling
>   planting) and opt-in `offworld_v2` / `nursery_v2_mars` teachers. Across
>   disjoint seeds `36101` + `36201` (`48` trials/slot, `{9001, 7777}` untouched):
>   `modular_plastic_assembly_mars` (`0.378 g`, `printed_polymer`) passed
>   **`46/48` (`95.8%`)** + `3/3` canonical; `sapling_planting_mars` (`0.378 g`,
>   `printed_polymer`, `ergo_t0_pinch24_well`) passed **`41/48` (`85.4%`)** +
>   `3/3` canonical; `modular_plastic_assembly_moon` (`0.165 g`,
>   `elastomer_rubber`) scored **`4/48` (`8.3%`)** and failed closed (`0.00 CU`).
> - **Gate 2 Promoted Policy #10 (`trained_modular_plastic_assembly_mars_gru_colab.json`, `--workers 1` Float64 CPU):**
>   Off-world in-envelope DAgger (`--torque-loss-weight 0.0`, `--rescue-tilt-deg
>   0.0`, `16-22 N` lateral DART pushes) + AdamW `--weight-decay 0.40` parity
>   polish + SWA soup (`b=0.0, m=0.78`) + 2-gen local 15-core zero-CU
>   frozen-balance ES cleared **`3/3` canonical**, **`11/12` (`91.7% >= 9/12`)**
>   on `seed=9001`, **`11/12` (`91.7% >= 8/12`)** on anti-lucky-seed `seed=7777`
>   (`12/12` upright, `0.0 N` tether across both), and **`9.54e-6`** 16-step
>   stdlib parity.
> - **Honest Fail-Closed Hold-Back (`sapling_planting_mars`):** Three Colab runs
>   (`v1..v3`) stayed `upright=0/3` prior to diagnosing the missing off-world
>   Stage-1/2 lateral DART push schedule (fixed in `rl/distill_assembly_policy.py`
>   with balance-only off-world DART pushes, verified safe on `nursery_v2_mars`
>   up to `12 N` x 10 pushes); because the account's single concurrent Colab GPU
>   slot was occupied by an unrelated active session (`regen-w1-of3-t4`, left
>   untouched), Slot 2 fails closed cleanly for M36 and retains its `41/48` QP
>   reference for future GPU follow-up.
> - **Studio Preset #32, 17-Clip Showcase & `39`-Module CI:** Wired MuJoCo
>   Studio Preset #32 (`unwelded_modular_assembly_mars_neural`, `gravity_g=0.378`,
>   `printed_polymer`, automatic Earth `<->` Mars `on_set_play_mode` reload,
>   `<= 1e-12` `SimHistory` scrub parity), expanded `robots/anthro-01/showcase/motion-clips.json`
>   to `17/17` clips (`242,135` bytes / `236.46 KiB <= 250 KiB`, `34` frames/clip,
>   adding `modular_plastic_assembly_mars_gru`), and added `tests/test_anthro_m36.py`
>   (`39` standalone stdlib modules). All boundaries remain simulation-only
>   (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`,
>   `wood_used: false`, `bioprinted_skin_used: false`).

---

## Milestone 37: Lunar `0.165 g` `lunar_v3` Teacher, `soccer_goalie` Studio Preset #33 & Held-Out Evaluator, and Fail-Closed Mars Sapling Probe -- Completed (Simulation Only)

> **Status (2026-12-28, Agent-Run, Simulation Only, `1.27 CU` Colab T4 High-RAM Spend, `0` Active Sessions):**
> In this personal hobby and learning repository developed with AI assistance
> (crediting `MyoHub/myo_sim 0.2.5`, Apache-2.0, and `MuJoCo 4.1.0`, Apache-2.0;
> distinct from owner-reviewed checks), Milestone 37 delivered three tracks
> under strict fail-closed gating without weakening any promotion threshold:
>
> - **Track A -- Lunar `0.165 g` `lunar_v3` Teacher & Gate 1 Receipt (`0.00 CU`, [`experiments/offworld_manip_sweep_m37.json`](../experiments/offworld_manip_sweep_m37.json)):**
>   Added opt-in `lunar_v3` (`VALID_MODULAR_TEACHER_PROFILES = ("v1", "offworld_v2", "lunar_v3")`,
>   leaving Earth `v1` and Mars `offworld_v2` bit-exact) with gravity-scaled
>   `lower_freeze_load_scale=0.165`, `cont_lift=False`, `approach+=120 / settle-=120`
>   (exact `1883`-step Moon horizon), `hand_gain_scale=0.85`, `lunar_com_y=0.015`,
>   and 3D Z-servo lowering. Across disjoint seeds `36101` + `36201` (`48` trials,
>   `{9001, 7777}` untouched): **`3/3` canonical pass** (`5.483 / 6.804 / 3.172 mm`,
>   `up=0.99997`, `0.0 N` tether, `0` non-rubber contacts), `blocked_rejected=True`,
>   `limp_arrested=True`, and **`19/48` (`39.58%`, `4.75x` over M36 `offworld_v2`'s
>   `4/48`; `median_xy_err_mm = 10.165 mm`)** -> honest **Gate 1 fail-closed**
>   (`< 40/48`, `0.00 CU` spent on Lunar neural training).
> - **Track B -- `SoccerGoalieObsBuilder`, `"soccer_goalie"` Held-Out Evaluator & Studio Preset #33 (`0.00 CU`):**
>   Added `SoccerGoalieObsBuilder` (`rl/neural_obs.py`), appended `"soccer_goalie"`
>   at index `7` of `SUPPORTED_HELDOUT_TASKS` (preserving exact PRNG salts for tasks
>   `0..6`), and verified the existing M21 promoted MLP
>   (`robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json`, `--workers 1`
>   float64 CPU) at **`11/12` (`91.7%`) on `seed=9001`** and **`9/12` (`75.0%`) on
>   `seed=7777`** (`20/24 = 83.3%`, `0.0 N` tether and `0` non-rubber floor contacts
>   across all `24` shots). Wired Studio Preset #33 (`unwelded_soccer_goalie_neural`,
>   `33` total presets, `11/11` promoted zero-QP policies live in Studio,
>   `0.000e+00 <= 1e-12` `SimHistory` scrub parity).
> - **Track C -- Bounded Fail-Closed Mars `sapling_planting` Stage-1 Probe (`1.27 CU`):**
>   Fixed off-world `evaluate_sapling_stage1_hybrid` `gravity_g`/`covering` pass-through,
>   Mars push envelope, and `10-12 N` Stage-1/2 off-world DART push caps in
>   `rl/distill_assembly_policy.py`. Diagnosed that `--filter-s1-success` rejected
>   `12/12` Mars demos at step `1652` due to `0.378 g` mid-settle (`z_err=21.4 mm,
>   up=0.947`). The fixed 8-round `224+224` Stage-1 probe (`105,993` samples,
>   `loss_bal=0.000384`, `loss_man=0.001195`, `s1_man_kept=10/12`, `1.073e-6` stdlib
>   parity) remained `upright=0/3, hybrid_canon=0/3` (`max_lift_mm=0.0 mm`,
>   harness-arrested fall to `min_pz=0.601 m`) and **failed closed** under the
>   pre-registered gate, leaving `sapling_planting_mars` on its verified `41/48`
>   `nursery_v2_mars` QP reference.
> - **Track D -- `40`-Module CI (`tests/test_anthro_m37.py`):** Registered
>   `tests.test_anthro_m37` (`40` standalone stdlib modules; `shard-3-m24-m25-m26-m32-m37`),
>   keeping the `17`-clip `<= 250 KiB` showcase bundle and all simulation-only
>   guardrails (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`,
>   `wood_used: false`, `bioprinted_skin_used: false`) intact.

---

## Milestone 38: Smooth-Trunk Mars Sapling Teacher (`nursery_v3_mars`, 45/48 Gate 1), Multiplexed Colab Track B Probe & Cross-CPU Earth M30/M35 Polishes -- Completed (Simulation Only)

> **Status (2026-12-29, Agent-Run, Simulation Only, `< 1.0 CU` Multiplexed T4 Share / `2,185.04 CU` Closing Account Balance, `m38-mars-sapling` Stopped Cleanly):**
> In this personal hobby and learning repository developed with AI assistance
> (crediting `MyoHub/myo_sim 0.2.5`, Apache-2.0, and `MuJoCo 4.1.0`, Apache-2.0;
> distinct from owner-reviewed checks), Milestone 38 diagnosed and fixed the
> Mars `0.378 g` `sapling_planting` balance-chatter bottleneck inside FISTA,
> executed an 8-iteration hybrid Colab T4 Stage-1 GRU probe with causal branch
> ablations, hardened both promoted Earth assembly GRUs (M30
> `modular_plastic_assembly` and M35 hierarchical 2-skill `sapling_planting`)
> across AMD `Zen` and Intel `Haswell`/`SkylakeX`, ran pre-registered Lunar
> `0.165 g` release/collar diagnostics, and enforced strict fail-closed
> discipline across every track without weakening any gate:
>
> - **Track A -- Zero-Lag Per-Muscle FISTA Smoothness, `nursery_v3_mars` Teacher & Gate 1 Pass (`45/48 = 93.75%`, `0.00 CU`, [`experiments/offworld_manip_sweep_m38.json`](../experiments/offworld_manip_sweep_m38.json)):**
>   Direct noise sweeps isolated the Mars `0.378 g + printed_polymer` neural
>   stability law (`loss_bal <= 2.5e-5` vs Earth surviving `4e-4`), showing why
>   M37's `nursery_v2_mars` (`trunk_du=0.1142`, `loss_bal=3.84e-4`) collapsed.
>   Extended `solve_fista_box_qp` (`tools/anthro/workbench_reach_qp.py`) for
>   per-actuator `reg_smooth` vectors, added opt-in `trunk_reg_smooth` (`208`
>   pure-trunk muscles, `0` leg muscles touched) to `UnweldedPickPlaceStepper`,
>   added `"nursery_v3_mars"` (`trunk_reg_smooth=8.0`, `place_off=(-0.009,
>   -0.006, 0.0)`, bit-exact invariance for `v1`/`nursery_v2`/`nursery_v2_mars`)
>   to `tools/anthro/sapling_planting_qp.py`, added `--mars-sapling-teacher-profile`
>   to `tools/anthro/offworld_manip_sweep.py`, and tuned off-world
>   `sapling_planting` Stage-1/2 lateral DART pushes to `6.0 / 8.0 N` in
>   `rl/distill_assembly_policy.py`. `nursery_v3_mars` slashed `bal_du`
>   **`3.10x`** (`0.0990 -> 0.0320`) and `trunk_du` **`3.88x`** (`0.1142 ->
>   0.0294`) and passed Gate 1 at **`45/48` (`93.75% >= 40/48`)** (`24/24`
>   `seed=36101`, `21/24` `seed=36201`, `3/3` canonical `2.591-2.606 mm`,
>   `median_peak_rb_n=56.45 N`, `100% <= 80 N`, `blocked_rejected=True`,
>   `limp_arrested=True`).
> - **Track B -- Multiplexed Colab T4 Mars `sapling_planting` Stage-1 GRU Probe (Honest Fail-Closed at Stage-1, `< 1.0 CU` Share):**
>   Executed 8 hybrid split-compute CUDA BPTT iterations (`Rounds 0, 1, 1b, 2, 3,
>   4, 5, 6`; local 12-core MuJoCo rollouts + multiplexed Colab T4 shared-GPU
>   BPTT `<= 1.33 GB` peak VRAM, session `m38-mars-sapling` stopped cleanly).
>   `nursery_v3_mars` cut Round-0 `loss_bal` **`3.34x`** vs M37 (`3.84e-4 ->
>   1.15e-4`). A 5-way causal muscle ablation on Round 1 isolated leg-gradient
>   starvation (`80` leg vs `210` trunk muscles; teacher legs kept the student
>   upright `1,652/1,652` steps at `min_pz=0.9452 m, tether=0.0 N`). Rescue
>   DAgger (`rescue_tilt_deg=8.0/9.0`) + balanced `leg_muscle_weight=2.5` +
>   clean-man filtering pushed survival to `k=472` (`+142 mm` clear lift in
>   Round 3) and achieved `ep0_leg_mse=3.13e-5`, `ep0_trunk_mse=3.42e-5`,
>   `loss_bal=1.38e-4`, `loss_man=1.02e-3` in Round 6, yet stayed `0/3` upright
>   (`0/3` hybrid canon). Round-6 two-way ablations confirmed both
>   `stu_bal+teach_man` (`k_teth=478`) and `teach_bal+stu_man` (`k_teth=451`)
>   still exit the narrow `0.378 g + printed_polymer` single-arm stability cone
>   around the `k=150..175` `glmin1_r` (`0.23 -> 1.00`) jump. Failed closed
>   honestly at Stage-1 (`0` Stage-2 CU wasted; `sapling_planting_mars` stays
>   on its verified `45/48` `nursery_v3_mars` QP reference).
> - **Track C -- Lunar `0.165 g` Soft-Unload & Steep-Bevel Collar Diagnostics (Honest Fail-Closed at `0.00 CU`):**
>   Pure-controller soft-unload (`lunar_v4`, `5/12` on `seed=36101`) and a
>   flush `mu=1.5` elastomer dock pad + steep `15 deg` slick-PETG 3-sided
>   collar (`bevel_v1`, `4/12`) stayed far below Gate 1 (`40/48`) because the
>   `-90 mm` overlapping dock leaves `69%` of the `260 mm` panel unconstrained
>   on `+X`. Failed closed honestly at `0.00 CU` without adding dead code to
>   `modular_plastic_assembly_qp.py`.
> - **Track D -- Cross-CPU Earth M30 & M35 Polishes (`0.00 CU`), Visual Verification & `41`-Module CI (`tests/test_anthro_m38.py`):**
>   Hardened both promoted Earth assembly GRUs via zero-CU bilateral-SVD ES +
>   parent-child SWA without weakening any gate: (1) Earth M30
>   `modular_plastic_assembly` GRU (`6,022,808 B`, `parity=5.14e-6 < 1e-5`,
>   `p03_1.01`) passes natively across `Zen` (`3/3`, `10/12`), `Haswell`
>   (`3/3`, `10/12`), and `SkylakeX` (`3/3`, `9/12`), all `upright_cos=0.99999`,
>   `0.0 N` tether, and `0` non-rubber contacts; and (2) Earth M35 hierarchical
>   2-skill `sapling_planting` GRU (`14,974,809 B`, `parity=3.07e-6 < 1e-5`)
>   passes natively across `Zen` (`3/3`, `10/12` `9001`, `8/12` `7777`),
>   `Haswell` (`3/3`, `10/12` `9001`, `8/12` `7777`), and `SkylakeX` (`3/3`,
>   `9/12` `9001`, `9/12` `7777`), all canonical `upright_cos=1.0`,
>   `crouch >= 13.99 mm`, `end_tilt <= 7.65 deg`, `0.0 N` tether, and `0`
>   non-rubber contacts. Visually verified the OSMesa
>   `lod1` 4-panel `nursery_v3_mars` strip (`2.59 mm`, `up=1.0`, `0.0 N` tether)
>   and registered `tests.test_anthro_m38` (`41` standalone stdlib modules;
>   `shard-4-m27-m28-m31-m33-m34-m38`), preserving all `11` promoted zero-QP
>   policies, `33` Studio presets, the `17`-clip `<= 250 KiB` showcase bundle,
>   and all simulation-only guardrails (`protective_functions_qualified: false`,
>   `BG-001..015` `UNRESOLVED`, `wood_used: false`, `bioprinted_skin_used: false`).

---

## Milestone 39: Dual-Arch Cross-CPU Tennis Promotion (`9/11` Cross-CPU Green), Fail-Closed Mars Sapling Stage-1 Probes & Lunar 4-Sided Printable Funnel Pocket -- Completed (Simulation Only)

> **Status (2027-01-02, Agent-Run, Simulation Only, `~6.5 CU` Total M39 Colab Spend / `4,163.31 CU` Closing Balance, `0` M39 Sessions Active):**
> In this personal hobby and learning repository developed with AI assistance
> (crediting `MyoHub/myo_sim 0.2.5`, Apache-2.0, and `MuJoCo 4.1.0`, Apache-2.0;
> distinct from owner-reviewed checks), Milestone 39 upgraded ES tooling for
> paired cross-CPU minimax hardening, promoted M28 `tennis_rally` natively
> across AMD/Intel CPUs (`9/11` promoted policies now cross-CPU green),
> closed out Mars `sapling_planting_mars` Stage-1 probes and Lunar
> `modular_plastic_assembly_moon` 4-sided funnel geometry under strict
> fail-closed gates, and registered `42` CI modules without weakening any gate:
>
> - **Track A -- Dual-Arch Cross-CPU ES (`rl/finetune_recurrent_es.py`), Promoted M28 `tennis_rally` (`9/11` Cross-CPU Green) & Honest M31/M32 Fail-Closed Diagnostics:**
>   Added `"tennis_rally"` ES support, `shared_model` worker reuse,
>   `--dual-arch-eval`, and `--dual-arch-train` (paired `Zen` + `SkylakeX`
>   minimax search). Promoted `trained_tennis_rally_gru_colab.json`
>   (`parity=4.07e-6 < 1e-5`) passes blind unseen `seed=9001` across **`Zen`
>   (`3/3`, `9/12`)**, **`Haswell` (`3/3`, `9/12`)**, and **`SkylakeX` (`3/3`,
>   `10/12`)** (`0.0 N` tether, `0` scrapes, `tests.test_anthro_m28` `7/7 OK`
>   on both `Zen` and `SkylakeX`). On M31 `pancake_cooking` and M32
>   `fruit_juicing`, dual-arch ES achieved `3/3` canonical across all three
>   CPUs, but `pancake_cooking` hit chaotic `< 4e-4` over-flip bifurcation
>   (`5/12` `SkylakeX` vs `8/12` `Zen`) and `fruit_juicing` Stage-1 `BASES2`
>   SWA (`7/12` `Zen`, `9/12` `SkylakeX`) stayed below `test_anthro_m32.py`'s
>   strict `12/12` per-trial invariant (`8/12` `Zen`, `9/12` `SkylakeX`); both
>   failed closed honestly with zero weakened tests and zero regressions on
>   the verified `SkylakeX`-passing baselines (tracked for future fresh
>   distillation in M40).
> - **Track B -- Mars `0.378 g` `sapling_planting_mars` Stage-1 Fail-Closed Gate (`~2.5 CU` GPU vs `15.00 CU` Cap):**
>   Added opt-in `reg_smooth` / `leg_reg_smooth` / `nursery_v4_mars` (`30/48`
>   Gate-1 ablation in [`experiments/offworld_manip_sweep_m39.json`](../experiments/offworld_manip_sweep_m39.json),
>   confirming M38 `nursery_v3_mars` `45/48` stays best). Five independent
>   Colab T4 Stage-1 distillation runs on `nursery_v3_mars` (including
>   full-batch `loss_bal=4.06e-5` extending `stu_both` to `k=1056/1652`,
>   5-round early-catch Mars Rescue DAgger, and 5-round `82,373`-sample
>   Markovian distillation) stayed `0/3` upright on float64 CPU and failed
>   closed honestly at Stage-1 (`0.00 CU` wasted on Stage-2).
> - **Track C -- Lunar `0.165 g` Non-Overlapping 4-Sided Printable Funnel Pocket (`lunar_pocket_v1` + `lunar_v4_pocket`, `0.00 CU` GPU):**
>   Added opt-in `scene_layout="lunar_pocket_v1"` (`310 mm` stage/slot
>   separation, 4-sided slick-PETG `mu=0.04` `22 deg / 45 mm` tapered funnel
>   over `mu=1.50` TPU elastomer floor), opt-in `"lunar_v4_pocket"`
>   (`v1`/`offworld_v2`/`lunar_v3` bit-exact untouched), and
>   `--moon-scene-layout` in `tools/anthro/offworld_manip_sweep.py`. Gate-1
>   receipt ([`experiments/offworld_manip_sweep_m39.json`](../experiments/offworld_manip_sweep_m39.json))
>   scored **`25/48` (`52.1%`)** (`16/24` `36101`, `9/24` `36201`), `2/3`
>   canon (`4.472 / 2.931 mm`), `median_xy_err_mm=4.691 mm`,
>   `blocked_rejected=True`, `limp_arrested=True` -> honest **Gate 1
>   fail-closed** (`< 40/48`, `0.00 CU` GPU).
> - **Track D -- Visual Inspection & `42`-Module CI (`tests/test_anthro_m39.py`):**
>   Visually verified `lod1` 4-panel rollout strips for promoted M28
>   `tennis_rally` GRU on `Zen` (`forehand_crosscourt_return`, landed
>   `(1.12, -5.60) m`, `0.0 N` tether) and Lunar `0.165 g` `lunar_pocket_v1`
>   + `lunar_v4_pocket` (`3.17 mm`, `0.0 N` tether), and registered
>   `tests.test_anthro_m39` (`42` standalone stdlib modules;
>   `shard-4-m27-m28-m31-m33-m34-m38-m39`), preserving all `11` promoted
>   zero-QP policies, `33` Studio presets, the `17`-clip `<= 250 KiB`
>   showcase bundle, and all simulation-only guardrails
>   (`protective_functions_qualified: false`, `BG-001..015` `UNRESOLVED`,
>   `wood_used: false`, `bioprinted_skin_used: false`).

---

## Compute & Verification Discipline

- **Hybrid Teacher + GPU RL Pipeline:** Continue using deterministic CPU QP
  teachers (`F0`-weighted clean `beta`-annealed DAgger) to bootstrap 416-muscle
  policies, followed by zero-copy `AnthroMJWarpVecEnv` GPU PPO fine-tuning on
  Colab A100/L4 GPUs in checkpointed `<= 45 min` segments.
- **Independent Float64 Gate:** Every candidate policy trained in float32
  MJWarp CUDA must pass independent float64 MuJoCo CPU verification
  (`rl/batch_rollout.py`, `rl/export_policy.py` stdlib-vs-NumPy `< 1e-5`,
  cross-covering & multi-gravity stress checks) before promotion into
  `robots/anthro-01/policies/`.
- **Credit & Provenance:** Anthro-01 musculoskeletal geometry builds on
  `MyoHub/myo_sim` (`myo-sim==0.2.5`, Apache-2.0) running on MuJoCo `4.1.0`
  (Apache-2.0) and `mujoco_warp 4.1.0`.
