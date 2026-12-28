"""Single-source-of-truth runtime task observation builders for zero-QP neural policies.

Shared by ``tools/anthro/export_showcase_clips.py`` and
``tools/anthro/studio/neural_task_controller.py`` so showcase motion-clip
recording and MuJoCo Studio zero-QP playback construct identical ``1531``-dim
task observations without drifting out of sync.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import math
from typing import Any


# Pure-stdlib mirrors of bimanual_tote_qp.DEFAULT_BIMANUAL_PHASE_STEPS and
# sapling_planting_qp.SAPLING_STAGE1_PHASE_STEPS / SAPLING_STAGE2_PHASES so
# horizon math works in zero-MuJoCo stdlib CI (cross-checked in MuJoCo tests).
_MODULAR_STAGE1_PHASE_STEPS: dict[str, int] = {
    "approach": 140,
    "pre_grasp": 80,
    "grasp_close": 118,
    "lift": 140,
    "hold": 60,
    "shift": 140,
    "lower": 130,
    "release": 85,
    "settle": 160,
}
_SAPLING_STAGE1_PHASE_STEPS: dict[str, int] = {
    "hover": 160,
    "pre_grasp": 140,
    "pinch_close": 160,
    "lift": 150,
    "hold": 50,
    "transport": 190,
    "place": 220,
}
_SAPLING_STAGE2_PHASE_DURATIONS_S: tuple[float, ...] = (0.85, 1.05, 1.45, 0.90, 1.25)


def default_modular_assembly_total_steps(*, gravity_g: float = 1.0) -> int:
    """Return the canonical Stage-1 modular assembly horizon in control steps."""
    g = float(gravity_g)
    use_grav_scale = abs(g - 1.0) > 1e-3
    cadence_bm = (
        min(1.75, 1.0 / math.sqrt(max(0.25, g))) if use_grav_scale else 1.0
    )
    bm_steps = {
        k: int(round(int(v) * cadence_bm))
        for k, v in _MODULAR_STAGE1_PHASE_STEPS.items()
    }
    bm_steps["settle"] = max(int(bm_steps.get("settle", 90)), 140)
    return sum(int(v) for v in bm_steps.values()) + 40


def default_sapling_planting_handoff_step(*, gravity_g: float = 1.0) -> int:
    """Return the canonical sapling planting Stage-1->Stage-2 handoff step."""
    use_grav_scale = abs(float(gravity_g) - 1.0) > 1e-3
    cadence = 1.60 if use_grav_scale else 1.0
    s1_steps = {
        k: int(round(int(v) * cadence))
        for k, v in _SAPLING_STAGE1_PHASE_STEPS.items()
    }
    if use_grav_scale:
        s1_steps["hold"] = 20
    return sum(int(v) for v in s1_steps.values())


def default_sapling_planting_total_steps(*, gravity_g: float = 1.0) -> int:
    """Return the canonical sapling planting horizon in control steps."""
    use_grav_scale = abs(float(gravity_g) - 1.0) > 1e-3
    s2_scale = 1.25 if use_grav_scale else 1.0
    s2_steps = int(
        round(sum(float(d) * s2_scale for d in _SAPLING_STAGE2_PHASE_DURATIONS_S) / 0.01)
    )
    return default_sapling_planting_handoff_step(gravity_g=gravity_g) + s2_steps + 30


class AssemblyObsBuilder:
    """Builds 1531-dim assembly/planting observations with scrub-safe state capture."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        task: str = "modular_plastic_assembly",
        gravity_g: float = 1.0,
        total_steps: int | None = None,
    ) -> None:
        import mujoco

        from tools.anthro import modular_plastic_assembly_qp as mpa, sapling_planting_qp as spp

        if task not in ("modular_plastic_assembly", "sapling_planting"):
            raise ValueError(f"Unsupported assembly task {task!r}")
        self.task = str(task)
        self.gravity_g = float(gravity_g)
        self.pelvis_id = int(model.body("pelvis").id)
        if self.task == "modular_plastic_assembly":
            self.primary_bid = int(model.body(mpa.PANEL_BODY_NAME).id)
            self.target_sid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, mpa.JIG_SLOT_SITE)
            )
            self.total_steps = (
                int(total_steps)
                if total_steps is not None
                else default_modular_assembly_total_steps(gravity_g=self.gravity_g)
            )
        else:
            self.primary_bid = int(model.body(spp.SAPLING_BODY_NAME).id)
            self.target_sid = int(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, spp.PLANTER_CAVITY_SITE)
            )
            self.total_steps = (
                int(total_steps)
                if total_steps is not None
                else default_sapling_planting_total_steps(gravity_g=self.gravity_g)
            )
        self.target_xyz = data_ref.site_xpos[self.target_sid].copy()

    def reset(self, model: Any, data: Any) -> None:
        del model
        self.target_xyz = data.site_xpos[self.target_sid].copy()

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        from rl import assembly_env as aenv
        from tools.anthro import stand_balance_qp as sbq

        prog = float(ctrl_step) / float(max(1, int(self.total_steps) - 1))
        pz = float(data.body(self.pelvis_id).xpos[2])
        tilt_norm = sbq.compute_pelvis_tilt_deg(data, self.pelvis_id) / 45.0
        return aenv.extract_assembly_obs(
            model,
            data,
            task=self.task,
            primary_bid=self.primary_bid,
            target_xyz=self.target_xyz,
            monitor=monitor,
            secondary_metric=(pz, tilt_norm),
            gravity_g=self.gravity_g,
            progress_norm=prog,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "target_xyz": self.target_xyz.copy(),
            "gravity_g": float(self.gravity_g),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.target_xyz = state["target_xyz"].copy()
        self.gravity_g = float(state["gravity_g"])
        self.total_steps = int(state["total_steps"])


class LaundryObsBuilder:
    """Builds 1531-dim laundry handling observations with scrub-safe state capture."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        garment_tier: str = "hinged_garment",
        total_steps: int = 1120,
    ) -> None:
        import mujoco

        from tools.anthro import laundry_handling_qp as lhq

        self.task = "laundry_handling"
        self.garment_tier = str(garment_tier)
        self.total_steps = int(total_steps)
        self.panel_bids = tuple(
            int(model.body(nm).id) for nm in lhq.GARMENT_PANEL_BODIES
        )
        self.primary_bid = self.panel_bids[0]
        self.hinge_qadrs = tuple(
            int(
                model.jnt_qposadr[
                    int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm))
                ]
            )
            for nm in lhq.FOLD_HINGE_NAMES
        )
        init_gm = lhq._measure_garment_geometry(
            model, data_ref, garment_tier=self.garment_tier, panel_bids=self.panel_bids
        )
        self.init_area = max(float(init_gm["area_m2"]), 1e-6)
        self.last_gm: dict[str, float] = dict(init_gm)

    def reset(self, model: Any, data: Any) -> None:
        from tools.anthro import laundry_handling_qp as lhq

        init_gm = lhq._measure_garment_geometry(
            model, data, garment_tier=self.garment_tier, panel_bids=self.panel_bids
        )
        self.init_area = max(float(init_gm["area_m2"]), 1e-6)
        self.last_gm = dict(init_gm)

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        from rl import domestic_env as denv
        from tools.anthro import laundry_handling_qp as lhq

        prog = float(ctrl_step) / float(max(1, int(self.total_steps)))
        cur_gm = lhq._measure_garment_geometry(
            model, data, garment_tier=self.garment_tier, panel_bids=self.panel_bids
        )
        self.last_gm = dict(cur_gm)
        h_vals = tuple(float(data.qpos[q]) / math.pi for q in self.hinge_qadrs)
        return denv.extract_domestic_obs(
            model,
            data,
            task="laundry_handling",
            primary_bid=self.primary_bid,
            monitor=monitor,
            primary_state_vec=(float(h_vals[0]), float(h_vals[1]), float(h_vals[2])),
            task_metric_vec=(
                float(cur_gm["area_m2"]) / self.init_area,
                float(cur_gm["in_basket_fraction"]),
                float(cur_gm["min_z_m"]),
            ),
            hazard_signal=0.0,
            progress_norm=prog,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "init_area": float(self.init_area),
            "last_gm": dict(self.last_gm),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.init_area = float(state["init_area"])
        self.last_gm = dict(state["last_gm"])
        self.total_steps = int(state["total_steps"])


class PancakeObsBuilder:
    """Builds 1531-dim pancake cooking observations with scrub-safe cook timers."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        flip_target: str = "plate",
        total_steps: int = 1150,
    ) -> None:
        import mujoco

        from tools.anthro import pancake_cooking_qp as pcq

        del data_ref
        self.task = "pancake_cooking"
        self.flip_target = str(flip_target)
        self.total_steps = int(total_steps)
        self.primary_bid = int(model.body(pcq.PANCAKE_BODY_NAME).id)
        self.pk_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.PANCAKE_GEOM_NAME))
        self.hot_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, pcq.GRIDDLE_HOT_GEOM))
        self.side_a_s = 0.0
        self.side_b_s = 0.0
        self.hot_contacts = 0
        self._last_sim_t = 0.0

    def reset(self, model: Any, data: Any) -> None:
        del model
        self.side_a_s = 0.0
        self.side_b_s = 0.0
        self.hot_contacts = 0
        self._last_sim_t = float(data.time)

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        from rl import domestic_env as denv
        from tools.anthro import pancake_cooking_qp as pcq

        dt = max(0.0, float(data.time) - self._last_sim_t)
        self._last_sim_t = float(data.time)
        ppos = data.body(self.primary_bid).xpos
        pk_up = data.body(self.primary_bid).xmat.reshape(3, 3)[:, 2]
        gx, gy = pcq.GRIDDLE_CENTER_XY
        on_griddle = False
        for cid in range(int(data.ncon)):
            con = data.contact[cid]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.pk_gid and g2 == self.hot_gid) or (
                g2 == self.pk_gid and g1 == self.hot_gid
            ):
                on_griddle = True
                break
        if not on_griddle:
            on_griddle = (
                math.hypot(float(ppos[0]) - gx, float(ppos[1]) - gy) <= 0.135
                and abs(float(ppos[2]) - (pcq.GRIDDLE_SURFACE_Z + pcq.PANCAKE_HALF_H_M)) <= 0.025
            )
        if on_griddle and dt > 0.0:
            if float(pk_up[2]) > 0.85:
                self.side_a_s += dt
            elif float(pk_up[2]) < -0.85:
                self.side_b_s += dt

        prog = float(ctrl_step) / float(max(1, int(self.total_steps)))
        return denv.extract_domestic_obs(
            model,
            data,
            task="pancake_cooking",
            primary_bid=self.primary_bid,
            monitor=monitor,
            primary_state_vec=(float(pk_up[0]), float(pk_up[1]), float(pk_up[2])),
            task_metric_vec=(
                self.side_a_s / 2.0,
                self.side_b_s / 2.0,
                1.0 if self.flip_target == "griddle" else 0.0,
            ),
            hazard_signal=float(self.hot_contacts > 0),
            progress_norm=prog,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "side_a_s": float(self.side_a_s),
            "side_b_s": float(self.side_b_s),
            "hot_contacts": int(self.hot_contacts),
            "last_sim_t": float(self._last_sim_t),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.side_a_s = float(state["side_a_s"])
        self.side_b_s = float(state["side_b_s"])
        self.hot_contacts = int(state["hot_contacts"])
        self._last_sim_t = float(state["last_sim_t"])
        self.total_steps = int(state["total_steps"])


class FruitJuicingObsBuilder:
    """Builds 1531-dim fruit juicing observations with scrub-safe juice yield state."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        total_steps: int = 1860,
    ) -> None:
        import mujoco

        from tools.anthro import fruit_juicing_qp as fjq

        del data_ref
        self.task = "fruit_juicing"
        self.total_steps = int(total_steps)
        self.primary_bid = int(model.body(fjq.FRUIT_BODY_NAME).id)
        self.fruit_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.FRUIT_GEOM_NAME)
        )
        self.plunger_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fjq.JUICER_PLUNGER_GEOM)
        )
        self.cup_sid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "juicer_press_cup_site")
        )
        lever_jid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, fjq.JUICER_LEVER_JOINT)
        )
        self.lever_qadr = int(model.jnt_qposadr[lever_jid])
        self.juice_ml = 0.0
        self.pinches = 0
        self._last_sim_t = 0.0

    def reset(self, model: Any, data: Any) -> None:
        del model
        self.juice_ml = 0.0
        self.pinches = 0
        self._last_sim_t = float(data.time)

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        import mujoco
        import numpy as np

        from rl import domestic_env as denv
        from tools.anthro import compose_anthro_scene, fruit_juicing_qp as fjq

        dt = max(0.0, float(data.time) - self._last_sim_t)
        self._last_sim_t = float(data.time)
        f_xyz = data.body(self.primary_bid).xpos
        f_up = data.body(self.primary_bid).xmat.reshape(3, 3)[:, 2]
        f_center = f_xyz + fjq.FRUIT_HALF_CYL_M * f_up
        cup_xy = data.site_xpos[self.cup_sid][:2]
        in_cup = (
            math.hypot(float(f_center[0] - cup_xy[0]), float(f_center[1] - cup_xy[1])) < 0.088
            and (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.030)
            <= float(f_center[2])
            <= (compose_anthro_scene.WORKBENCH_SURFACE_Z + 0.185)
        )
        if in_cup and dt > 0.0:
            fbuf = np.zeros(6, dtype=np.float64)
            crush = 0.0
            for cid in range(int(data.ncon)):
                con = data.contact[cid]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == self.plunger_gid and g2 == self.fruit_gid) or (
                    g2 == self.plunger_gid and g1 == self.fruit_gid
                ):
                    fbuf.fill(0.0)
                    mujoco.mj_contactForce(model, data, cid, fbuf)
                    crush += abs(float(fbuf[0]))
            if crush > fjq.CRUSH_FORCE_THRESHOLD_N:
                self.juice_ml = min(
                    fjq.MAX_CITRUS_YIELD_ML,
                    self.juice_ml
                    + fjq.YIELD_ML_PER_NS * (crush - fjq.CRUSH_FORCE_THRESHOLD_N) * dt,
                )

        prog = float(ctrl_step) / float(max(1, int(self.total_steps)))
        return denv.extract_domestic_obs(
            model,
            data,
            task="fruit_juicing",
            primary_bid=self.primary_bid,
            monitor=monitor,
            primary_state_vec=(float(f_up[0]), float(f_up[1]), float(f_up[2])),
            task_metric_vec=(float(data.qpos[self.lever_qadr]), self.juice_ml / 50.0, 0.0),
            hazard_signal=float(self.pinches > 0),
            progress_norm=prog,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "juice_ml": float(self.juice_ml),
            "pinches": int(self.pinches),
            "last_sim_t": float(self._last_sim_t),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.juice_ml = float(state["juice_ml"])
        self.pinches = int(state["pinches"])
        self._last_sim_t = float(state["last_sim_t"])
        self.total_steps = int(state["total_steps"])


class TennisObsBuilder:
    """Builds 1531-dim tennis rally observations with scrub-safe launch tracking."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        launch_time_s: float = 0.80,
        total_steps: int = 350,
    ) -> None:
        import mujoco
        from tools.anthro import tennis_rally_qp as tr

        del data_ref
        self.task = "tennis_rally"
        self.launch_time_s = float(launch_time_s)
        self.total_steps = int(total_steps)
        self.ball_bid = int(model.body(tr.TENNIS_BALL_BODY_NAME).id)
        bjid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tennis_ball_freejoint")
        )
        self.ball_vadr = int(model.jnt_dofadr[bjid]) if bjid >= 0 else -1
        self._launched = False
        self.ball_contacted = False

    def reset(self, model: Any, data: Any) -> None:
        del model, data
        self._launched = False
        self.ball_contacted = False

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        del ctrl_step
        from rl import sports_env as senv

        if float(data.time) >= self.launch_time_s - 1e-6:
            self._launched = True
        if self._launched and self.ball_vadr >= 0:
            if float(data.qvel[self.ball_vadr + 1]) < -0.5:
                self.ball_contacted = True
        return senv.extract_sports_obs(
            model,
            data,
            task="tennis_rally",
            ball_bid=self.ball_bid,
            monitor=monitor,
            phase_code=0.5 if self._launched else 0.0,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "launch_time_s": float(self.launch_time_s),
            "launched": bool(self._launched),
            "ball_contacted": bool(self.ball_contacted),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.launch_time_s = float(state["launch_time_s"])
        self._launched = bool(state["launched"])
        self.ball_contacted = bool(state.get("ball_contacted", False))
        self.total_steps = int(state["total_steps"])


class SoccerGoalieObsBuilder:
    """Builds 1531-dim soccer goalie observations with scrub-safe launch tracking."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        launch_time_s: float = 0.55,
        total_steps: int = 320,
    ) -> None:
        import mujoco
        from tools.anthro import soccer_goalie_qp as sg

        del data_ref
        self.task = "soccer_goalie"
        self.launch_time_s = float(launch_time_s)
        self.total_steps = int(total_steps)
        self.ball_bid = int(model.body(sg.BALL_BODY_NAME).id)
        self.ball_gid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, sg.BALL_GEOM_NAME)
        )
        bjid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "soccer_ball_freejoint")
        )
        self.ball_vadr = int(model.jnt_dofadr[bjid]) if bjid >= 0 else -1
        self._humanoid_bodies = frozenset(range(1, min(104, int(model.nbody))))
        self._launched = False
        self.ball_contacted = False
        self.ball_tracking = False

    def reset(self, model: Any, data: Any) -> None:
        del model, data
        self._launched = False
        self.ball_contacted = False
        self.ball_tracking = False

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        del ctrl_step
        import mujoco
        import numpy as np
        from rl import sports_env as senv

        if float(data.time) >= self.launch_time_s - 1e-6:
            self._launched = True
        if self._launched:
            if not self.ball_contacted and self.ball_gid >= 0:
                fbuf = np.zeros(6, dtype=np.float64)
                for cid in range(int(data.ncon)):
                    con = data.contact[cid]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if g1 != self.ball_gid and g2 != self.ball_gid:
                        continue
                    ob = int(model.geom_bodyid[g2 if g1 == self.ball_gid else g1])
                    if ob in self._humanoid_bodies:
                        fbuf.fill(0.0)
                        mujoco.mj_contactForce(model, data, cid, fbuf)
                        if abs(float(fbuf[0])) > 1e-3:
                            self.ball_contacted = True
                            break
            vy = float(data.qvel[self.ball_vadr + 1]) if self.ball_vadr >= 0 else 0.0
            by = float(data.body(self.ball_bid).xpos[1])
            if not self.ball_contacted and by > -1.2 and vy < 0.5:
                self.ball_contacted = True
            self.ball_tracking = bool((not self.ball_contacted) and vy > 0.6)
        return senv.extract_sports_obs(
            model,
            data,
            task="soccer_goalie",
            ball_bid=self.ball_bid,
            monitor=monitor,
            phase_code=0.5 if self._launched else 0.0,
        )

    def capture_state(self) -> dict[str, Any]:
        return {
            "launch_time_s": float(self.launch_time_s),
            "launched": bool(self._launched),
            "ball_contacted": bool(self.ball_contacted),
            "ball_tracking": bool(self.ball_tracking),
            "total_steps": int(self.total_steps),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.launch_time_s = float(state["launch_time_s"])
        self._launched = bool(state["launched"])
        self.ball_contacted = bool(state.get("ball_contacted", False))
        self.ball_tracking = bool(state.get("ball_tracking", False))
        self.total_steps = int(state["total_steps"])


class BipedalObsBuilder:
    """Builds canonical 1515-dim bipedal gait observations with scrub-safe state."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        gait_period_s: float = 7.2,
        frame_skip: int = 5,
        total_steps: int = 720,
    ) -> None:
        self.task = "bipedal_step"
        self.gait_period_s = float(gait_period_s)
        self.frame_skip = max(1, int(frame_skip))
        self.dt_ctrl = float(model.opt.timestep) * float(self.frame_skip)
        self.total_steps = int(total_steps)
        self.pelvis_id = int(model.body("pelvis").id)
        self.r_foot_id = int(model.body("calcn_r").id)
        self.l_foot_id = int(model.body("calcn_l").id)
        self.pelvis_y0 = float(data_ref.body(self.pelvis_id).xpos[1])
        self.com_y0 = float(data_ref.body("Full Body").subtree_com[1])
        self.r_foot_z0 = float(data_ref.body(self.r_foot_id).xpos[2])
        self.l_foot_z0 = float(data_ref.body(self.l_foot_id).xpos[2])

    def reset(self, model: Any, data: Any) -> None:
        del model
        self.pelvis_y0 = float(data.body(self.pelvis_id).xpos[1])
        self.com_y0 = float(data.body("Full Body").subtree_com[1])
        self.r_foot_z0 = float(data.body(self.r_foot_id).xpos[2])
        self.l_foot_z0 = float(data.body(self.l_foot_id).xpos[2])

    def build(self, model: Any, data: Any, monitor: Any, ctrl_step: int) -> Any:
        from rl.distill_qp_policy import extract_anthro_obs

        del monitor
        phase = ((float(ctrl_step) * self.dt_ctrl) / self.gait_period_s) % 1.0
        return extract_anthro_obs(model, data, phase=phase)

    def capture_state(self) -> dict[str, Any]:
        return {
            "gait_period_s": float(self.gait_period_s),
            "dt_ctrl": float(self.dt_ctrl),
            "total_steps": int(self.total_steps),
            "pelvis_y0": float(self.pelvis_y0),
            "com_y0": float(self.com_y0),
            "r_foot_z0": float(self.r_foot_z0),
            "l_foot_z0": float(self.l_foot_z0),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.gait_period_s = float(state["gait_period_s"])
        self.dt_ctrl = float(state["dt_ctrl"])
        self.total_steps = int(state["total_steps"])
        self.pelvis_y0 = float(state["pelvis_y0"])
        self.com_y0 = float(state["com_y0"])
        self.r_foot_z0 = float(state["r_foot_z0"])
        self.l_foot_z0 = float(state["l_foot_z0"])


def make_task_obs_builder(
    task: str,
    model: Any,
    data_ref: Any,
    *,
    gravity_g: float = 1.0,
    total_steps: int | None = None,
) -> Any:
    """Create the matching runtime observation builder for ``task``."""
    if task in ("modular_plastic_assembly", "sapling_planting"):
        return AssemblyObsBuilder(
            model, data_ref, task=task, gravity_g=gravity_g, total_steps=total_steps
        )
    if task == "laundry_handling":
        return LaundryObsBuilder(
            model,
            data_ref,
            garment_tier="hinged_garment",
            total_steps=1120 if total_steps is None else int(total_steps),
        )
    if task == "pancake_cooking":
        return PancakeObsBuilder(
            model,
            data_ref,
            flip_target="plate",
            total_steps=1150 if total_steps is None else int(total_steps),
        )
    if task == "fruit_juicing":
        return FruitJuicingObsBuilder(
            model,
            data_ref,
            total_steps=1860 if total_steps is None else int(total_steps),
        )
    if task == "tennis_rally":
        return TennisObsBuilder(
            model,
            data_ref,
            launch_time_s=0.80,
            total_steps=350 if total_steps is None else int(total_steps),
        )
    if task == "soccer_goalie":
        return SoccerGoalieObsBuilder(
            model,
            data_ref,
            launch_time_s=0.55,
            total_steps=320 if total_steps is None else int(total_steps),
        )
    if task == "bipedal_step":
        return BipedalObsBuilder(
            model,
            data_ref,
            gait_period_s=7.2,
            total_steps=720 if total_steps is None else int(total_steps),
        )
    raise ValueError(f"Unsupported neural task obs builder: {task!r}")
