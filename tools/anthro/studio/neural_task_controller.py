"""MuJoCo Studio zero-QP neural task controller with scrub/resume hidden-state parity.

Wraps promoted ``humanoid-robotics/anthro-recurrent-policy/1`` (and stateless
``anthro-policy/1``) task policies inside the exact ``reset`` / ``compute_ctrl`` /
``capture_state`` / ``restore_state`` protocol expected by
``tools/anthro/studio/sim_plugin.py`` so MuJoCo Studio executes zero-QP recurrent
GRU policies directly with ``<= 1e-12`` ``SimHistory`` scrub/resume parity.

Strictly simulation-only (``simulation_only: true``,
``physical_operation_authorized: false``, ``manufacturing_release: false``,
``protective_functions_qualified: false``, ``BG-001..015`` UNRESOLVED).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rl import neural_obs, recurrent_actor as ra
from rl.export_policy import ACTION_DIM

PROMOTED_STUDIO_NEURAL_POLICIES: dict[str, str] = {
    "modular_plastic_assembly": (
        "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_gru_colab.json"
    ),
    "modular_plastic_assembly_mars": (
        "robots/anthro-01/policies/assembly/trained_modular_plastic_assembly_mars_gru_colab.json"
    ),
    "sapling_planting": (
        "robots/anthro-01/policies/assembly/trained_sapling_planting_gru_colab.json"
    ),
    "laundry_handling": (
        "robots/anthro-01/policies/domestic/trained_laundry_handling_gru_colab.json"
    ),
    "pancake_cooking": (
        "robots/anthro-01/policies/domestic/trained_pancake_cooking_gru_colab.json"
    ),
    "fruit_juicing": (
        "robots/anthro-01/policies/domestic/trained_fruit_juicing_gru_colab.json"
    ),
    "bipedal_step": (
        "robots/anthro-01/policies/trained_bipedal_step_gru_colab.json"
    ),
    "bipedal_step_mars": (
        "robots/anthro-01/policies/trained_bipedal_step_mars_gru_colab.json"
    ),
    "bipedal_step_moon": (
        "robots/anthro-01/policies/trained_bipedal_step_moon_gru_colab.json"
    ),
    "tennis_rally": (
        "robots/anthro-01/policies/sports/trained_tennis_rally_gru_colab.json"
    ),
    "soccer_goalie": (
        "robots/anthro-01/policies/sports/trained_soccer_goalie_colab.json"
    ),
}


class NeuralTaskController:
    """Zero-QP task controller wrapping a compiled recurrent GRU (or MLP) policy."""

    def __init__(
        self,
        model: Any,
        data_ref: Any,
        *,
        task: str,
        policy_path: Path,
        gravity_g: float = 1.0,
        total_steps: int | None = None,
    ) -> None:
        raw_text = policy_path.read_text(encoding="ascii")
        policy = json.loads(raw_text)
        if policy.get("simulation_only") is not True:
            raise ValueError(f"Policy {policy_path.name} missing simulation_only=True")

        self.task = str(task)
        self.policy_path = policy_path
        self.policy_schema = str(policy.get("schema", ""))
        self.policy_quality = str(
            policy.get("policy_quality", policy.get("quality", "neural_policy"))
        )
        if self.task == "sapling_planting":
            from tools.anthro import sapling_planting_qp as spp

            self.sapling_scene_layout = spp.sapling_scene_layout_from_policy(policy)
        else:
            self.sapling_scene_layout = "v1"
        self.is_recurrent = bool(ra.is_recurrent_policy(policy))
        self.is_hierarchical = bool(ra.is_hierarchical_recurrent_policy(policy))
        self.controller_kind = (
            "neural_hierarchical_gru"
            if self.is_hierarchical
            else ("neural_gru" if self.is_recurrent else "neural_mlp")
        )
        self.compiled = ra.compile_any_policy_numpy(policy)
        self.obs_builder = neural_obs.make_task_obs_builder(
            self.task,
            model,
            data_ref,
            gravity_g=gravity_g,
            total_steps=total_steps,
        )
        self._step_count = 0
        self.last_info: dict[str, Any] = {
            "phase": "neural_ready",
            "stage": self.controller_kind,
            "controller_kind": self.controller_kind,
            "policy_quality": self.policy_quality,
            "ctrl_step": 0,
            "progress_norm": 0.0,
        }

    def reset(
        self,
        tonic_level: float = 0.05,
        sim_time: float = 0.0,
        *,
        tonic: float | None = None,
        model: Any = None,
        data: Any = None,
    ) -> None:
        del tonic_level, sim_time, tonic
        ra.reset_any_policy_numpy(self.compiled)
        if data is not None and (model is not None or self.task == "bipedal_step"):
            self.obs_builder.reset(model, data)
        self._step_count = 0
        self.last_info = {
            "phase": "neural_ready",
            "step_phase": "neural_ready",
            "stage": self.controller_kind,
            "controller_kind": self.controller_kind,
            "policy_quality": self.policy_quality,
            "ctrl_step": 0,
            "progress_norm": 0.0,
        }

    def compute_ctrl(
        self,
        model: Any,
        data: Any,
        *,
        monitor: Any = None,
        ctrl_step: int | None = None,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del dt_ctrl
        k = self._step_count if ctrl_step is None else int(ctrl_step)
        obs = self.obs_builder.build(model, data, monitor, k)
        active_skill = (
            str(self.compiled.active_skill) if self.is_hierarchical else None
        )
        u_raw = ra.step_any_policy_numpy(self.compiled, obs)
        ctrl = np.clip(
            np.asarray(u_raw[:ACTION_DIM], dtype=np.float64),
            0.0,
            1.0,
        )
        self._step_count = k + 1
        denom = max(1, int(self.obs_builder.total_steps) - 1)
        prog = min(1.0, max(0.0, float(k) / float(denom)))
        info: dict[str, Any] = {
            "phase": f"neural_{int(round(prog * 100.0)):03d}%",
            "stage": self.controller_kind,
            "controller_kind": self.controller_kind,
            "policy_quality": self.policy_quality,
            "ctrl_step": int(k),
            "progress_norm": round(prog, 4),
        }
        if self.is_hierarchical:
            info["active_skill"] = str(active_skill)
            info["handoff_step"] = int(self.compiled.handoff_step)
        if self.task == "tennis_rally":
            info["stroke_side"] = "forehand"
            info["ball_contacted"] = bool(
                getattr(self.obs_builder, "ball_contacted", False)
            )
        if self.task == "soccer_goalie":
            info["ball_contacted"] = bool(
                getattr(self.obs_builder, "ball_contacted", False)
            )
            info["ball_tracking"] = bool(
                getattr(self.obs_builder, "ball_tracking", False)
            )
        if self.task == "bipedal_step":
            pel_y = float(data.body(self.obs_builder.pelvis_id).xpos[1])
            com_y = float(data.body("Full Body").subtree_com[1])
            r_z = float(data.body(self.obs_builder.r_foot_id).xpos[2])
            l_z = float(data.body(self.obs_builder.l_foot_id).xpos[2])
            r_x = float(data.body(self.obs_builder.r_foot_id).xpos[0])
            l_x = float(data.body(self.obs_builder.l_foot_id).xpos[0])
            r_clr = max(0.0, (r_z - self.obs_builder.r_foot_z0) * 1000.0)
            l_clr = max(0.0, (l_z - self.obs_builder.l_foot_z0) * 1000.0)
            info.update(
                {
                    "step_phase": f"neural_gait_{int(round(prog * 100.0)):03d}%",
                    "step_index": int(min(4, int(prog * 4.0))),
                    "completed_steps": int(min(4, int(prog * 4.0))),
                    "support_leg": "left" if r_clr >= l_clr else "right",
                    "swing_leg": "right" if r_clr >= l_clr else "left",
                    "r_foot_clearance_mm": round(r_clr, 2),
                    "l_foot_clearance_mm": round(l_clr, 2),
                    "swing_foot_clearance_mm": round(max(r_clr, l_clr), 2),
                    "forward_progress_m": round(self.obs_builder.pelvis_y0 - pel_y, 4),
                    "com_forward_progress_m": round(self.obs_builder.com_y0 - com_y, 4),
                    "stance_width_mm": round(abs(r_x - l_x) * 1000.0, 2),
                }
            )
        self.last_info = info
        return ctrl, dict(self.last_info)

    @property
    def last_step_info(self) -> dict[str, Any]:
        """Alias for ``UnweldedBipedalStepController.last_step_info`` telemetry sync."""
        return self.last_info

    def step_at(
        self,
        model: Any,
        data: Any,
        ctrl_step: int,
        dt_ctrl: float = 0.01,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Drop-in ``UnweldedBipedalStepController.step_at`` adapter."""
        return self.compute_ctrl(model, data, ctrl_step=ctrl_step, dt_ctrl=dt_ctrl)

    def resync_from_data(
        self,
        model: Any,
        data: Any,
        *,
        global_ctrl_step: int = 0,
    ) -> None:
        del model, data
        self._step_count = int(global_ctrl_step)

    def capture_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "step_count": int(self._step_count),
            "obs_state": self.obs_builder.capture_state(),
            "last_info": dict(self.last_info),
        }
        if self.is_recurrent:
            state["policy_state"] = self.compiled.capture_state()
        return state

    def restore_state(self, state: dict[str, Any]) -> None:
        self._step_count = int(state["step_count"])
        self.obs_builder.restore_state(state["obs_state"])
        self.last_info = dict(state["last_info"])
        if self.is_recurrent:
            if "policy_state" in state:
                self.compiled.restore_state(state["policy_state"])
            elif "h_bal" in state and "h_man" in state:
                self.compiled.restore_state((state["h_bal"], state["h_man"]))
