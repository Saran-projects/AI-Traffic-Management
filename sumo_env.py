#!/usr/bin/env python3
"""
sumo_env.py
SUMO / TraCI Gym-like environment for a single junction (helper).
- Enforces speedMode=0 for vehicles (so they stop at red)
- Provides rich per-lane observations
"""
import random
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import traci
except Exception:
    traci = None

import numpy as np


class SumEnv:
    def __init__(
        self,
        sumo_cfg: str,
        tls_id: str,
        step_length: float = 1.0,
        gui: bool = False,
        max_episode_steps: int = 3600,
        switch_penalty: float = 0.0,
        seed: Optional[int] = None,
    ):
        if traci is None:
            raise ImportError("traci not available. Install SUMO python bindings.")
        self.sumo_cfg = sumo_cfg
        self.tls_id = tls_id
        self.step_length = float(step_length)
        self.gui = bool(gui)
        self.max_episode_steps = int(max_episode_steps)
        self.switch_penalty = float(switch_penalty)

        # runtime state
        self._step_count = 0
        self._episode_rewards: List[float] = []
        self._current_phase = None
        self._last_switch_time = 0.0

        # TLS info (filled after SUMO start)
        self._phases = None
        self._controlled_lanes = None

        # obs/action sizes
        self.obs_dim = None
        self.action_size = None

        # seen vehicles to avoid repeating setSpeedMode calls
        self._seen_vehicles = set()

        # seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    # -------------------------
    # SUMO lifecycle
    # -------------------------
    def _start_sumo(self):
        sumo_bin = "sumo-gui" if self.gui else "sumo"
        cmd = [sumo_bin, "-c", self.sumo_cfg, "--step-length", str(self.step_length), "--quit-on-end", "false", "--start"]
        if not self.gui:
            cmd += ["--no-warnings", "true", "--log", "none"]
        traci.start(cmd)
        self._init_tls_info()
        # set speedMode for any vehicles present at startup
        self._discover_and_set_speedmode()

    def _init_tls_info(self):
        logics = traci.trafficlight.getAllProgramLogics(self.tls_id)
        if not logics:
            raise RuntimeError(f"No program logic found for TLS '{self.tls_id}'")
        program = logics[0]
        self._phases = program.getPhases()
        controlled = traci.trafficlight.getControlledLanes(self.tls_id)
        self._controlled_lanes = sorted(list(dict.fromkeys(controlled)))
        per_lane_features = 4
        self.obs_dim = len(self._controlled_lanes) * per_lane_features + 2
        self.action_size = len(self._phases)
        try:
            self._current_phase = traci.trafficlight.getPhase(self.tls_id)
        except Exception:
            self._current_phase = 0
        self._last_switch_time = 0.0

    def _discover_and_set_speedmode(self):
        try:
            for vid in traci.vehicle.getIDList():
                try:
                    traci.vehicle.setSpeedMode(vid, 0)
                    self._seen_vehicles.add(vid)
                except Exception:
                    pass
        except Exception:
            pass

    def _ensure_vehicles_speedmode(self):
        try:
            for vid in traci.vehicle.getIDList():
                if vid not in self._seen_vehicles:
                    try:
                        traci.vehicle.setSpeedMode(vid, 0)
                        self._seen_vehicles.add(vid)
                    except Exception:
                        pass
        except Exception:
            pass

    # -------------------------
    # RL API
    # -------------------------
    def reset(self) -> np.ndarray:
        try:
            traci.close()
        except Exception:
            pass
        self._seen_vehicles.clear()
        self._start_sumo()
        self._step_count = 0
        self._episode_rewards = []
        self._last_switch_time = 0.0
        try:
            self._current_phase = traci.trafficlight.getPhase(self.tls_id)
        except Exception:
            self._current_phase = 0
        # warmup 1 step so vehicles load
        self._ensure_vehicles_speedmode()
        traci.simulationStep()
        self._last_switch_time += traci.simulation.getDeltaT()
        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        assert 0 <= action < self.action_size
        prev_phase = self._current_phase
        if action != prev_phase:
            traci.trafficlight.setPhase(self.tls_id, int(action))
            self._current_phase = int(action)
            switch_pen = self.switch_penalty
            self._last_switch_time = 0.0
        else:
            switch_pen = 0.0

        sim_steps = max(1, int(round(self.step_length / traci.simulation.getDeltaT())))
        for _ in range(sim_steps):
            self._ensure_vehicles_speedmode()
            traci.simulationStep()
            self._last_switch_time += traci.simulation.getDeltaT()

        self._step_count += 1
        reward = self._compute_reward() - switch_pen
        self._episode_rewards.append(float(reward))
        obs = self._get_observation()
        done = self._step_count >= self.max_episode_steps
        info = {"step": self._step_count, "phase": self._current_phase, "total_wait": self._get_total_waiting_time()}
        return obs, float(reward), done, info

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    # -------------------------
    # Observation & reward
    # -------------------------
    def _get_observation(self) -> np.ndarray:
        per_lane = []
        for lane in self._controlled_lanes:
            try:
                qlen = float(traci.lane.getLastStepHaltingNumber(lane))
            except Exception:
                qlen = 0.0
            try:
                wtime = float(traci.lane.getWaitingTime(lane))
            except Exception:
                wtime = 0.0
            try:
                vids = traci.lane.getLastStepVehicleIDs(lane)
                vcount = float(len(vids))
                if vcount > 0:
                    ssum = 0.0
                    c = 0
                    for vid in vids:
                        try:
                            ssum += traci.vehicle.getSpeed(vid)
                            c += 1
                        except Exception:
                            pass
                    avg_speed = float(ssum / c) if c > 0 else 0.0
                else:
                    avg_speed = 0.0
            except Exception:
                vcount = 0.0
                avg_speed = 0.0
            per_lane.extend([qlen, wtime, vcount, avg_speed])

        phase = float(self._current_phase if self._current_phase is not None else traci.trafficlight.getPhase(self.tls_id))
        time_since = float(self._last_switch_time)
        obs = np.array(per_lane + [phase, time_since], dtype=np.float32)
        return obs

    def _get_total_waiting_time(self) -> float:
        try:
            total = 0.0
            for vid in traci.vehicle.getIDList():
                try:
                    total += float(traci.vehicle.getWaitingTime(vid))
                except Exception:
                    pass
            return float(total)
        except Exception:
            return 0.0

    def _compute_reward(self) -> float:
        try:
            v_ids = traci.vehicle.getIDList()
            vcount = max(1, len(v_ids))
            total_wait = self._get_total_waiting_time()
            avg_wait = total_wait / vcount
        except Exception:
            avg_wait = 0.0
            vcount = 1
        try:
            queues = [traci.lane.getLastStepHaltingNumber(l) for l in self._controlled_lanes]
            avg_queue = float(np.mean(queues)) if queues else 0.0
        except Exception:
            avg_queue = 0.0
        reward = - (avg_wait) - 0.05 * avg_queue
        return float(reward)

    # -------------------------
    # Helpers used externally
    # -------------------------
    def get_tls_state(self, tls_id: str) -> np.ndarray:
        lanes = traci.trafficlight.getControlledLanes(tls_id)
        lanes = list(dict.fromkeys(lanes))
        parts = []
        for lane in lanes:
            try:
                qlen = float(traci.lane.getLastStepHaltingNumber(lane))
            except Exception:
                qlen = 0.0
            try:
                wtime = float(traci.lane.getWaitingTime(lane))
            except Exception:
                wtime = 0.0
            try:
                vids = traci.lane.getLastStepVehicleIDs(lane)
                vcount = float(len(vids))
                if vcount > 0:
                    ssum = 0.0
                    c = 0
                    for vid in vids:
                        try:
                            ssum += traci.vehicle.getSpeed(vid)
                            c += 1
                        except Exception:
                            pass
                    avg_speed = float(ssum / c) if c > 0 else 0.0
                else:
                    avg_speed = 0.0
            except Exception:
                vcount = 0.0
                avg_speed = 0.0
            parts.extend([qlen, wtime, vcount, avg_speed])
        try:
            phase = float(traci.trafficlight.getPhase(tls_id))
        except Exception:
            phase = 0.0
        try:
            time_since = float(self._last_switch_time)
        except Exception:
            time_since = 0.0
        return np.asarray(parts + [phase, time_since], dtype=np.float32)

    def set_tls_phase(self, tls_id: str, phase_index: int):
        try:
            traci.trafficlight.setPhase(tls_id, int(phase_index))
        except Exception:
            pass

    def get_total_wait_for_tls(self, tls_id: str) -> float:
        lanes = traci.trafficlight.getControlledLanes(tls_id)
        lanes = list(dict.fromkeys(lanes))
        total = 0.0
        for lane in lanes:
            try:
                total += float(traci.lane.getWaitingTime(lane))
            except Exception:
                pass
        return float(total)
