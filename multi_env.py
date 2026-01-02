#!/usr/bin/env python3
"""
multi_env.py
Centralized wrapper controlling multiple TLS.
Supports variable number of phases per TLS (mixed-radix mapping).
Uses SumEnv to start SUMO/traci and to obtain lane-level observations.
"""
from typing import List, Tuple
import numpy as np

from sumo_env import SumEnv
import traci  # traci is active after SumEnv starts


class MultiJunctionEnv:
    def __init__(self, sumocfg: str, tls_ids: List[str], step_length: float = 1.0, gui: bool = False, env_kwargs: dict = None):
        env_kwargs = env_kwargs or {}
        if not tls_ids:
            raise ValueError("tls_ids is required")
        self.tls_ids = list(tls_ids)
        # create SumEnv with the first TLS to start SUMO/traci
        self.env = SumEnv(sumo_cfg := sumocfg, tls_id=self.tls_ids[0], step_length=step_length, gui=gui, **env_kwargs)
        # Note: SumEnv.reset starts SUMO; we'll call reset below to initialize everything
        # determine phases per TLS using traci
        # Reset SUMO via env.reset() so traci and TLS info are initialized
        _ = self.env.reset()
        # Fetch per-TLS number of phases
        self.num_phases_per_tls = []
        for tls in self.tls_ids:
            try:
                logics = traci.trafficlight.getAllProgramLogics(tls)
                if not logics:
                    raise RuntimeError(f"No logic for TLS {tls}")
                prog = logics[0]
                phases = prog.getPhases()
                self.num_phases_per_tls.append(len(phases))
            except Exception:
                # fallback to 4 phases
                self.num_phases_per_tls.append(4)
        # compute mixed-radix action space size
        self.action_space_size = 1
        for n in self.num_phases_per_tls:
            self.action_space_size *= int(n)
        # precompute index->vector mapping
        self._index_to_vector = [self._index_to_action_vector(i) for i in range(self.action_space_size)]

    def _index_to_action_vector(self, index: int) -> Tuple[int, ...]:
        vec = []
        n = int(index)
        for radix in self.num_phases_per_tls:
            vec.append(n % radix)
            n //= radix
        return tuple(vec)

    def _action_vector_to_index(self, vec: List[int]) -> int:
        idx = 0
        mul = 1
        for v, radix in zip(vec, self.num_phases_per_tls):
            idx += int(v) * mul
            mul *= int(radix)
        return idx

    def reset(self):
        _ = self.env.reset()
        return self._get_multi_obs()

    def _get_multi_obs(self):
        parts = []
        for tls in self.tls_ids:
            arr = self.env.get_tls_state(tls)
            parts.append(np.asarray(arr, dtype=np.float32).flatten())
        return np.concatenate(parts, axis=0)

    def step(self, action_index: int):
        if not (0 <= action_index < self.action_space_size):
            raise ValueError("action_index out of range")
        vec = self._index_to_vector[action_index]
        for tls_id, ph in zip(self.tls_ids, vec):
            self.env.set_tls_phase(tls_id, int(ph))
        # advance simulation via SumEnv.step (it will set speedMode and step)
        try:
            _obs, _reward, _done, _info = self.env.step(0)
        except Exception:
            # fallback to stepping traci
            try:
                for _ in range(max(1, int(self.env.step_length / traci.simulation.getDeltaT()))):
                    self.env._ensure_vehicles_speedmode()
                    traci.simulationStep()
            except Exception:
                pass
        obs = self._get_multi_obs()
        total_wait = 0.0
        for t in self.tls_ids:
            try:
                total_wait += float(self.env.get_total_wait_for_tls(t))
            except Exception:
                pass
        reward = - total_wait
        done = getattr(self.env, "_step_count", 0) >= getattr(self.env, "max_episode_steps", 0)
        info = {"total_wait": total_wait}
        return obs, float(reward), bool(done), info

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass
