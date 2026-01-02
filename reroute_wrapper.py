# reroute_wrapper.py
"""
A small wrapper around MultiJunctionEnv that optionally applies smart rerouting each env step.
"""

import numpy as np
from multi_env import MultiJunctionEnv
from smart_reroute import SmartRerouter


class RerouteEnv:
    def __init__(
        self,
        sumocfg,
        tls_ids,
        step_length=1.0,
        gui=False,
        num_phases=4,
        reroute_enabled=True,
        reroute_mode="selective-random",  # we built selective-random
        selection_fraction=0.3,
        queue_threshold=8,
        wait_threshold=20.0,
        speed_threshold=4.0,
        reroute_log=None,
    ):
        # underlying env
        self.env = MultiJunctionEnv(sumocfg=sumocfg, tls_ids=tls_ids, step_length=step_length, gui=gui, num_phases=num_phases)
        self.reroute_enabled = reroute_enabled
        # create rerouter
        self.rerouter = SmartRerouter(
            queue_threshold=queue_threshold,
            wait_threshold=wait_threshold,
            speed_threshold=speed_threshold,
            selection_fraction=selection_fraction,
            log_path=reroute_log,
        )

    def reset(self):
        return self.env.reset()

    def step(self, action_index):
        """
        Apply action (joint action index), call env.step, then (optionally) run rerouter.scan_and_reroute().
        Returns same tuple as env.step: obs, reward, done, info
        """
        obs, reward, done, info = self.env.step(action_index)
        rerouted = 0
        if self.reroute_enabled:
            rerouted, events = self.rerouter.scan_and_reroute()
            # attach reroute info to info dict
            info["rerouted_count"] = rerouted
            info["reroute_events"] = events
        else:
            info["rerouted_count"] = 0
            info["reroute_events"] = []
        return obs, reward, done, info

    def close(self):
        try:
            self.rerouter.close()
        except Exception:
            pass
        self.env.close()
