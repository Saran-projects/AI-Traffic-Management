# smart_reroute.py
"""
Smart rerouter module (congestion-triggered).
Mode = "selective-random" (we reroute a random fraction of congested vehicles).
"""

import random
import csv
import time
import traci


class SmartRerouter:
    def __init__(
        self,
        queue_threshold=0,
        wait_threshold=0.0,
        speed_threshold=100.0,
        selection_fraction=1.0,
        detour_max_extra_edges=50,
        log_path=None,
        random_seed=42,
    ):
        """
        selection_fraction: 0..1 fraction of candidate congested vehicles to reroute randomly
        detour_max_extra_edges: maximum allowable extra edges compared to original route
        log_path: path to CSV for per-reroute events (if None, no event CSV is created)
        """
        random.seed(random_seed)
        self.queue_threshold = int(queue_threshold)
        self.wait_threshold = float(wait_threshold)
        self.speed_threshold = float(speed_threshold)
        self.selection_fraction = float(selection_fraction)
        self.detour_max_extra_edges = int(detour_max_extra_edges)

        self.log_path = log_path
        if self.log_path:
            self._init_log()

    def _init_log(self):
        self._log_file = open(self.log_path, "w", newline="")
        self._log_writer = csv.DictWriter(
            self._log_file,
            fieldnames=[
                "timestamp",
                "sim_time",
                "veh_id",
                "from_edge",
                "to_edge",
                "orig_route_len",
                "new_route_len",
                "orig_route_est_time",
                "new_route_est_time",
                "saved_time",
                "reason",
            ],
        )
        self._log_writer.writeheader()
        self._log_file.flush()

    def close(self):
        try:
            if self.log_path:
                self._log_file.close()
        except Exception:
            pass

    # --------------------
    # helpers
    # --------------------
    def is_vehicle_congested(self, veh_id):
        """Return reason string if vehicle is considered congested, else None."""
        try:
            # waiting time for vehicle:
            wait = traci.vehicle.getWaitingTime(veh_id)
            if wait >= self.wait_threshold:
                return "wait"

            speed = traci.vehicle.getSpeed(veh_id)
            if speed <= self.speed_threshold:
                return "speed"

            # check lane's halting vehicles (vehicle may be at an approach lane)
            lane = traci.vehicle.getLaneID(veh_id)
            if lane:
                halting = traci.lane.getLastStepHaltingNumber(lane)
                if halting >= self.queue_threshold:
                    return "queue"
        except Exception:
            return None
        return None

    def compute_alternate_route(self, veh_id):
        """
        Compute alternate route using SUMO's findRoute from vehicle's current edge to its destination.
        Returns new_route_edges (list) or None.
        """
        try:
            cur_edge = traci.vehicle.getRoadID(veh_id)
            route = traci.vehicle.getRoute(veh_id)
            if not route:
                return None
            dest = route[-1]
            orig_route = tuple(route)
            # ask SUMO for a route
            route_obj = traci.simulation.findRoute(cur_edge, dest)
            new_edges = list(route_obj.edges)
            if not new_edges:
                return None
            # reject identical route
            if tuple(new_edges) == orig_route:
                return None
            # reject too long detours
            if len(new_edges) > len(orig_route) + self.detour_max_extra_edges:
                return None
            return new_edges
        except Exception:
            return None

    def estimate_route_traveltime(self, edges):
        """
        Estimate travel time for a route by summing current edge travel times from SUMO (fallback).
        """
        try:
            total = 0.0
            for e in edges:
                try:
                    # edge travel time (last step)
                    total += float(traci.edge.getTraveltime(e))
                except Exception:
                    # as fallback approximate by length / typical speed
                    try:
                        length = traci.edge.getLength(e)
                        total += length / max(1.0, traci.edge.getSpeed(e))
                    except Exception:
                        total += 0.0
            return total
        except Exception:
            return 0.0

    # --------------------
    # main: scan + reroute
    # --------------------
    def scan_and_reroute(self, selection_mode="random_fraction"):
        """
        Scan all vehicles; build list of congested candidates, select a subset (randomly)
        and attempt to reroute them. Returns count of rerouted vehicles and list of events.
        """
        events = []
        vehs = traci.vehicle.getIDList()
        candidates = []
        for vid in vehs:
            reason = self.is_vehicle_congested(vid)
            if reason:
                candidates.append((vid, reason))

        if not candidates:
            return 0, events

        # select subset randomly according to selection_fraction
        k = max(1, int(len(candidates) * self.selection_fraction))
        selected = random.sample(candidates, k) if k < len(candidates) else candidates

        rerouted_count = 0
        sim_time = traci.simulation.getTime()
        for vid, reason in selected:
            try:
                orig_route = traci.vehicle.getRoute(vid) or []
                orig_len = len(orig_route)
                orig_time = self.estimate_route_traveltime(orig_route) if orig_route else 0.0

                new_edges = self.compute_alternate_route(vid)
                if not new_edges:
                    continue

                new_len = len(new_edges)
                new_time = self.estimate_route_traveltime(new_edges)

                # Apply reroute
                traci.vehicle.setRoute(vid, new_edges)

                saved_time = max(0.0, orig_time - new_time)
                rerouted_count += 1

                ev = {
                    "timestamp": time.time(),
                    "sim_time": sim_time,
                    "veh_id": vid,
                    "from_edge": orig_route[0] if orig_route else "",
                    "to_edge": orig_route[-1] if orig_route else "",
                    "orig_route_len": orig_len,
                    "new_route_len": new_len,
                    "orig_route_est_time": round(orig_time, 3),
                    "new_route_est_time": round(new_time, 3),
                    "saved_time": round(saved_time, 3),
                    "reason": reason,
                }
                events.append(ev)
                if self.log_path:
                    self._log_writer.writerow(ev)
                    self._log_file.flush()
            except Exception:
                continue

        return rerouted_count, events
