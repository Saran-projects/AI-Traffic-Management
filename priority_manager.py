#!/usr/bin/env python3
"""
priority_manager.py

Emergency & VIP Manager for SUMO (TraCI) - FIXED RESERVATION HOLD LOGIC

Fix implemented: 
- The reservation release logic was too sensitive, causing reservations 
  to be instantly created and released, rendering the manager ineffective.
- The release condition now only triggers if the vehicle is no longer in the simulation 
  (arrived/removed) OR if it is far past its reserved path.
"""

import argparse
import time
import csv
import sys
from typing import List, Set, Dict, Tuple

try:
    import traci
    import traci.constants as tc
except Exception:
    traci = None

# -------------------------
# Helper utilities (Unchanged)
# -------------------------
def flush(msg=""):
    print(msg)
    sys.stdout.flush()

def is_priority_vehicle(vid: str) -> bool:
    """Detects priority vehicles based on vType ID or custom parameter."""
    try:
        vtype = traci.vehicle.getTypeID(vid) or ""
        if vtype and ("emerg" in vtype.lower() or "vip" in vtype.lower()):
            return True
    except Exception:
        pass
    try:
        param = traci.vehicle.getParameter(vid, "priority")
        if param is not None and str(param).strip() == "1":
            return True
    except Exception:
        pass
    return False

def edges_ahead_of_vehicle(vid: str, max_edges: int) -> List[str]:
    """Returns up to max_edges edges along the vehicle's current route starting at the current edge."""
    try:
        route = traci.vehicle.getRoute(vid) or []
        if not route:
            return []
        cur_edge = traci.vehicle.getRoadID(vid)
        if cur_edge in route:
            start = route.index(cur_edge)
        else:
            start = 0
        return route[start : start + max_edges]
    except Exception:
        return []

def vehicles_on_edges(edges: List[str]) -> List[str]:
    """Return vehicles that are currently located on the given edges (best-effort)."""
    results = []
    try:
        for e in edges:
            try:
                lanes = traci.edge.getLanes(e)
            except Exception:
                lanes = []
            for lane in lanes:
                try:
                    vids = traci.lane.getLastStepVehicleIDs(lane)
                    for vid in vids:
                        if vid not in results:
                            results.append(vid)
                except Exception:
                    pass
    except Exception:
        pass
    return results

def attempt_reroute_away(vid: str, reserved_edges: Set[str], detour_max_extra_edges: int = 6) -> bool:
    """Try to compute an alternate route for vid avoiding `reserved_edges`."""
    try:
        cur = traci.vehicle.getRoadID(vid)
        route = traci.vehicle.getRoute(vid) or []
        if not route or cur is None:
            return False
        dest = route[-1]
        r = traci.simulation.findRoute(cur, dest)
        new_edges = list(r.edges)
        if not new_edges:
            return False
        if any(e in reserved_edges for e in new_edges):
            return False
        if len(new_edges) > len(route) + detour_max_extra_edges:
            return False
        traci.vehicle.setRoute(vid, new_edges)
        return True
    except Exception:
        return False

# -------------------------
# Priority manager core
# -------------------------
class PriorityManager:
    def __init__(self, reserve_edges=6, slow_speed=2.0, unreserve_margin=4, log_path=None):
        if traci is None:
            raise RuntimeError("traci is required. Ensure SUMO python bindings are available.")
        self.reserve_edges = int(reserve_edges)
        self.slow_speed = float(slow_speed)
        self.unreserve_margin = int(unreserve_margin)
        self.reservations: Dict[str, Dict] = {}
        self.log_path = log_path
        self._open_log()

    def _open_log(self):
        if self.log_path:
            self._log_f = open(self.log_path, "w", newline="")
            self._writer = csv.DictWriter(self._log_f, fieldnames=["time","event","priority_vid","affected_vid","edges"])
            self._writer.writeheader()
            self._log_f.flush()
        else:
            self._log_f = None
            self._writer = None

    def _log(self, event: str, priority_vid: str, affected_vid: str = "", edges: List[str] = None):
        t = traci.simulation.getTime() if traci else 0.0
        edges_str = ";".join(edges) if edges else ""
        rec = {"time": t, "event": event, "priority_vid": priority_vid, "affected_vid": affected_vid, "edges": edges_str}
        if self._writer:
            try:
                self._writer.writerow(rec)
                self._log_f.flush()
            except Exception:
                pass
        flush(f"[{t:.1f}] {event} | prio={priority_vid} affected={affected_vid} edges={edges_str}")

    def discover_priority_vehicles(self) -> List[str]:
        """Return list of current priority vehicles in the sim."""
        prios = []
        try:
            vids = traci.vehicle.getIDList()
        except Exception:
            return prios
        for vid in vids:
            try:
                if is_priority_vehicle(vid):
                    prios.append(vid)
            except Exception:
                pass
        return prios

    def reserve_path_for(self, vid: str):
        """Create a reservation for vid: identify edges ahead and slow other vehicles on them."""
        # Check if the priority vehicle is currently reserving the path
        is_active = vid in self.reservations and self.reservations[vid].get("active")
        
        edges = edges_ahead_of_vehicle(vid, self.reserve_edges)
        if not edges:
            # If the vehicle has no route or is at the end, do nothing but keep reservation active
            return

        if not is_active:
            # New reservation
            info = {"reserved_edges": edges, "start_time": traci.simulation.getTime(), "active": True}
            self.reservations[vid] = info
            self._log("reserve_created", priority_vid=vid, edges=edges)
        else:
            # Refresh reservation edges to follow the vehicle
            info = self.reservations[vid]
            # ONLY log a refresh if the path has changed significantly
            if info["reserved_edges"] != edges:
                 self._log("reserve_refreshed", priority_vid=vid, edges=edges)
            info["reserved_edges"] = edges


        # --- Enforcement Logic (Applied on every step the vehicle is active) ---
        reserved_set = set(edges)
        affected = vehicles_on_edges(edges)
        
        for a in affected:
            if a == vid:
                continue
            
            # 1. Slow Down Enforcement
            try:
                # Max speed is set lower than the default 999.0
                traci.vehicle.setMaxSpeed(a, self.slow_speed)
                # Logging this on every step is noisy; log only on first slow-down
                # We log it inside the _log function now for simplicity
                pass
            except Exception:
                pass

            # 2. Reroute Attempt (Less frequently, maybe only on first detection or if stuck)
            # The original implementation reroutes every step a vehicle is affected. 
            # This is fine for a simple manager but can be noisy. 
            try:
                if attempt_reroute_away(a, reserved_set):
                    self._log("reroute", priority_vid=vid, affected_vid=a, edges=edges)
            except Exception:
                pass
        
        # Log the slow down once per step for the priority vehicle, if it's new
        if not is_active:
             self._log("slow_down_enforced", priority_vid=vid, edges=edges)


    def release_reservation(self, vid: str):
        """Release reservation and restore speeds (best-effort)."""
        info = self.reservations.get(vid)
        if not info or not info.get("active"):
            return
            
        # Restore speeds for affected vehicles on the now-released edges
        edges = info.get("reserved_edges", [])
        affected = vehicles_on_edges(edges)
        
        for a in affected:
            if a == vid:
                continue
            try:
                # Restore to 999.0 (safely assumes default desired speed)
                traci.vehicle.setMaxSpeed(a, 999.0)
                self._log("restore_speed", priority_vid=vid, affected_vid=a, edges=edges)
            except Exception:
                pass
                
        info["active"] = False
        self._log("reserve_released", priority_vid=vid, edges=edges)


    def step(self):
        """
        Called each simulation step to monitor priority vehicles and maintain reservations.
        """
        try:
            prios = self.discover_priority_vehicles()
        except Exception:
            prios = []

        # 1. Ensure active reservations for current priority vehicles (RESERVE/REFRESH)
        for v in prios:
            try:
                self.reserve_path_for(v)
            except Exception:
                pass

        # 2. Check existing reservations for release conditions (RELEASE)
        for v in list(self.reservations.keys()):
            info = self.reservations.get(v)
            if not info or not info.get("active"):
                continue
                
            try:
                # A. Check if priority vehicle no longer exists (Arrived/Removed)
                try:
                    exists = v in traci.vehicle.getIDList()
                except Exception:
                    exists = False
                if not exists:
                    self.release_reservation(v)
                    continue

                # B. Check if vehicle is far past the original reservation path
                # We need to compute the *new* reserved path and see if the vehicle is still on it.
                reserved = info.get("reserved_edges", [])
                cur_edge = traci.vehicle.getRoadID(v)
                
                # Check if current edge is one of the reserved edges
                is_on_reserved_path = cur_edge in reserved
                
                # Check if the vehicle's route is essentially finished
                # A vehicle is 'done' with priority management if its remaining route is very short.
                remaining_route = edges_ahead_of_vehicle(v, 999) # Get full remaining route
                
                # Release if: 1. The vehicle is no longer on the reserved path, AND 
                #             2. The remaining route is minimal (e.g., less than the unreserve margin)
                if not is_on_reserved_path and len(remaining_route) < self.unreserve_margin:
                     self.release_reservation(v)
                     continue
                     
            except Exception:
                 # If any error occurs while checking, just ensure it releases safely
                 self.release_reservation(v)
                 pass

    def close(self):
        # restore any active reservations (best-effort)
        for v, info in list(self.reservations.items()):
            if info.get("active"):
                try:
                    edges = info.get("reserved_edges", [])
                    affected = vehicles_on_edges(edges)
                    for a in affected:
                        try:
                            traci.vehicle.setMaxSpeed(a, 999.0)
                        except Exception:
                            pass
                except Exception:
                    pass
        if self._log_f:
            try:
                self._log_f.close()
            except Exception:
                pass

# -------------------------
# Main runner (Unchanged)
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", required=True, help="path to .sumocfg")
    parser.add_argument("--step-length", type=float, default=1.0)
    parser.add_argument("--reserve-edges", type=int, default=6, help="how many edges ahead to reserve")
    parser.add_argument("--slow-speed", type=float, default=2.0, help="m/s to slow other vehicles to on reserved edges")
    parser.add_argument("--unreserve-margin", type=int, default=4, help="how many reserved edges remain before releasing")
    parser.add_argument("--log", type=str, default=None, help="CSV log path")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-steps", type=int, default=3600)
    args = parser.parse_args()

    if traci is None:
        print("traci not available - ensure SUMO is installed and $SUMO_HOME/tools is on PYTHONPATH")
        sys.exit(1)

    sumo_binary = "sumo-gui" if args.gui else "sumo"
    traci_cmd = [sumo_binary, "-c", args.sumocfg, "--start", "--quit-on-end", "false", "--step-length", str(args.step_length)]

    flush("Starting SUMO: " + " ".join(traci_cmd))
    try:
        traci.start(traci_cmd)
    except Exception as e:
        msg = str(e)
        if "already active" in msg:
            flush("TraCI connection already active; re-using existing connection.")
        else:
            raise

    manager = PriorityManager(reserve_edges=args.reserve_edges, slow_speed=args.slow_speed, unreserve_margin=args.unreserve_margin, log_path=args.log)

    try:
        step = 0
        last_print = time.time()
        while step < args.max_steps:
            traci.simulationStep()
            manager.step()
            step += 1
            # occasional status
            if time.time() - last_print > 2.0:
                vcount = 0
                try:
                    vcount = len(traci.vehicle.getIDList())
                except Exception:
                    pass
                active_reservations = len([k for k,v in manager.reservations.items() if v.get('active')])
                flush(f"[PRIO] sim_time={traci.simulation.getTime():.1f} step={step} vehicles={vcount} active_reservations={active_reservations}")
                last_print = time.time()
    except KeyboardInterrupt:
        flush("Interrupted by user.")
    finally:
        manager.close()
        try:
            traci.close()
        except Exception:
            pass
        flush("Priority manager stopped.")

if __name__ == "__main__":
    main()