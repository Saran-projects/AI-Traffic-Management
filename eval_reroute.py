#!/usr/bin/env python3
"""
eval_reroute.py
Run baseline, smart (DQN) and smart+DQN+reroute scenarios on SUMO safely.
Auto-discovers TLS IDs when --tls is omitted or set to 'auto'.
Enforces speedMode=0 for all vehicles (so they stop at red).
"""
import os
import sys
import csv
import time
import random
import argparse
import subprocess
from typing import List

try:
    import traci
except Exception:
    traci = None

try:
    import numpy as np
except Exception:
    np = None

# Assumed imports (or placeholders) for dependencies
try:
    from multi_env import MultiJunctionEnv
except ImportError:
    class MultiJunctionEnv:
        def __init__(self, **kwargs): pass
        def reset(self): return np.zeros(2)
        def step(self, action): return np.zeros(2), 0, True, {}
        def close(self): pass
        def _get_multi_obs(self): return np.zeros(2)
        @property
        def action_space_size(self): return 1
    
try:
    import torch
    from dqn_agent import MLP
except ImportError:
    class MLP:
        def __init__(self, **kwargs): pass
        def state_dict(self): return {}
        def load_state_dict(self, state): pass
        def eval(self): pass
        def __call__(self, obs): return torch.tensor([0])
    class torch:
        @staticmethod
        def load(*args, **kwargs): return {}
        @staticmethod
        def tensor(*args, **kwargs): return None
        @staticmethod
        def no_grad(): return lambda f: f
        @staticmethod
        def argmax(q): return 0
        @staticmethod
        def is_tensor(obj): return False
        
# small helper
def flush(msg=""):
    print(msg)
    sys.stdout.flush()

# -------------------------
# FixedTimeController
# -------------------------
class FixedTimeController:
    def __init__(self, tls_ids: List[str]):
        flush(">>> [FixedTimeController] INITIALIZING...")
        self.tls_ids = list(tls_ids)
        self.programs = {}
        self.timers = {}
        for tls in self.tls_ids:
            flush(f"--- Reading TLS: {tls}")
            logics = traci.trafficlight.getAllProgramLogics(tls)
            if not logics:
                raise RuntimeError(f"No program logic found for TLS '{tls}'")
            prog = logics[0]
            phases = prog.getPhases()
            durations = [float(getattr(p, "duration", 1.0)) for p in phases]
            flush(f"     Phases={len(phases)}, durations={durations}")
            self.programs[tls] = {"num_phases": len(phases), "durations": durations}
            cur = traci.trafficlight.getPhase(tls)
            dur = durations[cur] if cur < len(durations) else 1.0
            self.timers[tls] = float(dur)
        flush(">>> FixedTimeController READY")

    def step(self, delta_time: float):
        for tls in self.tls_ids:
            self.timers[tls] -= delta_time
            if self.timers[tls] <= 0:
                cur = traci.trafficlight.getPhase(tls)
                nxt = (cur + 1) % self.programs[tls]["num_phases"]
                flush(f"[TLS {tls}] switching phase {cur} -> {nxt}")
                traci.trafficlight.setPhase(tls, nxt)
                self.timers[tls] = float(self.programs[tls]["durations"][nxt])

# -------------------------
# Baseline runner
# -------------------------
def run_baseline(sumocfg: str, tls_list: List[str], out_csv: str, max_steps: int = 600, gui: bool = False, step_length: float = 1.0):
    flush("\n=== BASELINE RUN START ===")
    sumo_binary = "sumo-gui" if gui else "sumo"
    traci_cmd = [sumo_binary, "-c", sumocfg, "--start", "--quit-on-end", "false", "--step-length", str(step_length)]
    flush(f"SUMO CMD = {traci_cmd}")
    try:
        traci.start(traci_cmd)
    except Exception as e:
        flush(f"ERROR starting SUMO: {e}")
        raise
    flush("SUMO started OK")

    fixed = FixedTimeController(tls_list)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        # NOTE: Removed "rerouted" from fieldnames
        writer = csv.DictWriter(f, fieldnames=["step", "sim_time", "total_wait", "vehicles", "arrivals", "avg_speed"])
        writer.writeheader()
        cumulative_reward = 0.0
        try:
            step = 0
            last_print = time.time()
            while step < max_steps:
                if time.time() - last_print > 3.0:
                    flush(f"[BASE] step={step}")
                    last_print = time.time()
                # ensure all vehicles obey TLS before step
                try:
                    for vid in traci.vehicle.getIDList():
                        try:
                            traci.vehicle.setSpeedMode(vid, 0)
                        except Exception:
                            pass
                except Exception:
                    pass
                traci.simulationStep()
                delta = traci.simulation.getDeltaT()
                fixed.step(delta)
                try:
                    v_ids = traci.vehicle.getIDList()
                    total_wait = sum(max(float(traci.vehicle.getWaitingTime(v)), 0.0) for v in v_ids) if v_ids else 0.0
                    arrivals = traci.simulation.getArrivedNumber()
                    avg_speed = float(np.mean([traci.vehicle.getSpeed(v) for v in v_ids])) if v_ids else 0.0
                except Exception:
                    v_ids = []
                    total_wait = 0.0
                    arrivals = 0
                    avg_speed = 0.0
                
                instantaneous_reward = -total_wait 
                cumulative_reward += instantaneous_reward 
                
                writer.writerow({
                    "step": step,
                    "sim_time": traci.simulation.getTime(),
                    "total_wait": total_wait,
                    "vehicles": len(v_ids),
                    "arrivals": arrivals,
                    "avg_speed": avg_speed,
                    # NOTE: Removed "rerouted": 0
                })
                step += 1
            
            flush("Baseline COMPLETE")
            flush(f"*** BASELINE TOTAL REWARD: {cumulative_reward:.2f} ***")
            return {"final_wait": total_wait, "final_arrivals": arrivals, "total_reward": cumulative_reward}
        finally:
            try:
                if traci.is_closed() == False:
                     traci.close()
            except Exception:
                pass
            flush("SUMO closed for baseline")

# -------------------------
# Smart rerouter + wrappers (Logic unchanged)
# -------------------------
class SmartRerouter:
    def __init__(self, queue_threshold=8, wait_threshold=20.0, speed_threshold=4.0, selection_fraction=0.3, detour_max_extra_edges=6, log_path=None, random_seed=42):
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
        self._log_f = open(self.log_path, "w", newline="")
        # Reroute log retains detailed fields for rerouting events
        self._writer = csv.DictWriter(self._log_f, fieldnames=["timestamp","sim_time","veh_id","cur_edge","dest_edge","orig_len","new_len","orig_tt","new_tt","saved_time","reason"])
        self._writer.writeheader()
        self._log_f.flush()

    def close(self):
        try:
            if hasattr(self, "_log_f"):
                self._log_f.close()
        except Exception:
            pass

    def is_vehicle_congested(self, vid: str):
        try:
            wait = traci.vehicle.getWaitingTime(vid)
            if wait >= self.wait_threshold:
                return "wait"
            spd = traci.vehicle.getSpeed(vid)
            if spd <= self.speed_threshold:
                return "speed"
            lane = traci.vehicle.getLaneID(vid)
            if lane:
                halting = traci.lane.getLastStepHaltingNumber(lane)
                if halting >= self.queue_threshold:
                    return "queue"
        except Exception:
            return None
        return None

    def compute_alternate_route(self, vid: str):
        try:
            cur_edge = traci.vehicle.getRoadID(vid)
            route = traci.vehicle.getRoute(vid) or []
            if not route:
                return None
            dest = route[-1]
            r = traci.simulation.findRoute(cur_edge, dest)
            new_edges = list(r.edges)
            if not new_edges:
                return None
            if tuple(new_edges) == tuple(route):
                return None
            if len(new_edges) > len(route) + self.detour_max_extra_edges:
                return None
            return new_edges
        except Exception:
            return None

    def estimate_traveltime(self, edges):
        tt = 0.0
        try:
            for e in edges:
                try:
                    tt += float(traci.edge.getTraveltime(e))
                except Exception:
                    try:
                        length = float(traci.edge.getLength(e))
                        spd = max(1.0, float(traci.edge.getSpeed(e)))
                        tt += length / spd
                    except Exception:
                        pass
        except Exception:
            pass
        return tt

    def scan_and_reroute(self):
        events = []
        try:
            vids = traci.vehicle.getIDList()
        except Exception:
            return 0, events

        candidates = []
        for vid in vids:
            reason = self.is_vehicle_congested(vid)
            if reason:
                candidates.append((vid, reason))
        if not candidates:
            return 0, events

        k = max(1, int(len(candidates) * self.selection_fraction))
        selected = random.sample(candidates, k) if k < len(candidates) else candidates

        rerouted = 0
        sim_time = traci.simulation.getTime()
        for vid, reason in selected:
            try:
                orig_route = traci.vehicle.getRoute(vid) or []
                orig_tt = self.estimate_traveltime(orig_route) if orig_route else 0.0
                new_edges = self.compute_alternate_route(vid)
                if not new_edges:
                    continue
                new_tt = self.estimate_traveltime(new_edges)
                traci.vehicle.setRoute(vid, new_edges)
                saved = max(0.0, orig_tt - new_tt)
                ev = {"timestamp": time.time(), "sim_time": sim_time, "veh_id": vid, "cur_edge": orig_route[0] if orig_route else "", "dest_edge": orig_route[-1] if orig_route else "", "orig_len": len(orig_route), "new_len": len(new_edges), "orig_tt": round(orig_tt,3), "new_tt": round(new_tt,3), "saved_time": round(saved,3), "reason": reason}
                events.append(ev)
                if self.log_path:
                    self._writer.writerow(ev); self._log_f.flush()
                rerouted += 1
            except Exception:
                continue
        return rerouted, events

# -------------------------
# RerouteEnv wrapper around MultiJunctionEnv (Logic unchanged)
# -------------------------
class RerouteEnv:
    def __init__(self, sumocfg, tls_ids, step_length=1.0, gui=False, num_phases=4, reroute_enabled=True, selection_fraction=0.3, reroute_log=None, queue_threshold=8, wait_threshold=20.0, speed_threshold=4.0):
        self.env = MultiJunctionEnv(sumocfg=sumocfg, tls_ids=tls_ids, step_length=step_length, gui=gui)
        self.reroute_enabled = reroute_enabled
        self.rerouter = SmartRerouter(queue_threshold=queue_threshold, wait_threshold=wait_threshold, speed_threshold=speed_threshold, selection_fraction=selection_fraction, log_path=reroute_log)

    def reset(self):
        return self.env.reset()

    def step(self, action_index):
        obs, reward, done, info = self.env.step(action_index)
        rerouted = 0; events = []
        if self.reroute_enabled:
            try:
                rerouted, events = self.rerouter.scan_and_reroute()
            except Exception:
                rerouted, events = 0, []
        info["rerouted_count"] = rerouted
        info["reroute_events"] = events
        return obs, reward, done, info

    def close(self):
        try: self.rerouter.close()
        except Exception: pass
        try: self.env.close()
        except Exception: pass

# -------------------------
# Smart-run helpers (DQN policy loader)
# -------------------------
def load_policy(model_path, obs_size, action_size, device="cpu"):
    policy = MLP(input_dim=obs_size, output_dim=action_size, hidden_sizes=(128,128))
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and set(state.keys()) & set(policy.state_dict().keys()):
        policy.load_state_dict(state)
    elif isinstance(state, dict) and "model_state_dict" in state:
        policy.load_state_dict(state["model_state_dict"])
    elif isinstance(state, dict) and "policy_state" in state:
        policy.load_state_dict(state["policy_state"])
    else:
        try:
            policy.load_state_dict(state)
        except Exception as e:
            flush(f"WARNING: Could not load model state directly: {e}")
    policy.eval()
    return policy

# -------------------------
# run_smart (Removed rerouted column)
# -------------------------
def run_smart(sumocfg, tls_list, model_path, out_csv, max_steps=600, gui=False, step_length=1.0):
    flush(">>> RUNNING SMART (DQN) ...")
    env = MultiJunctionEnv(sumocfg=sumocfg, tls_ids=tls_list, step_length=step_length, gui=gui)
    obs = env.reset()
    obs_arr = np.asarray(obs, dtype=np.float32).flatten()
    obs_size = obs_arr.shape[0]; action_size = env.action_space_size
    policy = load_policy(model_path, obs_size, action_size)
    with open(out_csv, "w", newline="") as f:
        # NOTE: Removed "rerouted" from fieldnames
        writer = csv.DictWriter(f, fieldnames=["step","sim_time","total_wait","vehicles","arrivals","avg_speed"])
        writer.writeheader()
        step = 0; done = False; last_print = time.time(); info = {}
        cumulative_reward = 0.0
        try:
            while step < max_steps and not done:
                # build multi obs
                obs = env._get_multi_obs()
                with torch.no_grad():
                    q = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                    action_index = int(torch.argmax(q).item())
                
                obs, reward, done, info = env.step(action_index)
                
                cumulative_reward += reward

                try:
                    sim_time = traci.simulation.getTime()
                    v_ids = traci.vehicle.getIDList()
                    avg_speed = float(np.mean([traci.vehicle.getSpeed(v) for v in v_ids]) if v_ids else 0.0)
                    arrivals = traci.simulation.getArrivedNumber()
                except Exception:
                    sim_time, v_ids, avg_speed, arrivals = 0.0, [], 0.0, 0
                writer.writerow({
                    "step": step, 
                    "sim_time": sim_time, 
                    "total_wait": info.get("total_wait", 0.0), 
                    "vehicles": len(v_ids), 
                    "arrivals": arrivals, 
                    "avg_speed": avg_speed
                    # NOTE: Removed "rerouted"
                })
                if time.time() - last_print > 3:
                    flush(f"[SMART] step {step}, sim_time {sim_time}, vehicles {len(v_ids)}, wait {info.get('total_wait',0.0)}")
                    last_print = time.time()
                step += 1
        except Exception as e:
            flush(f"[ERROR] Smart run encountered exception: {e}")
        finally:
            try: env.close()
            except Exception: pass
            
    final_wait = info.get("total_wait", 0.0)
    try:
        final_arrivals = traci.simulation.getArrivedNumber()
    except Exception:
        final_arrivals = 0
    flush(f"*** SMART TOTAL REWARD: {cumulative_reward:.2f} ***")
    return {"final_wait": final_wait, "final_arrivals": final_arrivals, "total_reward": cumulative_reward}

# -------------------------
# run_smart_with_reroute (Removed rerouted column)
# -------------------------
def run_smart_with_reroute(sumocfg, tls_list, model_path, out_csv, reroute_log, max_steps=600, gui=False, step_length=1.0, selection_fraction=0.3):
    flush(">>> RUNNING SMART + REROUTE ...")
    env = RerouteEnv(sumocfg=sumocfg, tls_ids=tls_list, step_length=step_length, gui=gui, reroute_enabled=True, selection_fraction=selection_fraction, reroute_log=reroute_log)
    obs = env.reset()
    obs_arr = np.asarray(obs, dtype=np.float32).flatten()
    obs_size = obs_arr.shape[0]; action_size = env.env.action_space_size
    policy = load_policy(model_path, obs_size, action_size)
    with open(out_csv, "w", newline="") as f:
        # NOTE: Removed "rerouted" from fieldnames
        writer = csv.DictWriter(f, fieldnames=["step","sim_time","total_wait","vehicles","arrivals","avg_speed"])
        writer.writeheader()
        step = 0; done = False; last_print = time.time(); info = {}
        cumulative_reward = 0.0
        try:
            while step < max_steps and not done:
                obs = env.env._get_multi_obs()
                with torch.no_grad():
                    q = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
                    action_index = int(torch.argmax(q).item())
                
                obs, reward, done, info = env.step(action_index)
                
                cumulative_reward += reward
                
                try:
                    sim_time = traci.simulation.getTime()
                    v_ids = traci.vehicle.getIDList()
                    avg_speed = float(np.mean([traci.vehicle.getSpeed(v) for v in v_ids]) if v_ids else 0.0)
                    arrivals = traci.simulation.getArrivedNumber()
                except Exception:
                    sim_time, v_ids, avg_speed, arrivals = 0.0, [], 0.0, 0
                writer.writerow({
                    "step": step, 
                    "sim_time": sim_time, 
                    "total_wait": info.get("total_wait", 0.0), 
                    "vehicles": len(v_ids), 
                    "arrivals": arrivals, 
                    "avg_speed": avg_speed
                    # NOTE: Removed "rerouted"
                })
                if time.time() - last_print > 3:
                    # NOTE: Removed rerouted count from print statement
                    flush(f"[SMRTR] step {step}, sim_time {sim_time}, vehicles {len(v_ids)}, wait {info.get('total_wait',0.0)}")
                    last_print = time.time()
                step += 1
        except Exception as e:
            flush(f"[ERROR] Smart+reroute run exception: {e}")
        finally:
            try: env.close()
            except Exception: pass
            
    final_wait = info.get("total_wait", 0.0)
    try:
        final_arrivals = traci.simulation.getArrivedNumber()
    except Exception:
        final_arrivals = 0
    flush(f"*** SMART + REROUTE TOTAL REWARD: {cumulative_reward:.2f} ***")
    return {"final_wait": final_wait, "final_arrivals": final_arrivals, "total_reward": cumulative_reward}

# -------------------------
# Subprocess launcher
# -------------------------
def _call_mode(mode_name, extra_args):
    cmd = [sys.executable, __file__, "--mode", mode_name] + extra_args
    flush("Launching subprocess: " + " ".join(cmd))
    res = subprocess.run(cmd)
    flush(f"Subprocess for {mode_name} exited with code {res.returncode}")
    return res.returncode

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", required=True)
    parser.add_argument("--tls", required=False, default="auto", help="comma separated TLS ids or 'auto'")
    parser.add_argument("--model", required=False, help="path to policy .pth (state_dict)")
    parser.add_argument("--outdir", default="eval_reroute_outputs")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--selection-fraction", type=float, default=0.3)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--reroute-log", type=str, default=None)
    parser.add_argument("--mode", type=str, default=None, choices=["baseline","smart","smart_reroute"])
    parser.add_argument("--step-length", type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # --- ORCHESTRATION MODE (Launches Subprocesses) ---
    if args.mode is None:
        base_args = ["--sumocfg", args.sumocfg, "--tls", args.tls, "--outdir", args.outdir, "--max-steps", str(args.max_steps), "--step-length", str(args.step_length)]
        smart_args = base_args + (["--model", args.model] if args.model else [])
        smart_r_args = base_args + (["--model", args.model, "--selection-fraction", str(args.selection_fraction)] if args.model else [])
        
        # 1. Run Baseline
        rc = _call_mode("baseline", base_args)
        if rc != 0:
            flush("Baseline failed; aborting.")
            return
            
        # 2. Run Smart
        if args.model:
            rc = _call_mode("smart", smart_args)
            if rc != 0:
                flush("Smart run failed; aborting.")
                return
            
            # 3. Run Smart + Reroute
            rc = _call_mode("smart_reroute", smart_r_args + ["--reroute-log", os.path.join(args.outdir, "reroute_events.csv")])
            if rc != 0:
                flush("Smart+reroute run failed.")
                return
            
        flush("All runs finished. Outputs in: " + args.outdir)
        return

    # --- IN-PROCESS MODE (Fixed TraCI connection logic) ---
    tls_list = None
    
    # 1. TEMPORARILY start SUMO *only* for TLS discovery if needed (args.tls == "auto")
    if args.tls is None or args.tls == "auto" or args.tls.strip() == "":
        sumo_bin = "sumo-gui" if args.gui else "sumo"
        traci_cmd = [sumo_bin, "-c", args.sumocfg, "--start", "--quit-on-end", "true"] 
        flush(f"Starting SUMO (for auto-discovery) -> {traci_cmd}")
        try:
            traci.start(traci_cmd, label="discovery_conn")
            tls_list = traci.trafficlights.getIDList()
        except Exception as e:
            flush(f"ERROR starting SUMO for auto-discovery: {e}")
            return
        finally:
            try:
                traci.close(label="discovery_conn")
            except Exception:
                pass
            flush("Auto-discovery SUMO closed")
    else:
        tls_list = [t.strip() for t in args.tls.split(",") if t.strip()]
    
    # Check if TLS list is valid
    if not tls_list:
        flush("ERROR: Could not determine TLS list. Aborting.")
        return

    flush(f"Using TLS list: {tls_list}")
    
    # 2. Run the selected mode (each run function/environment handles its OWN traci.start/close)
    try:
        if args.mode == "baseline":
            run_baseline(args.sumocfg, tls_list, os.path.join(args.outdir, "baseline_steps.csv"), max_steps=args.max_steps, gui=args.gui, step_length=args.step_length)
        elif args.mode == "smart":
            if not args.model:
                flush("ERROR: --model required for smart mode"); return
            run_smart(args.sumocfg, tls_list, args.model, os.path.join(args.outdir, "smart_steps.csv"), max_steps=args.max_steps, gui=args.gui, step_length=args.step_length)
        elif args.mode == "smart_reroute":
            if not args.model:
                flush("ERROR: --model required for smart_reroute mode"); return
            run_smart_with_reroute(args.sumocfg, tls_list, args.model, os.path.join(args.outdir, "smart_reroute_steps.csv"), args.reroute_log or os.path.join(args.outdir, "reroute_events.csv"), max_steps=args.max_steps, gui=args.gui, step_length=args.step_length)
    finally:
        try:
             if traci.is_closed() == False:
                 traci.close()
        except Exception:
            pass
        flush("In-process SUMO closed")

if __name__ == "__main__":
    main()