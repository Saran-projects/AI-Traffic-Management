
# traci_test.py
import os, sys, time
SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    raise RuntimeError("SUMO_HOME not set")
SUMO_BINARY = os.path.join(SUMO_HOME, "bin", "sumo")   # use sumo-gui here if you want GUI
cfg_to_use = "sumo_example/mini.sumocfg"

if not os.path.exists(cfg_to_use):
    print("Example config not found at", cfg_to_use)
    print("Edit cfg_to_use in this file to point to your own .sumocfg,")
    sys.exit(1)

import traci
print("Starting SUMO with config:", cfg_to_use)
traci.start([SUMO_BINARY, "-c", cfg_to_use, "--step-length", "1.0", "--no-step-log", "true"])
try:
    for step in range(10):
        traci.simulationStep()
        sim_time = traci.simulation.getCurrentTime() / 1000.0
        vehs = traci.vehicle.getIDList()
        print(f"step={step+1} sim_time={sim_time:.1f}s vehicles_in_sim={len(vehs)}")
        time.sleep(0.1)
finally:
    traci.close()
    print("SUMO closed cleanly")
