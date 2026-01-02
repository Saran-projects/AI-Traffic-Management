# traci_debug_ids.py
import os, sys, time
SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    raise RuntimeError("SUMO_HOME not set")
SUMO_BINARY = os.path.join(SUMO_HOME, "bin", "sumo")
cfg_to_use = "sumo_example/mini.sumocfg"

import traci
print("Starting SUMO with config:", cfg_to_use)
traci.start([SUMO_BINARY, "-c", cfg_to_use, "--step-length", "1.0", "--no-step-log", "true"] )

try:
    for _ in range(3):
        traci.simulationStep()
    print("junction IDs:", traci.junction.getIDList())
    print("trafficlight IDs:", traci.trafficlight.getIDList())
    print("edge IDs (sample 10):", traci.edge.getIDList()[:10])
    print("lane IDs (sample 10):", traci.lane.getIDList()[:10])
    print("vehicle IDs:", traci.vehicle.getIDList())
    print("done")
finally:
    traci.close()
