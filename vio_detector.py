#!/usr/bin/env python3
"""
violation_detector.py – working version
Colors vehicles:
- Green = normal
- White = violators
- Orange = priority
Also logs violations to CSV.
"""

import argparse
import sys
import time
import csv

try:
    import traci
    import traci.constants as tc
except Exception:
    traci = None

NORMAL_COLOR = (0, 255, 0, 255)       # green
VIOLATION_COLOR = (255, 255, 255, 255)  # white
PRIORITY_COLOR = (255, 165, 0, 255)   # orange


def is_priority_vehicle(vid: str) -> bool:
    try:
        vt = traci.vehicle.getTypeID(vid).lower()
        if "emerg" in vt or "vip" in vt:
            return True
        p = traci.vehicle.getParameter(vid, "priority")
        if p == "1":
            return True
    except Exception:
        pass
    return False


# CSV logger
csv_file = None
csv_writer = None

def init_csv():
    global csv_file, csv_writer
    csv_file = open("violations_log.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["sim_time", "vehicle_id", "violations"])


def detect_and_color():
    global csv_writer

    try:
        vids = traci.vehicle.getIDList()
    except:
        return

    for vid in vids:
        try:
            if is_priority_vehicle(vid):
                traci.vehicle.setColor(vid, PRIORITY_COLOR)
                continue

            viol = traci.vehicle.getInvalidatedCount(vid)

            if viol > 0:
                traci.vehicle.setColor(vid, VIOLATION_COLOR)

                csv_writer.writerow([traci.simulation.getTime(), vid, viol])

            else:
                traci.vehicle.setColor(vid, NORMAL_COLOR)

        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", required=True)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-steps", type=int, default=3600)
    args = parser.parse_args()

    if traci is None:
        print("TraCI missing. Install SUMO.")
        sys.exit(1)

    sumo_binary = "sumo-gui" if args.gui else "sumo"
    cmd = [sumo_binary, "-c", args.sumocfg, "--start"]

    # VERY IMPORTANT FOR GUI COLORING!
    cmd += ["--gui-settings-file", ""]   # force GUI to apply real-time updates

    traci.start(cmd)

    init_csv()

    print("Running violation detector…")

    for i in range(args.max_steps):
        traci.simulationStep()
        detect_and_color()

    csv_file.close()
    traci.close()
    print("Done. CSV saved as violations_log.csv")


if __name__ == "__main__":
    main()
