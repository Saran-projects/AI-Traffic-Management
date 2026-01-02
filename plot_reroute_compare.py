# plot_reroute_compare.py
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def plot_pair(xcol, ycol, a_csv, b_csv, label_a, label_b, outpath):
    a = pd.read_csv(a_csv)
    b = pd.read_csv(b_csv)
    plt.figure(figsize=(10,4))
    plt.plot(a[xcol], a[ycol], label=label_a)
    plt.plot(b[xcol], b[ycol], label=label_b)
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="eval_reroute_outputs")
    args = parser.parse_args()
    od = args.outdir
    baseline = os.path.join(od,"baseline_steps.csv")
    smart = os.path.join(od,"smart_steps.csv")
    smart_reroute = os.path.join(od,"smart_reroute_steps.csv")

    # total wait comparison
    plot_pair("sim_time","total_wait", baseline, smart, "baseline","smart", os.path.join(od,"wait_base_vs_smart.png"))
    plot_pair("sim_time","total_wait", baseline, smart_reroute, "baseline","smart+reroute", os.path.join(od,"wait_base_vs_smartroute.png"))
    plot_pair("sim_time","total_wait", smart, smart_reroute, "smart","smart+reroute", os.path.join(od,"wait_smart_vs_smartroute.png"))

    # avg speed comparison
    plot_pair("sim_time","avg_speed", baseline, smart, "baseline","smart", os.path.join(od,"speed_base_vs_smart.png"))
    plot_pair("sim_time","avg_speed", baseline, smart_reroute, "baseline","smart+reroute", os.path.join(od,"speed_base_vs_smartroute.png"))

    print("Saved plots to", od)
