import pandas as pd
import matplotlib.pyplot as plt
import os

# === Step 1: Load CSV ===
# Change filename to eval_log_ep2.csv or eval_log_ep3.csv if needed
csv_file = "eval_log_ep3.csv"
df = pd.read_csv(csv_file)

# === Step 2: Create output folder ===
os.makedirs("plots", exist_ok=True)
base_name = os.path.splitext(os.path.basename(csv_file))[0]

# === Step 3: Create combined figure ===
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
fig.suptitle(f"Evaluation Results: {base_name}", fontsize=14)

# --- Subplot 1: Reward ---
axes[0].plot(df["step"], df["reward"], color="blue")
axes[0].set_ylabel("Reward")
axes[0].set_title("Reward over Time")
axes[0].grid(True)

# --- Subplot 2: Total Waiting Time ---
axes[1].plot(df["step"], df["total_wait"], color="orange")
axes[1].set_ylabel("Total Wait (s)")
axes[1].set_title("Total Waiting Time over Time")
axes[1].grid(True)

# --- Subplot 3: Phase ---
axes[2].plot(df["step"], df["phase"], color="green")
axes[2].set_ylabel("Phase (0–3)")
axes[2].set_xlabel("Simulation Step")
axes[2].set_title("Traffic Light Phase over Time")
axes[2].grid(True)

plt.tight_layout(rect=[0, 0, 1, 0.96])

# === Step 4: Save combined figure ===
out_path = f"plots/{base_name}_summary.png"
plt.savefig(out_path)
plt.close()

print(f"✅ Combined plot saved to {out_path}")
