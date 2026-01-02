import pandas as pd
import matplotlib.pyplot as plt
import sys

def plot_priority_log(filepath):
    """
    Loads the priority manager log, analyzes events over time, 
    and plots the cumulative count of active reservations and slow-down commands.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Log file not found at {filepath}")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        sys.exit(1)

    print(f"Successfully loaded {len(df)} events from {filepath}")
    
    # --- Data Processing ---
    
    # Convert 'time' column to integer steps for grouping
    df['step'] = df['time'].round().astype(int)
    
    # 1. Calculate Active Reservations (Count events by type)
    # Assign weights: +1 for creation, -1 for release
    df['reserve_change'] = df['event'].apply(
        lambda x: 1 if x == 'reserve_created' else (-1 if x == 'reserve_released' else 0)
    )
    
    # 2. Calculate Active Slow Down Commands (Count slow-down/restore events)
    # Note: 'restore_speed' often runs after 'reserve_released'
    df['slow_change'] = df['event'].apply(
        lambda x: 1 if x == 'slow_down' else (-1 if x == 'restore_speed' else 0)
    )

    # Group by step and calculate cumulative sum
    reserve_ts = df.groupby('step')['reserve_change'].sum().cumsum().fillna(0)
    slow_ts = df.groupby('step')['slow_change'].sum().cumsum().fillna(0)

    # --- Plotting ---
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot Active Reservations (Primary Axis)
    color = 'tab:blue'
    ax1.set_xlabel('Simulation Time (Steps)')
    ax1.set_ylabel('Active Reservations (Count)', color=color)
    ax1.step(reserve_ts.index, reserve_ts.values, where='post', color=color, label='Active Reservations')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Plot Slow-Down Commands (Secondary Axis)
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Cumulative Slow/Reroute Commands', color=color)
    ax2.step(slow_ts.index, slow_ts.values, where='post', color=color, label='Cumulative Slow/Reroute Commands')
    ax2.tick_params(axis='y', labelcolor=color)

    # Title and Legend
    plt.title('Priority Manager Activity Over Time (Active Reservations vs. Slow Commands)')
    
    # Combine legends
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')

    # --- THE FIX: Replace plt.show() with plt.savefig() ---
    output_filename = filepath.replace(".csv", "_analysis.png")
    plt.savefig(output_filename, bbox_inches='tight')
    print(f"\n--- Plot saved successfully to {output_filename} ---")
    plt.close(fig)
    # ----------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prio_eval.py <path_to_prio_log.csv>")
        sys.exit(1)
        
    log_file_path = sys.argv[1]
    plot_priority_log(log_file_path)