# evaluate.py
import os
import argparse
import time
import csv
from collections import defaultdict

import numpy as np
import torch

from dqn_agent import DQNAgent
from sumo_env import SumEnv


def infer_sizes_from_env(env, sample_count=200):
    """Infer obs_size and action_size from env by calling reset() and sampling actions."""
    obs = env.reset()
    if isinstance(obs, (tuple, list)):
        obs = obs[0]
    obs_arr = np.asarray(obs, dtype=np.float32).flatten()
    obs_size = obs_arr.shape[0]

    # attempt common attributes
    action_size = None
    if hasattr(env, "action_space") and hasattr(env.action_space, "n"):
        try:
            action_size = int(env.action_space.n)
        except Exception:
            action_size = None

    if action_size is None:
        # try common fallbacks
        for attr in ("get_action_count", "action_count", "n_actions", "num_actions"):
            if hasattr(env, attr):
                try:
                    val = getattr(env, attr)
                    action_size = int(val() if callable(val) else val)
                    break
                except Exception:
                    pass

    if action_size is None:
        # sample env.sample_action to inspect discrete actions
        seen = set()
        for _ in range(sample_count):
            a = env.sample_action()
            try:
                seen.add(int(a))
            except Exception:
                seen.add(a)
        if len(seen) > 0:
            try:
                max_a = max(seen)
                if min(seen) == 0 and max_a < 1000:
                    action_size = max_a + 1
                else:
                    action_size = len(seen)
            except Exception:
                action_size = len(seen)

    if action_size is None:
        action_size = 2

    env.reset()
    return obs_size, action_size


def evaluate(env, agent, episodes=5, max_steps=1000, render=False, save_csv=None):
    """Run the agent for `episodes` episodes (no training). Returns metrics."""
    results = []
    metrics_summary = defaultdict(list)

    for ep in range(1, episodes + 1):
        obs = env.reset()
        if isinstance(obs, (tuple, list)):
            obs = obs[0]
        state = np.asarray(obs, dtype=np.float32).flatten()

        ep_reward = 0.0
        done = False
        step = 0

        # optional per-episode logging
        per_step_info = []

        while not done and step < max_steps:
            action = agent.act(state, epsilon=0.0)  # greedy
            next_obs, reward, done, info = env.step(action)
            if isinstance(next_obs, (tuple, list)):
                next_obs = next_obs[0]
            next_state = np.asarray(next_obs, dtype=np.float32).flatten()

            ep_reward += float(reward)
            state = next_state
            step += 1

            if render:
                # small sleep so GUI has time to update (tune as needed)
                time.sleep(0.01)

            # collect any info values you'd like to save per step (if env provides them)
            # for example: info.get('waiting_time'), info.get('queue_length')
            per_step_info.append({
                "step": step,
                "reward": float(reward),
                **{k: info.get(k) for k in info.keys()}
            })

        results.append({"episode": ep, "steps": step, "reward": ep_reward})
        metrics_summary["episode_rewards"].append(ep_reward)
        metrics_summary["episode_steps"].append(step)

        # optionally write per-episode step info to CSV
        if save_csv:
            csv_file = f"{save_csv}_ep{ep}.csv"
            keys = set()
            for row in per_step_info:
                keys.update(row.keys())
            keys = sorted(keys)
            with open(csv_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for row in per_step_info:
                    writer.writerow(row)

            print(f"Wrote per-step CSV: {csv_file}")

        print(f"[Eval] Episode {ep}/{episodes} Reward={ep_reward:.3f} Steps={step}")

    # summary
    avg_reward = float(np.mean(metrics_summary["episode_rewards"])) if metrics_summary["episode_rewards"] else float("nan")
    avg_steps = float(np.mean(metrics_summary["episode_steps"])) if metrics_summary["episode_steps"] else float("nan")
    print(f"\nEvaluation finished over {episodes} episodes. Avg reward={avg_reward:.3f}, Avg steps={avg_steps:.1f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", type=str, required=True)
    parser.add_argument("--tls_id", type=str, default="junction_1")
    parser.add_argument("--step_length", type=float, default=5.0)
    parser.add_argument("--gui", action="store_true", help="Run SUMO GUI (slower).")
    parser.add_argument("--model", type=str, default="models/dqn_final.pth", help="Path to saved model")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--save-csv-prefix", type=str, default=None, help="If set, saves per-step CSV files with this prefix")
    args = parser.parse_args()

    print("Creating SUMO environment...")
    env = SumEnv(sumo_cfg=args.sumocfg, tls_id=args.tls_id, step_length=args.step_length, gui=args.gui)

    obs_size, action_size = infer_sizes_from_env(env)
    print(f"Inferred obs_size={obs_size}, action_size={action_size}")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    agent = DQNAgent(obs_size, action_size, device=device)

    # load model weights if available
    if args.model and os.path.exists(args.model):
        print("Loading model:", args.model)
        agent.load(args.model)
    else:
        print("Warning: model not found at", args.model)

    try:
        evaluate(env, agent, episodes=args.episodes, max_steps=args.max_steps, render=args.gui, save_csv=args.save_csv_prefix)
    finally:
        try:
            env.close()
        except Exception:
            pass
