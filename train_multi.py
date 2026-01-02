
import os
import argparse
import numpy as np
from dqn_agent import DQNAgent
from multi_env import MultiJunctionEnv

def train(env, agent, episodes=200, max_steps_per_episode=1000, eps_start=1.0, eps_end=0.05, eps_decay_steps=20000, log_interval=10, save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)
    total_steps = 0
    epsilon = eps_start
    for ep in range(1, episodes+1):
        obs = env.reset()
        ep_reward = 0.0
        done = False
        step = 0
        while not done and step < max_steps_per_episode:
            epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (total_steps / max(1, eps_decay_steps)))
            action = agent.act(obs, epsilon)
            next_obs, reward, done, info = env.step(action)
            agent.store(obs, action, reward, next_obs, done)
            loss = agent.update()
            obs = next_obs
            ep_reward += float(reward)
            total_steps += 1
            step += 1
        print(f"[Episode {ep}/{episodes}] steps_total={total_steps} ep_reward={ep_reward:.3f} epsilon={epsilon:.3f}")
        if ep % log_interval == 0:
            agent.save(os.path.join(save_dir, f"dqn_multi_ep{ep}.pth"))
    agent.save(os.path.join(save_dir, "dqn_multi_final.pth"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", type=str, required=True)
    parser.add_argument("--tls", type=str, default=None, help="comma separated TLS ids or 'auto'")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--step-length", type=float, default=1.0)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    tls_ids = None
    if args.tls and args.tls != "auto":
        tls_ids = [t.strip() for t in args.tls.split(",") if t.strip()]

    # Create env — env will start SUMO during initialization/reset and auto-discover phase counts
    env = MultiJunctionEnv(sumocfg=args.sumocfg, tls_ids=tls_ids if tls_ids is not None else [], step_length=args.step_length, gui=args.gui)

    # If the user passed no tls and left list empty, MultiJunctionEnv already used traci to discover TLS.
    # Determine obs/action sizes
    obs = env.reset()
    obs_size = int(np.prod(obs.shape))
    action_size = env.action_space_size
    print("obs_size=", obs_size, "action_size=", action_size)

    agent = DQNAgent(obs_size, action_size, lr=args.lr, batch_size=args.batch_size, buffer_size=100000, min_buffer_size=1000, target_update_freq=1000)
    train(env, agent, episodes=args.episodes, max_steps_per_episode=args.max_steps, eps_start=1.0, eps_end=0.05, eps_decay_steps=20000, log_interval=10, save_dir=args.save_dir)
