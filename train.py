# train.py
import os
import argparse
from collections import deque
import numpy as np
import torch
from dqn_agent import DQNAgent
from sumo_env import SumEnv  


TRAIN_EVERY = 4  

def infer_sizes(env, reset_once=True, sample_count=500):
    
    if reset_once:
        obs = env.reset()
    else:
        obs = env.reset()

    
    if isinstance(obs, (tuple, list)):
        obs = obs[0]

    obs_arr = np.asarray(obs, dtype=np.float32).flatten()
    obs_size = obs_arr.shape[0]

    # 1) try common attributes
    action_size = None
    if hasattr(env, "action_space") and hasattr(env.action_space, "n"):
        try:
            action_size = int(env.action_space.n)
        except Exception:
            action_size = None

    if action_size is None:
        # 2) try other common attrs
        for attr in ("get_action_count", "action_count", "n_actions", "num_actions"):
            if hasattr(env, attr):
                try:
                    action_size = int(getattr(env, attr)())
                    break
                except Exception:
                    try:
                        action_size = int(getattr(env, attr))
                        break
                    except Exception:
                        pass

    if action_size is None:
        # 3) fallback: sample actions repeatedly to estimate discrete action set
        seen = set()
        for _ in range(sample_count):
            a = env.sample_action()
            seen.add(int(a))
            # if we see many distinct values assume we've found the set
            if len(seen) > 20:
                break
        # if actions are small ints starting at 0, infer max+1
        if len(seen) > 0:
            max_a = max(seen)
            if min(seen) == 0 and max_a < 1000:
                action_size = max_a + 1
            else:
                # if actions are arbitrary integers but limited set, use len(seen)
                action_size = len(seen)

    # final fallback
    if action_size is None:
        action_size = 2

    # reset env once more to ensure fresh start
    env.reset()
    return obs_size, action_size


def train(
    env,
    agent: DQNAgent,
    episodes=500,
    max_steps_per_episode=1000,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_steps=20000,
    log_interval=10,
    save_dir="models",
    early_stop_avg_reward=None,
):
    os.makedirs(save_dir, exist_ok=True)
    rewards = []
    reward_window = deque(maxlen=100)
    total_steps = 0
    epsilon = eps_start

    for ep in range(1, episodes + 1):
        obs = env.reset()
        if isinstance(obs, (tuple, list)):
            obs = obs[0]
        state = np.asarray(obs, dtype=np.float32).flatten()

        ep_reward = 0.0
        done = False
        step = 0

        while not done and step < max_steps_per_episode:
            # linear epsilon decay based on env steps
            epsilon = max(eps_end, eps_start - (eps_start - eps_end) * (total_steps / max(1, eps_decay_steps)))
            action = agent.act(state, epsilon)

            next_obs, reward, done, info = env.step(action)
            if isinstance(next_obs, (tuple, list)):
                next_obs = next_obs[0]
            next_state = np.asarray(next_obs, dtype=np.float32).flatten()

            # store transition
            agent.store(state, action, reward, next_state, done)

            # perform update only every TRAIN_EVERY env steps (reduces CPU spikes)
            if total_steps % TRAIN_EVERY == 0:
                loss = agent.update()
            else:
                loss = None

            state = next_state
            ep_reward += float(reward)
            total_steps += 1
            step += 1

        rewards.append(ep_reward)
        reward_window.append(ep_reward)

        if ep % log_interval == 0 or ep == 1:
            avg_last100 = float(np.mean(reward_window)) if len(reward_window) > 0 else float("nan")
            avg_recent = float(np.mean(rewards[-log_interval:])) if len(rewards) >= log_interval else float(np.mean(rewards))
            print(f"[Episode {ep}/{episodes}] steps_total={total_steps} ep_reward={ep_reward:.3f} avg_last_{len(reward_window)}={avg_last100:.3f} epsilon={epsilon:.3f}")

        if ep % log_interval == 0:
            ckpt = os.path.join(save_dir, f"dqn_ep{ep}.pth")
            agent.save(ckpt)

        if early_stop_avg_reward is not None and len(reward_window) == reward_window.maxlen:
            if np.mean(reward_window) >= early_stop_avg_reward:
                print(f"Solved at episode {ep}! avg reward (last {reward_window.maxlen}) = {np.mean(reward_window):.3f}")
                agent.save(os.path.join(save_dir, "dqn_solved.pth"))
                break

    agent.save(os.path.join(save_dir, "dqn_final.pth"))
    print("Training finished. Final model saved to", save_dir)
    return rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", type=str, default="your_sim.sumocfg")
    parser.add_argument("--tls_id", type=str, default="junction_1")
    parser.add_argument("--step_length", type=float, default=5.0)
    parser.add_argument("--gui", action="store_true", help="Run SUMO GUI (slower).")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--min-buffer", type=int, default=1000)
    parser.add_argument("--target-update", type=int, default=1000)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-steps", type=int, default=20000)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--early-stop-avg", type=float, default=None)
    args = parser.parse_args()

    # create env (adjust parameters if your SumEnv signature differs)
    env = SumEnv(sumo_cfg=args.sumocfg, tls_id=args.tls_id, step_length=args.step_length, gui=args.gui)

    obs_size, action_size = infer_sizes(env)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Inferred obs_size={obs_size}, action_size={action_size}, device={device}")

    agent = DQNAgent(
        obs_size,
        action_size,
        device=device,
        hidden_sizes=tuple(args.hidden_sizes),
        lr=args.lr,
        gamma=args.gamma,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        target_update_freq=args.target_update,
        min_buffer_size=args.min_buffer,
    )

    # auto-resume if interrupted checkpoint exists
    resume_path = os.path.join(args.save_dir, "dqn_interrupted.pth")
    if os.path.exists(resume_path):
        try:
            print("Resuming from checkpoint:", resume_path)
            agent.load(resume_path)
        except Exception as e:
            print("Failed to load resume checkpoint:", e)

    # run training with graceful interrupt/save/cleanup
    try:
        train(
            env,
            agent,
            episodes=args.episodes,
            max_steps_per_episode=args.max_steps,
            eps_start=args.eps_start,
            eps_end=args.eps_end,
            eps_decay_steps=args.eps_decay_steps,
            log_interval=args.log_interval,
            save_dir=args.save_dir,
            early_stop_avg_reward=args.early_stop_avg
        )
    except KeyboardInterrupt:
        # save model on Ctrl+C
        print("\nKeyboardInterrupt received — saving model and closing environment...")
        try:
            os.makedirs(args.save_dir, exist_ok=True)
            agent.save(os.path.join(args.save_dir, "dqn_interrupted.pth"))
            print("Saved checkpoint to", os.path.join(args.save_dir, "dqn_interrupted.pth"))
        except Exception as e:
            print("Failed to save checkpoint on interrupt:", e)
    finally:
        # ensure SUMO closes cleanly
        try:
            env.close()
        except Exception:
            pass
