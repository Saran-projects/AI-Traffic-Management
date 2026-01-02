# eval_multi.py
import argparse
import torch
import numpy as np
from multi_env import MultiJunctionEnv
from dqn_agent import MLP  # <-- import your training network


def evaluate(sumocfg, tls_ids, model_path, gui=False, max_steps=500):
    print(f"Loading model: {model_path}")

    # 1. Create environment
    env = MultiJunctionEnv(sumocfg=sumocfg, tls_ids=tls_ids, gui=gui)
    obs = env.reset()

    obs_size = len(obs)
    action_size = env.action_space_size

    # 2. Recreate EXACT SAME NETWORK as training
    model = MLP(input_dim=obs_size,
                output_dim=action_size,
                hidden_sizes=(128, 128))

    # 3. Load state_dict
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)

    model.eval()

    total_reward = 0.0

    for step in range(max_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            qvalues = model(obs_tensor)
            action = int(torch.argmax(qvalues).item())

        obs, reward, done, info = env.step(action)
        total_reward += reward

        if done:
            print(f"Episode ended early at step {step}")
            break

    env.close()
    print("Evaluation finished.")
    print("Total reward:", total_reward)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sumocfg", type=str, required=True)
    parser.add_argument("--tls", type=str, required=True,
                        help="Comma separated list of TLS ids")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()

    tls_ids = args.tls.split(",")

    evaluate(
        sumocfg=args.sumocfg,
        tls_ids=tls_ids,
        model_path=args.model,
        gui=args.gui,
        max_steps=args.max_steps
    )
