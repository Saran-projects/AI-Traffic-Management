# env_test.py
from sumo_env import SumEnv

env = SumEnv(sumo_cfg="sumo_example/mini.sumocfg", tls_id="C", step_length=1.0, gui=False, max_episode_steps=50)
obs = env.reset()
print("Initial obs shape:", obs.shape)
done = False
total = 0.0
while not done:
    a = env.sample_action()
    obs, r, done, info = env.step(a)
    total += r
    if info["step"] % 10 == 0:
        env.render()
print("Done. Total reward:", total)
env.close()
