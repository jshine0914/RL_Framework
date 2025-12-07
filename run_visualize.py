import numpy as np
import gymnasium as gym
from main_new import Discretizer



def render_episode(env_name, Q, discretizer, max_steps=300):
    env = gym.make(env_name, render_mode="human")
    obs, _ = env.reset()
    state = discretizer.obs_to_state(obs)

    for _ in range(max_steps):
        action = np.argmax(Q[state])
        obs, reward, terminated, truncated, _ = env.step(action)
        state = discretizer.obs_to_state(obs)

        if terminated or truncated:
            break
    
    env.close()


def main():
    
    env_name = "MountainCar-v0"

    Q_path = "results/run_002/Q_QL_sparse_seed1.npy"

    print(f"[LOAD] Loading Q-table from: {Q_path}")
    Q = np.load(Q_path)

    env = gym.make(env_name)
    discretizer = Discretizer(env)

    print("[RUN] Visualizing agent behavior...\n")
    render_episode(env_name, Q, discretizer)

    print("[DONE] Visualization finished.")


if __name__ == "__main__":
    main()


