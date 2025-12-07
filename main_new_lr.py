import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from typing import Dict



class Discretizer:
    def __init__(self, env: gym.Env, n_pos_bins: int = 24, n_vel_bins: int = 24):
        self.n_pos_bins = n_pos_bins
        self.n_vel_bins = n_vel_bins

        self.pos_min = env.observation_space.low[0]
        self.pos_max = env.observation_space.high[0]
        self.vel_min = env.observation_space.low[1]
        self.vel_max = env.observation_space.high[1]

        self.pos_bins = np.linspace(self.pos_min, self.pos_max, n_pos_bins - 1)
        self.vel_bins = np.linspace(self.vel_min, self.vel_max, n_vel_bins - 1)

    @property
    def n_states(self) -> int:
        return self.n_pos_bins * self.n_vel_bins
    
    def obs_to_state(self, obs: np.ndarray) -> int:
        pos, vel = obs
        pos_idx = np.digitize(pos, self.pos_bins)
        vel_idx = np.digitize(vel, self.vel_bins)
        return pos_idx * self.n_vel_bins + vel_idx
    

class TabularAgent:
    def __init__(
            self,
            n_states: int,
            n_actions: int,
            algo: str = "q_learning",
            alpha: float = 0.1,
            gamma: float = 0.99,
            epsilon_start: float = 1.0,
            epsilon_min: float = 0.01,
            epsilon_decay: float = 0.999,
    ):
        assert algo in ["q_learning", "sarsa"]

        self.algo = algo
        self.n_actions = n_actions
        self.gamma = gamma
        self.alpha = alpha

        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.Q = np.zeros((n_states, n_actions), dtype=np.float32)

    def select_action(self, state: int) -> int:
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))
    
    def update_epsilon(self):
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
    
    def update(self, state, action, reward, next_state, next_action=None):
        if self.algo == "q_learning":
            td_target = reward + self.gamma * np.max(self.Q[next_state])
        else:
            td_target = reward + self.gamma * self.Q[next_state, next_action]
        
        self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])

def train_one_run(
        env_name,
        algo,
        reward_mode,
        n_episodes,
        max_steps,
        n_pos_bins,
        n_vel_bins,
        alpha,
        gamma,
        epsilon_start,
        epsilon_min,
        epsilon_decay,
        potential_scale,
        seed,
) -> Dict[str, np.ndarray]:
    
    env = gym.make(env_name)
    env.reset(seed=seed)
    np.random.seed(seed)

    discretizer = Discretizer(env, n_pos_bins, n_vel_bins)
    agent = TabularAgent(
        n_states=discretizer.n_states,
        n_actions=env.action_space.n,
        algo=algo,
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
    )

    episode_rewards = np.zeros(n_episodes)

    for ep in range(n_episodes):
        obs, _ = env.reset()
        state = discretizer.obs_to_state(obs)
        action = agent.select_action(state)

        total_reward = 0

        for t in range(max_steps):
            pos, vel = obs
            obs_next, reward, terminated, truncated, _ = env.step(action)
            next_state = discretizer.obs_to_state(obs_next)
            pos_next, vel_next = obs_next

            if reward_mode == "potential":
                phi_now = pos + potential_scale * vel
                phi_next = pos_next + potential_scale * vel_next
                reward += gamma * phi_next - phi_now
            
            if agent.algo == "sarsa":
                next_action = agent.select_action(next_state)
                agent.update(state, action, reward, next_state, next_action)
            else:
                agent.update(state, action, reward, next_state)

            total_reward += reward
            state = next_state
            action = agent.select_action(state)

            if terminated or truncated:
                break
        
        episode_rewards[ep] = total_reward
        agent.update_epsilon()

    env.close()
    return {"rewards": episode_rewards}


def moving_average(x, window=50):
    c = np.cumsum(np.insert(x, 0, 0))
    ma = (c[window:] - c[:-window]) / window
    pad = np.full(window - 1, ma[0])
    return np.concatenate([pad, ma])


def plot_alpha_sensitivity(alpha_results, seeds, save_dir):
    plt.figure(figsize=(12, 6))
    n_seeds = len(seeds)

    for alpha, res in alpha_results.items():
        rewards = res["rewards"]
        mean = moving_average(rewards.mean(axis=0))
        std = moving_average(rewards.std(axis=0))
        ci = 1.96 * std / np.sqrt(n_seeds)

        x = np.arange(len(mean))
        plt.plot(x, mean, label=f"alpha={alpha}")
        plt.fill_between(x, mean - ci, mean + ci, alpha=0.2)

    plt.xlabel("Episodes")
    plt.ylabel("Moving Avg Reward (50)")
    plt.title("Learning Rate Sensitivity (QL_potential)")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    fig_path = os.path.join(save_dir, "alpha_sensitivity.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"[DONE] Saved: {fig_path}")


def create_unique_folder(base="results"):
    os.makedirs(base, exist_ok=True)
    run_id = len([f for f in os.listdir(base) if f.startswith("lr_run_")]) + 1
    path = os.path.join(base, f"lr_run_{run_id:03d}")
    os.makedirs(path)
    return path


def run_alpha_experiment(
    env_name="MountainCar-v0",
    n_episodes=5000,
    max_steps=300,
    alphas=[0.03, 0.1, 0.4],
    seeds=[0, 1, 2, 3, 4],
):
    
    save_dir = create_unique_folder("results")
    print(f"[RUN] Learning rate sensitivity experiment -> {save_dir}")

    alpha_results = {}

    for alpha in alphas:
        print(f"\n[INFO] Running alpha={alpha}")
        rewards_list = []

        for seed in seeds:
            res = train_one_run(
                env_name=env_name,
                algo="q_learning",
                reward_mode="potential",
                n_episodes=n_episodes,
                max_steps=max_steps,
                n_pos_bins=24,
                n_vel_bins=24,
                alpha=alpha,
                gamma=0.99,
                epsilon_start=1.0,
                epsilon_min=0.01,
                epsilon_decay=0.999,
                potential_scale=0.01,
                seed=seed,
            )
            rewards_list.append(res["rewards"])
        
        alpha_results[alpha] = {"rewards": np.stack(rewards_list)}
    
    plot_alpha_sensitivity(alpha_results, seeds, save_dir)

    print("\n[COMPLETE] learning rate sensitivity experiment finished.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="MountainCar-v0")
    parser.add_argument("--episodes", type=int, default=5000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_alpha_experiment(
        env_name=args.env,
        n_episodes=args.episodes,
        alphas=[0.03, 0.1, 0.4],
        seeds=[0, 1, 2, 3, 4],
    )


    
