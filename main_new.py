import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from typing import Dict, List
from datetime import datetime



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
    
    assert reward_mode in ["sparse", "potential"]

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
    episode_lengths = np.zeros(n_episodes)
    success_flags = np.zeros(n_episodes)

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
            action = next_action if agent.algo == "sarsa" else agent.select_action(state)

            if terminated or truncated:
                if pos_next >= 0.5:
                    success_flags[ep] = 1
                break

        episode_rewards[ep] = total_reward
        episode_lengths[ep] = t + 1
        agent.update_epsilon()
    
    env.close()

    return {
        "rewards": episode_rewards,
        "lengths": episode_lengths,
        "success": success_flags,
        "Q": agent.Q,
    }


def moving_average(x, window=50):
    c = np.cumsum(np.insert(x, 0, 0))
    ma = (c[window:] - c[:-window]) / window
    pad = np.full(window - 1, ma[0])
    return np.concatenate([pad, ma])


def save_markdown_summary(all_results, seeds, save_dir):
    last = 500

    md_path = os.path.join(save_dir, "summary.md")
    lines = []
    lines.append("# Experiment Summary\n")
    lines.append("| Config | Avg Return | Avg Length | Success Rate |")
    lines.append("|--------|------------|------------|--------------|")

    for name, res in all_results.items():
        avg_r = res["rewards"][:, -last:].mean()
        avg_l = res["lengths"][:, -last:].mean()
        succ = res["success"][:, -last:].mean() * 100

        lines.append(f"| {name} | {avg_r:.3f} | {avg_l:.2f} | {succ:.1f}% |")
    
    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    print(f"[DONE] Summary saved -> {md_path}")


def plot_results(all_results, seeds, save_dir):
    n_seeds = len(seeds)
    plt.figure(figsize=(10, 6))

    for name, res in all_results.items():
        rewards = res["rewards"]
        mean = moving_average(rewards.mean(axis=0))
        std = moving_average(rewards.std(axis=0))
        ci = 1.96 * std / np.sqrt(n_seeds)

        x = np.arange(len(mean))
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - ci, mean + ci, alpha=0.2)
    
    plt.xlabel("Episodes")
    plt.ylabel("Moving Avg Reward (50)")
    plt.title("MountainCar: Potential-based Reward Shaping")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    fig_path = os.path.join(save_dir, "return_curves.png")
    plt.savefig(fig_path)
    plt.close()

    print(f"[DONE] Plot saved -> {fig_path}")


def create_unique_folder(base="results"):
    os.makedirs(base, exist_ok=True)
    run_id = len([d for d in os.listdir(base) if d.startswith("run_")]) + 1
    path = os.path.join(base, f"run_{run_id:03d}")
    os.makedirs(path)
    return path


def run_experiment_group(
        env_name="MountainCar-v0",
        n_episodes=5000,
        max_steps=300,
        n_pos_bins=24,
        n_vel_bins=24,
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.999,
        potential_scale=0.01,
        seeds=None,
):
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    save_dir = create_unique_folder("results")
    print(f"\n[RUN] Saving results to: {save_dir}")
    print(f"[RUN] Seeds: {seeds}")

    configs = [
        {"name": "QL_sparse", "algo": "q_learning", "reward_mode": "sparse"},
        {"name": "QL_potential", "algo": "q_learning", "reward_mode": "potential"},
        {"name": "SARSA_potential", "algo": "sarsa", "reward_mode": "potential"},
    ]

    all_results = {}

    for cfg in configs:
        print(f"\n[INFO] Running {cfg['name']} ...")
        rewards_list, lengths_list, success_list = [], [], []

        for seed in seeds:
            res = train_one_run(
                env_name,
                cfg["algo"],
                cfg["reward_mode"],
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
            )

            rewards_list.append(res["rewards"])
            lengths_list.append(res["lengths"])
            success_list.append(res["success"])

            np.save(os.path.join(save_dir, f"Q_{cfg['name']}_seed{seed}.npy"), res["Q"])

        all_results[cfg["name"]] = {
            "rewards": np.stack(rewards_list),
            "lengths": np.stack(lengths_list),
            "success": np.stack(success_list),
        }

    plot_results(all_results, seeds, save_dir)
    save_markdown_summary(all_results, seeds, save_dir)

    print("\n[COMPLETE] Experiment finished.")
    print(f"[INFO] Check results in: {save_dir}")
    print("\n[USAGE] To run again:")
    print("    python main_new.py\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="MountainCar-v0")
    parser.add_argument("--episodes", type=int, default=5000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment_group(
        env_name=args.env,
        n_episodes=args.episodes,
    )



