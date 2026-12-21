import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.distributions import Categorical


class RewardOverlay(gym.Wrapper):
    """Draws the per-step and cumulative reward onto rendered frames."""

    def __init__(self, env, font_size=20):
        super().__init__(env)
        try:
            self.font = ImageFont.load_default(size=font_size)
        except ImportError:  # Pillow built without FreeType: fall back to small bitmap font
            self.font = ImageFont.load_default()
        self.step_reward, self.total = 0.0, 0.0

    def reset(self, **kwargs):
        self.step_reward, self.total = 0.0, 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_reward = reward
        self.total += reward
        return obs, reward, terminated, truncated, info

    def render(self):
        img = Image.fromarray(self.env.render())
        ImageDraw.Draw(img).text(
            (10, 10), f"step: {self.step_reward:+.2f}   total: {self.total:.1f}",
            fill=(255, 255, 255), font=self.font,
        )
        return np.array(img)


def save_policy(policy, folder="saved_policy", name="policy.pt"):
    os.makedirs(folder, exist_ok=True)
    torch.save(policy.state_dict(), os.path.join(folder, name))

def replay_policy(policy, folder="saved_policy", name="policy.pt", episodes=1, seed=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.load_state_dict(torch.load(os.path.join(folder, name), map_location=device))
    policy.to(device).eval()

    env = gym.make("LunarLander-v3", render_mode="human")
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            with torch.no_grad():
                dist = Categorical(logits=policy(torch.tensor(obs, dtype=torch.float32, device=device)))
                action = dist.sample().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    env.close()

def record_policy(policy, folder="saved_policy", name="policy.pt", episodes=1, seed=0, video_folder="saved_policy/videos"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.load_state_dict(torch.load(os.path.join(folder, name), map_location=device))
    policy.to(device).eval()
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RewardOverlay(env)
    env = gym.wrappers.RecordVideo(env, video_folder=video_folder or folder, episode_trigger=lambda e: True)
    episode_rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total = 0.0
        while not done:
            with torch.no_grad():
                dist = Categorical(logits=policy(torch.tensor(obs, dtype=torch.float32, device=device)))
                action = dist.sample().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        episode_rewards.append(total)
    env.close()
    np.save(os.path.join(folder, "episode_rewards.npy"), np.array(episode_rewards))
    return episode_rewards

def load_rewards(folder="saved_policy", name="episode_rewards.npy"):
    return np.load(os.path.join(folder, name))

def plot_reward_histogram(folder="saved_policy", name="episode_rewards.npy", bins=20, out_name="reward_histogram"):
    rewards = load_rewards(folder, name)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(rewards, bins=bins, edgecolor="black")
    ax.axvline(rewards.mean(), color="red", linestyle=":", linewidth=2, label=f"Mean {rewards.mean():.1f}")
    ax.legend()
    ax.set_xlabel("Episode reward")
    ax.set_ylabel("Count")
    ax.set_title(f"Reward distribution over {len(rewards)} episodes (mean {rewards.mean():.1f})")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"{out_name}.png"))
    plt.close(fig)

def plot_data(*data, labels=None, folder="saved_policy", name="policy_data"):
    os.makedirs(folder, exist_ok=True)
    fig, axes = plt.subplots(len(data), 1, figsize=(8, 3 * len(data)), squeeze=False)
    for i, d in enumerate(data):
        axes[i, 0].plot(d)
        axes[i, 0].set_title(labels[i] if labels else f"series {i}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"{name}.png"))
    plt.close(fig)
