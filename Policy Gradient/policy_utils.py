import os

import gymnasium as gym
import matplotlib.pyplot as plt
import torch
from torch.distributions import Categorical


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
    env = gym.wrappers.RecordVideo(env, video_folder=video_folder or folder, episode_trigger=lambda e: True)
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

def plot_data(*data, labels=None, folder="saved_policy", name="policy_data"):
    os.makedirs(folder, exist_ok=True)
    fig, axes = plt.subplots(len(data), 1, figsize=(8, 3 * len(data)), squeeze=False)
    for i, d in enumerate(data):
        axes[i, 0].plot(d)
        axes[i, 0].set_title(labels[i] if labels else f"series {i}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"{name}.png"))
    plt.close(fig)
