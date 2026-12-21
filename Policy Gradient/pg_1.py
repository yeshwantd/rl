# Plain Vanilla Reinforce

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import torch.nn.functional as F
import gymnasium as gym
from policy_utils import save_policy, replay_policy, record_policy, plot_data, plot_reward_histogram

# State dimension = 8
# Action dimension = 4
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 64)
        self.l2 = nn.Linear(64, 128)
        self.l3 = nn.Linear(128, 64)
        self.l4 = nn.Linear(64, 4)
        
    def forward(self, state):
        x = F.leaky_relu(self.l1(state))
        x = F.leaky_relu(self.l2(x))
        x = F.leaky_relu(self.l3(x))
        logits = self.l4(x)
        return logits

def train_policy():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    
    # Set pytorch seed
    torch.manual_seed(42)
    # Create environment 
    env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,
               enable_wind=False, wind_power=15.0, turbulence_power=1.5)
    # Initialize policy and optimizer
    policy = Policy().to(device)
    optimizer = optim.AdamW(policy.parameters(), lr=0.001)
    
    # Configs
    num_epochs = 1500
    num_traj_per_epoch = 10
    
    training_losses, mean_rewards = [], []
    for epoch in range(num_epochs):
        epoch_log_prob_actions, epoch_rewards = [], []
        # Collect trajectory data
        for traj in range(num_traj_per_epoch):
            obs, _ = env.reset(seed = epoch * num_traj_per_epoch + traj)
            done = False
            traj_log_prob_actions, traj_rewards = [], []
            
            # Run the policy
            while not done:
                action_logits = policy(torch.tensor(obs, dtype=torch.float32, device=device))
                action_distribution = Categorical(logits=action_logits)
                action = action_distribution.sample()
                log_prob = action_distribution.log_prob(action)
                obs, reward, terminated, truncated, _ = env.step(action.item())
                traj_log_prob_actions.append(log_prob)
                traj_rewards.append(reward)
                done = terminated or truncated
            
            epoch_log_prob_actions.append(traj_log_prob_actions)
            epoch_rewards.append(traj_rewards)
                
        # Compute Gradients
        optimizer.zero_grad()
        log_probs = torch.stack([torch.stack(i).sum() for i in epoch_log_prob_actions])
        sum_of_rewards = torch.stack([torch.tensor(i, dtype=torch.float32, device=device).sum() for i in epoch_rewards])
        loss = -(1/num_traj_per_epoch) * (log_probs * sum_of_rewards).sum()
        loss.backward()
        optimizer.step()
        
        # Bookkeeping
        training_losses.append(loss.item())
        mean_reward = sum_of_rewards.mean().item()
        mean_rewards.append(mean_reward)
        if epoch % 100 == 0:
            print(f"Mean Reward at epoch {epoch}: {mean_reward:.1f}")
    
    return policy, training_losses, mean_rewards
        
if __name__ == "__main__":
    policy, training_losses, mean_rewards = train_policy()
    folder="saved_policy/pg_1"
    save_policy(policy, folder=folder)
    record_policy(policy, episodes=10, seed=10, 
                  folder=folder, video_folder=folder+"/videos")
    plot_data(mean_rewards, folder=folder)
    plot_reward_histogram(folder=folder)