# op_2 with PPO objective and entropy bonus and lower learning rate
# If r = pi_current(a|s)/pi_old(a|s), then surrogate objective J = E[rA]
# With PPO, it becomes J = E[min(rA, clip(r, 1-e, 1+e)A)]

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import torch.nn.functional as F
import gymnasium as gym
import numpy as np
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

def compute_rewards_to_go(epoch_rewards, gamma=0.99):
    epoch_rewards_to_go = []
    for traj_rewards in epoch_rewards:
        rtg = torch.zeros(len(traj_rewards), dtype=torch.float32)
        running = 0.0
        for t in reversed(range(len(traj_rewards))):
            running = traj_rewards[t] + gamma * running
            rtg[t] = running
        epoch_rewards_to_go.append(rtg)
    return epoch_rewards_to_go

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
    optimizer = optim.AdamW(policy.parameters(), lr=3e-4)
    
    # Configs
    num_epochs = 1500
    num_traj_per_epoch = 10
    eps = 0.2 # Epsilon value used to clip the ratio r in PPO
    num_policy_grad_steps = 5 # How many times we want to perform policy updates before collecting fresh batch of data            
    
    training_losses, mean_rewards = [], []
    for epoch in range(num_epochs):
        epoch_rewards, all_states, all_actions = [], [], []
        
        # Collect trajectory data
        for traj in range(num_traj_per_epoch):
            obs, _ = env.reset(seed = epoch * num_traj_per_epoch + traj)
            done = False
            traj_rewards = []
            
            # Run the policy
            while not done:
                # Get the action
                with torch.no_grad():
                    action_logits = policy(torch.tensor(obs, dtype=torch.float32, device=device))
                action = Categorical(logits=action_logits).sample().item()
                # Store states and actions
                all_states.append(obs)
                all_actions.append(action)
                # Take a step in the environment
                obs, reward, terminated, truncated, _ = env.step(action)
                # Store rewards           
                traj_rewards.append(reward)
                done = terminated or truncated
            
            # Need epoch_rewards to compute rewards to go
            epoch_rewards.append(traj_rewards)
        
        # Convert list to tensors
        all_actions = torch.from_numpy(np.array(all_actions)).to(torch.long).to(device)
        all_states = torch.from_numpy(np.array(all_states)).to(torch.float32).to(device)

        # Compute the normalized rewards to go using older policy
        rtg = torch.cat(compute_rewards_to_go(epoch_rewards, gamma=0.99))
        A = ((rtg - rtg.mean())/(rtg.std() + 1e-8)).to(device)
        
        # Compute Gradients.
        policy_loss = []
        for i in range(num_policy_grad_steps):
            logits = policy(all_states)
            action_distribution = Categorical(logits=logits)
            log_probs = action_distribution.log_prob(all_actions)
            probs = log_probs.exp()
            if i == 0:
                prev_probs = probs.detach()
            optimizer.zero_grad()
            r = probs/prev_probs
            loss = -torch.min(r * A, torch.clip(r, 1 - eps, 1 + eps)*A).mean() # PPO loss
            loss += -0.01 * action_distribution.entropy().mean() # Entropy part
            policy_loss.append(loss.item())
            loss.backward()
            optimizer.step()
        
        # Bookkeeping
        training_losses.append(np.mean(policy_loss))
        mean_reward = sum([sum(i) for i in epoch_rewards])/num_traj_per_epoch
        mean_rewards.append(mean_reward)
        if epoch % 100 == 0:
            print(f"Mean Reward at epoch {epoch}: {mean_reward:.1f}")
    
    return policy, training_losses, mean_rewards
        
if __name__ == "__main__":
    policy, training_losses, mean_rewards = train_policy()
    folder = "saved_policy/op_3_1"
    save_policy(policy, folder=folder)
    record_policy(policy, episodes=10, seed=10, 
                  folder=folder, video_folder=folder + "/videos")
    plot_data(mean_rewards, folder=folder)
    plot_reward_histogram(folder=folder)