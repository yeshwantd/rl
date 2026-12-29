# Actor Critic using Monte Carlo estimates to learn V(s)
# Advantage is 1 step TD error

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
    
# State dimension 8
# Value output dimension 1
class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 64)
        self.l2 = nn.Linear(64, 128)
        self.l3 = nn.Linear(128, 64)
        self.l4 = nn.Linear(64, 1)
        
    def forward(self, state):
        x = F.leaky_relu(self.l1(state))
        x = F.leaky_relu(self.l2(x))
        x = F.leaky_relu(self.l3(x))
        value = self.l4(x)
        return value
        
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
    value = Value().to(device)
    policy = Policy().to(device)    
    value_optimizer = optim.AdamW(value.parameters(), lr=0.001)
    policy_optimizer = optim.AdamW(policy.parameters(), lr=0.001)
    
    # Configs
    num_epochs = 1500
    num_traj_per_epoch = 10
    value_steps = 10 # number of times to run gradient descent over the entire batch of values
    gamma = 0.99 # discount factor
    
    policy_training_losses, value_training_losses, mean_rewards = [], [], []
    for epoch in range(num_epochs):
        epoch_log_prob_actions, epoch_rewards, epoch_states, epoch_next_states, epoch_terminated = [], [], [], [], []
        # Collect trajectory data
        for traj in range(num_traj_per_epoch):
            obs, _ = env.reset(seed = epoch * num_traj_per_epoch + traj)
            done = False
            traj_log_prob_actions, traj_rewards, traj_states, traj_next_states, traj_terminated = [], [], [], [], []
            
            # Run the policy
            while not done:
                traj_states.append(obs)
                action_logits = policy(torch.tensor(obs, dtype=torch.float32, device=device))
                action_distribution = Categorical(logits=action_logits)
                action = action_distribution.sample()
                log_prob = action_distribution.log_prob(action)
                obs, reward, terminated, truncated, _ = env.step(action.item())
                traj_next_states.append(obs)
                traj_log_prob_actions.append(log_prob)
                traj_rewards.append(reward)
                done = terminated or truncated
                traj_terminated.append(terminated)
            
            epoch_log_prob_actions.append(traj_log_prob_actions)
            epoch_rewards.append(traj_rewards)
            epoch_states.append(traj_states)
            epoch_next_states.append(traj_next_states)
            epoch_terminated.append(traj_terminated)
            
        # Convert to tensors and move to device
        rewards = torch.from_numpy(np.concat(epoch_rewards)).to(torch.float32).to(device)
        states = torch.from_numpy(np.concat(epoch_states)).to(torch.float32).to(device)
        next_states = torch.from_numpy(np.concat(epoch_next_states)).to(torch.float32).to(device)
        terminated = torch.from_numpy(np.concat(epoch_terminated)).to(torch.float32).to(device)
        log_probs = torch.cat([torch.stack(i) for i in epoch_log_prob_actions])

        # Compute rewards to go
        rewards_to_go = compute_rewards_to_go(epoch_rewards, gamma=gamma)
        all_rtg = torch.cat(rewards_to_go).to(device)        
        
        # Train the value network 
        # Run multiple steps of gradient descent
        for _ in range(value_steps):
            value_optimizer.zero_grad()
            value_loss = F.mse_loss(value(states).squeeze(-1), all_rtg)
            value_loss.backward()
            value_optimizer.step()
            
            # Bookkeeping
            value_training_losses.append(value_loss.item())

        
        # Compute Gradients
        policy_optimizer.zero_grad()
        # Advantage = Q(s_t,a_t) - V(s_t)
        #           = r(s_t,a_t) + gamma * V(s_{t+1}) - V(s_t)
        with torch.no_grad():
            V_next = value(next_states).squeeze(-1)
            V_curr = value(states).squeeze(-1)
        A = rewards + gamma * (1 - terminated) * V_next - V_curr
        A = (A - A.mean())/(A.std() + 1e-8)
        policy_loss = -(log_probs * A).sum()/num_traj_per_epoch            
        policy_loss.backward()
        policy_optimizer.step()
        
        # Bookkeeping
        policy_training_losses.append(policy_loss.item())
        mean_reward = sum([sum(i) for i in epoch_rewards])/num_traj_per_epoch
        mean_rewards.append(mean_reward)
        if epoch % 100 == 0:
            print(f"Mean Reward at epoch {epoch}: {mean_reward:.1f}")
    
    return policy, policy_training_losses, value_training_losses, mean_rewards
        
if __name__ == "__main__":
    policy, policy_training_losses, value_training_losses, mean_rewards = train_policy()
    folder = "saved_policy/ac_1"
    save_policy(policy, folder=folder)
    record_policy(policy, episodes=10, seed=10, 
                  folder=folder, video_folder=folder + "/videos")
    plot_data(mean_rewards, labels=["Mean episode reward"], folder=folder, name="rewards")
    plot_data(value_training_losses, labels=["Value loss (MSE)"], folder=folder, name="value_loss")
    plot_reward_histogram(folder=folder)