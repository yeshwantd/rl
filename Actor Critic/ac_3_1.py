# Actor Critic using N step TD-Bootstrapping to learn V(s)
# Advantage is 1 step TD error
# 3_1 differs from 3 in that the targets for V is also computed multiple times along with the gradients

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

def compute_n_step_rewards_to_go(rewards, N_step, done, gamma=0.99):
    """N-step discounted reward sum for every timestep of a flattened batch.

    G[t] = sum_{k=0}^{n_t - 1} gamma^k * r[t+k], where n_t = min(N_step, steps left
    in t's episode). done[t] = 1 marks the last step of an episode (terminated
    or truncated), so the sum never crosses into the next episode.

    Returns (G, steps): steps[t] = n_t, the number of rewards summed. Use it to
    bootstrap: next-state index t + steps[t] - 1, discount gamma**steps[t].
    """
    L = rewards.shape[0]
    t = torch.arange(L, device=rewards.device)
    G = torch.zeros_like(rewards)
    steps = torch.zeros(L, dtype=torch.long, device=rewards.device)
    alive = torch.ones(L, dtype=torch.bool, device=rewards.device)  # still inside t's episode
    for k in range(N_step):
        alive = alive & (t + k < L)
        j = (t + k).clamp(max=L - 1)
        G = G + alive * (gamma ** k) * rewards[j]
        steps = steps + alive
        alive = alive & (done[j] == 0)  # reward at an episode's last step counts, nothing after it
    return G, steps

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
    N_steps = 5 # Number of steps to use in TD value computation 
    
    policy_training_losses, value_training_losses, mean_rewards = [], [], []
    for epoch in range(num_epochs):
        epoch_log_prob_actions, epoch_rewards, epoch_states, epoch_next_states, epoch_terminated, epoch_done = [], [], [], [], [], []
        # Collect trajectory data
        for traj in range(num_traj_per_epoch):
            obs, _ = env.reset(seed = epoch * num_traj_per_epoch + traj)
            done = False
            traj_log_prob_actions, traj_rewards, traj_states, traj_next_states, traj_terminated, traj_done = [], [], [], [], [], []
            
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
                traj_done.append(done)
            
            epoch_log_prob_actions.append(traj_log_prob_actions)
            epoch_rewards.append(traj_rewards)
            epoch_states.append(traj_states)
            epoch_next_states.append(traj_next_states)
            epoch_terminated.append(traj_terminated)
            epoch_done.append(traj_done)
            
        # Convert to tensors and move to device
        rewards = torch.from_numpy(np.concat(epoch_rewards)).to(torch.float32).to(device)
        states = torch.from_numpy(np.concat(epoch_states)).to(torch.float32).to(device)
        next_states = torch.from_numpy(np.concat(epoch_next_states)).to(torch.float32).to(device)
        terminated = torch.from_numpy(np.concat(epoch_terminated)).to(torch.float32).to(device)
        done = torch.from_numpy(np.concat(epoch_done)).to(torch.float32).to(device)
        log_probs = torch.cat([torch.stack(i) for i in epoch_log_prob_actions])

        # Get Target
        # y = \sum_{i=0}^{N-1} gamma**i * r(s_t^i, a_t^i) + gamma^N * V(s_{t+N}) 
        N_step_rewards, steps = compute_n_step_rewards_to_go(rewards, N_steps, done, gamma)
        # steps e.g. For T = 5, N = 3, we get steps =  [3, 3, 3, 2, 1]. T = episode length, N = n step lookahead
        last = torch.arange(len(rewards), device=device) + steps - 1   # last step in each window
        # for previous e.g., last = [2, 3, 4, 4, 4]  

        # Train the value network 
        # Run multiple steps of gradient descent
        for _ in range(value_steps):
            with torch.no_grad():
                V_boot = value(next_states[last]).squeeze(-1) # gives the bootstrap values V(s_{t+n})
                target = N_step_rewards + (gamma ** steps) * (1 - terminated[last]) * V_boot
                # (1 - terminated[last]) for prev. example = [1, 1, 0, 0, 0]. Doesn't include any V_boot that's past the last state in the episode.
        
            value_optimizer.zero_grad()
            value_loss = F.mse_loss(value(states).squeeze(-1), target)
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
    folder = "saved_policy/ac_3_1"
    save_policy(policy, folder=folder)
    record_policy(policy, episodes=10, seed=10, 
                  folder=folder, video_folder=folder + "/videos")
    plot_data(mean_rewards, labels=["Mean episode reward"], folder=folder, name="rewards")
    plot_data(value_training_losses, labels=["Value loss (MSE)"], folder=folder, name="value_loss")
    plot_reward_histogram(folder=folder)