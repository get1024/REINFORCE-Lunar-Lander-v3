import pygame
import gymnasium as gym

import torch
import torch.nn.functional as F
from torch import nn

# Change the hidden layer if you want to use your own qnet
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # 优化1: 权重正交初始化，有助于训练初期稳定
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return F.softmax(logits, dim=-1)
    
# Add other networks here if you want to use a different algorithm
# e.x. PolicyNet

env_name = "LunarLander-v3"

# change the model path here
model_path = "./reinforce_LunarLander.pth"

# env = gym.make(env_name, render_mode="rgb_array") # non-visual mode
env = gym.make(env_name, render_mode="human") # visual mode

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
# device = torch.device("cpu")

model = torch.load(model_path, map_location=torch.device(device), weights_only=False)
model.to(device)

num_episodes_for_eval = 10  # run 10 episodes
reward_history = []

pygame.init()
for episode_idx in range(num_episodes_for_eval):
    observation, info = env.reset()
    episode_reward = 0.0
    
    while True:
        env.render()

        # state_tensor = torch.FloatTensor(observation).unsqueeze(0).to(device)
        state_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0).to(device)

        # you may change the action selection method according to the algorithm
        with torch.no_grad():
            action_probs = model(state_tensor)          # shape: [1, action_dim]
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample().item()


        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward

        if terminated or truncated:
            reward_history.append(episode_reward)
            print(f"Episode {episode_idx}, reward: {episode_reward:.2f}")
            break


avg_reward = sum(reward_history) / len(reward_history)
print(f"Average reward over {num_episodes_for_eval} episodes: {avg_reward:.2f}")


env.close()
pygame.quit()