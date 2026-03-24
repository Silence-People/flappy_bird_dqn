import argparse
import os
import itertools
import random
import yaml
import flappy_bird_gymnasium
from experience_replay import ReplayMemory
import gymnasium as gym
from dqn import DQN
import torch
import torch.nn as nn
import torch.optim as optim


if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:
    
    def __init__(self, param_set):
        self.param_set = param_set
        
        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]
    
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        
        self.epsilon_init = params["epsilon_init"]
        self.epsilon_decay = params["epsilon_decay"]
        self.epsilon_min = params["epsilon_min"]
        
        self.replay_memory_size = params["replay_memory_size"]
        
        self.mini_batch_size = params["mini_batch_size"]
        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
        
        self.loss_fn = nn.MSELoss()
        self.optimizer = None
        
        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")
    
    def run(self, is_training=True, render=False):

        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
        
        num_states = env.observation_space.shape[0] # Input Dimensions
        num_actions = env.action_space.n # Output dimensions
        
        policy_dqn = DQN(num_states, num_actions).to(device)
        
        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            
            target_dqn = DQN(num_states, num_actions).to(device)
            # copy weights and bias from policy => target network
            
            target_dqn.load_state_dict(policy_dqn.state_dict())
            
            steps = 0
            
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            
            best_reward = float("-inf")
        else:
            #best policy load
            checkpoint = torch.load(self.MODEL_FILE)
            policy_dqn.load_state_dict(checkpoint)
            
        if not is_training:
            scores =[]
        for episode in itertools.count(): 
            state, _ = env.reset()  
            state = torch.tensor(state, dtype=torch.float, device=device)
            
            episode_reward = 0 
            terminated = False
            truncated = False
            
            while not terminated and not truncated:
                # Next action:
                # (feed the observation to your agent here)
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()#explore
                    action = torch.tensor(action, dtype=torch.long, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()
                        # exploit
                    
                # Processing: terminated => done
                next_state, reward, terminated, truncated, _ = env.step(action.item())

                
                #create tensors
                
                episode_reward += reward
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)
                
                    
                if is_training:
                    memory.append(state, action, next_state, reward, terminated) 
                    steps +=1
                    
                    if len(memory) > self.mini_batch_size:
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)
                    
                    # FIX 2: sync target network using modulo on total steps
                    if steps % self.network_sync_rate == 0:
                        target_dqn.load_state_dict(policy_dqn.state_dict())
                # Checking if the player is still alive
                state = next_state
            
            if is_training:
            # epsilon_decay
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                print(f"for episode = {episode+1}, total rewards = {episode_reward} and epsilon ={epsilon}")    
                
                if episode_reward > best_reward:
                    log_msg = f"best reward = {episode_reward}, for episode = {episode+1}"
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")
                        
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward
            else:
                scores.append(episode_reward)
                print(f"[Inference] Episode {episode+1} → Reward: {episode_reward}")
                    
        # env.close() - manual stop
    
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get experience => batch train
        states, actions, next_states,rewards, terminations = zip(*mini_batch)
        
        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device=device)
        
        # calculate Q-value - if termination is True => Zero
        
        with torch.no_grad():
            best_actions = policy_dqn(next_states).argmax(dim=1)
            target_q = rewards + (1-terminations) * self.gamma * target_dqn(next_states).gather(1, best_actions.unsqueeze(1)).squeeze()
            
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()
        
        loss = self.loss_fn(current_q, target_q)
            
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        
if __name__ == "__main__":
    #Parse command line inputs
    parser = argparse.ArgumentParser(description="Train or Test model")
    parser.add_argument("hyperparameters", help='')
    parser.add_argument('--train', help="Training Model", action="store_true")
    args = parser.parse_args()
    
    dql = Agent(param_set=args.hyperparameters)
    
    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)
