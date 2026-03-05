import numpy as np
import pickle
import os

class SimpleQLearningAgent:
    """
    A very lightweight, discretized Q-learning agent to replace heavy PyTorch PPO models.
    """
    def __init__(self, n_states=10, n_actions=2, learning_rate=0.1, discount_factor=0.9, epsilon=1.0, epsilon_decay=0.995):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = 0.01
        
        # Initialize Q-table with zeros
        self.q_table = np.zeros((n_states, n_actions))

    def discretize_state(self, cpu_utilization):
        """Convert continuous CPU observation [0, 1] to a discrete state [0, n_states-1]"""
        state = int(cpu_utilization * self.n_states)
        return min(state, self.n_states - 1)

    def choose_action(self, state, train=True):
        if train and np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions) # Explore
        return np.argmax(self.q_table[state]) # Exploit

    def learn(self, state, action, reward, next_state):
        # Q-learning formula
        best_next_action = np.argmax(self.q_table[next_state])
        td_target = reward + self.gamma * self.q_table[next_state][best_next_action]
        td_error = td_target - self.q_table[state][action]
        self.q_table[state][action] += self.lr * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

def train_rl_agent():
    print("Initializing Simple Q-Learning Agent...")
    # 0 = Scale Down, 1 = Scale Up
    agent = SimpleQLearningAgent(n_states=20, n_actions=2) 
    
    epochs = 500
    max_steps = 100
    
    print(f"Training agent for {epochs} episodes...")
    for epoch in range(epochs):
        # Initial environment state
        cpu_util = np.random.uniform(0.1, 0.9)
        state = agent.discretize_state(cpu_util)
        
        total_reward = 0
        for step in range(max_steps):
            action = agent.choose_action(state, train=True)
            
            # Simulate environment reaction
            if action == 0: # Scale Down
                cpu_util += np.random.uniform(0.01, 0.1) # Less servers -> higher load
            else: # Scale Up
                cpu_util -= np.random.uniform(0.01, 0.1) # More servers -> lower load
                
            cpu_util = np.clip(cpu_util, 0.0, 1.0)
            next_state = agent.discretize_state(cpu_util)
            
            # Reward logic: target 40%-70% CPU usage
            if 0.4 <= cpu_util <= 0.7:
                reward = 1.0
            elif cpu_util > 0.8:
                reward = -2.0
            elif cpu_util < 0.2:
                reward = -1.0
            else:
                reward = 0.0
                
            agent.learn(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            
        agent.decay_epsilon()
        
        if epoch % 100 == 0:
            print(f"Episode {epoch}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.2f}")

    print("Training finished.")
    
    model_name = "q_learning_agent.pkl"
    with open(model_name, "wb") as f:
        pickle.dump(agent.q_table, f)
    print(f"Q-table saved to {model_name}")

if __name__ == "__main__":
    train_rl_agent()
