# 🐦 Flappy Bird DQN Agent

A Deep Q-Network (DQN) implementation trained to play **Flappy Bird** using Gymnasium.

This project demonstrates reinforcement learning with:

* Experience Replay
* Target Networks
* Epsilon-Greedy Exploration
* Double DQN update (improved stability)

---

## 🚀 Results

* **Best Training Reward:** ~82
* **Best Inference Reward:** **489** 🎯
* **Typical Performance:** 200+ during evaluation with occasional ~20+

---
## Inference Results

Sample run on FlappyBird-v0:

* [Inference] Episode 1 → Reward: 293.59999999999883
* [Inference] Episode 2 → Reward: 13.69999999999997
* [Inference] Episode 3 → Reward: 264.89999999999367
* [Inference] Episode 4 → Reward: 376.9000000000137
* [Inference] Episode 5 → Reward: 572.9000000000486


## 🧠 Model Architecture

The agent uses a simple fully connected neural network:

* Input: Environment state (12 features)
* Hidden layers: 2 × 256 units (ReLU)
* Output: Q-values for each action (2 actions)

```python
Linear(12 → 256) → ReLU → Linear(256 → 256) → ReLU → Linear(256 → 2)
```

---

## ⚙️ Hyperparameters

```yaml
flappybirdv0:
  env_id: FlappyBird-v0
  epsilon_init: 1
  epsilon_min: 0.05
  epsilon_decay: 0.995
  replay_memory_size: 100000  
  mini_batch_size: 32
  network_sync_rate: 100
  alpha: 0.00005
  gamma: 0.99
  reward_threshold: 100
```

---

## 🏗️ Project Structure

```
.
├── main.py              # Training & inference loop
├── dqn.py               # Neural network model
├── experience_replay.py # Replay buffer
├── parameters.yaml      # Hyperparameters
├── runs/                # Saved models & logs
└── README.md
```

---

## 🎯 Key Features

* ✅ Experience Replay for stable learning
* ✅ Target Network synchronization
* ✅ Double DQN update (reduces overestimation)
* ✅ Epsilon decay for exploration → exploitation
* ✅ GPU / MPS / CPU support

---

## 📈 Training Notes

* Learning starts with negative rewards and improves over time
* Performance is noisy during training due to exploration
* Final policy performs significantly better during inference (ε = 0)

---

## 🔮 Possible Improvements

* Double DQN (already partially implemented)
* Dueling DQN
* Prioritized Experience Replay
* Reward shaping
* Hyperparameter tuning

---

## 🙌 Acknowledgements

* Gymnasium
* flappy-bird-gymnasium environment
* PyTorch

---

## 💡 Summary

This project shows how a relatively simple DQN can learn to play Flappy Bird effectively, achieving strong performance with minimal architecture complexity.

---
