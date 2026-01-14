# Dino Runner AI: Distributional RL

A state-of-the-art Chrome Dinosaur game clone featuring advanced **Reinforcement Learning** agents. This project explores the leap from simple baselines to **Quantile Regression Dueling DQN (QR-DQN)**.

---

## Quick Start

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Human** | `python3 main.py` | Play manually: `SPACE` to jump, `DOWN` to duck. |
| **Train AI** | `python3 dqn_agent.py` | Train the QR-DQN agent with real-time plotting. |
| **AI Play** | `python3 ai_play_dqn.py` | Watch the trained agent achieve high scores. |

---

## The "Brain" (QR-DQN Architecture)

The agent uses a **Quantile Regression Dueling DQN** to handle the high variance and partial observability inherent in the game.

### 1. Distributional RL

Instead of predicting a single expected Q-value, the agent predicts **51 quantiles** of the return distribution ($Z$). This allows the agent to:

- **Manage Risk**: Understand the variance in possible outcomes.
- **Stabilize Learning**: Reduce "Q-value hallucination" during training.

### 2. Dueling Network

Separates the estimation into two streams:

- **Value Stream $V(s)$**: Estimating how good the current situation is.
- **Advantage Stream $A(s, a)$**: Estimating the relative benefit of each action.

### 3. Temporal Memory (Frame Stacking)

The input is a stacked vector of the **last 4 frames** (24 dimensions total).
> [!NOTE]
> Stacking frames is crucial because a single snapshot doesn't tell the agent if it's currently ascending or descending, or how fast an obstacle is moving.

---

## Project Roadmap

```text
gamer/
├── game/              # Core Engine (Pygame)
│   ├── dino.py        # Dino physics & states
│   ├── obstacle.py    # Cactus/Bird generation
│   └── game.py        # RL interface & Main loop
├── ai_env.py          # The Bridge (Frame Stacking Wrapper)
├── dqn_agent.py       # Trainer (QR-DQN Core)
├── ai_play_dqn.py     # Playback script
└── main.py            # Human mode
```

---

## Training Metrics

The trainer generates real-time plots saved to `training_progress.png`:

- **Rewards**: Cumulative score per episode.
- **Episode Length**: Survival time (steps).
- **Quantile Huber Loss**: The regression error of the distribution.
- **Exploration (Epsilon)**: The decay from random actions to strategy.

---

## Requirements & Setup

1. **Install Dependencies**:

   ```bash
   pip install pygame torch matplotlib numpy
   ```

2. **Train (Recommended 500+ Episodes)**:

   ```bash
   python3 dqn_agent.py
   ```

---

> [!TIP]
> To reset the model and start fresh, delete `dqn_model.pth`.
