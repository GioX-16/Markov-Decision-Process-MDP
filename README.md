# Markov Decision Process — GridWorld + Robot

Interactive visual simulation of a **Markov Decision Process (MDP)** using **Value Iteration** on a GridWorld environment. A robot learns the optimal policy to navigate from start to goal through stochastic transitions.

## Requirements

- Python 3.9+
- pip (Python package manager)

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-user/Markov-Decision-Process-MDP.git
cd Markov-Decision-Process-MDP

# 2. (Recommended) Create a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## How to Run

```bash
python src/main.py
```

## Controls

| Key | Action |
|---|---|
| `SPACE` | Play / Pause |
| `RIGHT` | Step forward (one iteration or one robot move) |
| `R` | Reset simulation |
| `+` / `-` | Increase / Decrease speed |
| `V` | Toggle value heatmap overlay |
| `P` | Toggle policy arrows overlay |
| `TAB` | Switch between Learning and Execution mode (after convergence) |

## How It Works

### 1. GridWorld (`src/environment.py`)

- 8x8 grid with **obstacles** (walls), a **start** cell (top-left) and a **goal** cell (bottom-right).
- Each move has **stochastic transitions**: 80% intended direction, 10% left perpendicular, 10% right perpendicular.
- Rewards: `+10` for reaching goal, `-5` for hitting obstacle, `-0.1` per step.

### 2. Value Iteration (`src/value_iteration.py`)

The Bellman optimality equation is applied iteratively:

```
V(s) = max_a [ Σ P(s'|s,a) * (R(s') + γ * V(s')) ]
```

- **γ (gamma) = 0.95** — discount factor
- **θ (theta) = 1e-6** — convergence threshold
- The optimal policy is extracted from the converged value function.

### 3. Robot (`src/robot.py`)

- Starts at `(0, 0)` and follows the computed policy.
- Movement is **stochastic** — not always moves in the intended direction, simulating real-world uncertainty.
- Path and cumulative reward are tracked.

### 4. Visualization (`src/visualizer.py`)

- **Learning Phase**: Watch the value function propagate across the grid in real time. Blue-to-red heatmap shows state values. Policy arrows show the optimal direction.
- **Execution Phase**: The robot navigates using the learned policy. Path trail and metrics update live.
- Side panel displays iteration count, status, robot stats, algorithm parameters, and controls reference.

## Project Structure

```
Markov-Decision-Process-MDP/
├── src/
│   ├── __init__.py
│   ├── main.py              # Entry point
│   ├── config.py            # Configuration constants
│   ├── environment.py       # GridWorld environment
│   ├── value_iteration.py   # Value Iteration algorithm
│   ├── robot.py             # Robot agent
│   └── visualizer.py        # Pygame renderer
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

## Dependencies

- [pygame](https://www.pygame.org/) — 2D graphics and rendering
- [numpy](https://numpy.org/) — numerical operations

## Author

**Geovanny Sandino** — Operations Research project.
