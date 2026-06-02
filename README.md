# SSL vs Reward-Only RL on Noisy Observations

This is a minimal PyTorch experiment for comparing two reinforcement-learning training pipelines under increasing irrelevant observation dimensions:

1. **reward-only RL**: train DQN from random initialization using only sparse reward.
2. **reward-free self-supervised pretraining + RL**: first learn an encoder from reward-free random-policy transitions, then fine-tune with the same DQN algorithm.

## Core Hypothesis

When the underlying MDP, reward, and optimal policy stay fixed, but the observation contains more irrelevant distractor dimensions `K`, reward-only RL must learn both representation and policy from sparse reward. Its sample efficiency should therefore degrade as `K` grows. Reward-free self-supervised pretraining can first learn features related to actions and state transitions, so later DQN fine-tuning should be more sample-efficient.

## Environment

`NoisyGridWorldEnv` is an `N x N` deterministic gridworld. The default grid size is `N=8`.

The latent state is:

```text
z_t = (x_t, y_t)
```

The action space is:

```text
0: up
1: down
2: left
3: right
```

The default start is `(0, 0)` and the default goal is `(N-1, N-1)`. The reward is sparse:

```text
reward = 1.0 if the agent reaches the goal else 0.0
```

Episodes end when the goal is reached or after `max_steps_per_episode=50`.

The agent observes:

```text
obs = concat(state_code(x, y), distractor_noise)
```

By default:

```text
state_code = one-hot grid cell, length N*N
distractor_noise = Gaussian noise, length K
obs_dim = N*N + K
```

`K` controls only irrelevant observation complexity. It does not change the MDP, reward, actions, or optimal policy.

## Methods

The experiment runs four methods:

- `reward_only_dqn`: standard DQN from random initialization on the full noisy observation.
- `ssl_pretrain_dqn`: reward-free inverse dynamics + forward latent prediction pretraining, then DQN fine-tuning.
- `oracle_latent_dqn`: DQN that directly sees the latent grid-cell one-hot state with no distractor noise.
- `random_encoder_dqn`: random frozen encoder plus trainable Q head, to check whether SSL helps because it learns useful representation rather than merely because an encoder reduces dimension.

The SSL objective is:

```text
loss_ssl = loss_inverse + beta * loss_forward
```

where inverse dynamics predicts `a_t` from `(h_t, h_{t+1})`, and forward latent prediction predicts `h_{t+1}` from `(h_t, a_t)` using a stop-gradient target.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Run

From this directory:

```bash
python run_experiment.py --quick
```

Quick mode uses:

```text
K_values = [0, 32, 128]
seeds = [0, 1]
reward_steps = 20000
pretrain_steps = 20000
```

## Full Run

```bash
python run_experiment.py --K_values 0 8 32 128 512 2048 --seeds 0 1 2 3 4 --reward_steps 200000 --pretrain_steps 100000
```

Useful optional flags:

```bash
python run_experiment.py --quick --freeze_encoder true
python run_experiment.py --quick --methods reward_only_dqn ssl_pretrain_dqn
python run_experiment.py --quick --no_progress
```

## Results

All outputs are saved in `results/`:

- `raw_logs.csv`: per-episode learning curves.
- `summary.csv`: final returns, final success rates, and steps to 80% / 90% success.
- `learning_curves_K{K}.png`: success-rate learning curves for each `K`.
- `sample_efficiency_vs_K.png`: steps to 80% success as distractor dimension grows.
- `final_performance_vs_K.png`: final success rate as distractor dimension grows.

## Reading The Plots

`learning_curves_K{K}.png` shows how quickly each method learns at a fixed distractor dimension.

`sample_efficiency_vs_K.png` shows whether methods require more reward-environment steps as `K` increases. Lower is better. Missing points mean a method did not reach 80% success within the reward-step budget.

`final_performance_vs_K.png` shows whether each method reaches good final performance under the available budget. Higher is better.

## Reproducibility

The runner seeds Python `random`, NumPy, PyTorch, and the environment for each `(method, K, seed)` run. GPU is used automatically when available; otherwise the experiment runs on CPU.
