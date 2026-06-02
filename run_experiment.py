import argparse
import importlib
import os
import sys
from pathlib import Path

# Keep the stdlib ssl module cached before adding the local ssl/ directory.
import ssl as _stdlib_ssl  # noqa: F401

import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
SSL_DIR = ROOT / "ssl"
if str(SSL_DIR) not in sys.path:
    sys.path.insert(0, str(SSL_DIR))

from agents.dqn import DQNAgent
from agents.networks import MLPEncoder
from envs.noisy_gridworld import NoisyGridWorldEnv
from utils.logging import EpisodeLogger, summarize
from utils.plotting import plot_all
from utils.seeding import set_global_seeds

pretrain_encoder = importlib.import_module("pretrain").pretrain_encoder


METHODS = [
    "reward_only_dqn",
    "ssl_pretrain_dqn",
    "oracle_latent_dqn",
    "random_encoder_dqn",
]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {value}")


def make_env(args, K, seed, oracle=False):
    return NoisyGridWorldEnv(
        grid_size=args.grid_size,
        K=0 if oracle else K,
        max_steps=args.max_steps_per_episode,
        start=(0, 0),
        goal=(args.grid_size - 1, args.grid_size - 1),
        random_start=args.random_start,
        obs_mode=args.obs_mode,
        seed=seed,
        noise_std=args.noise_std,
    )


def epsilon_at(step, args):
    frac = min(1.0, step / max(1, args.eps_decay_steps))
    return args.eps_start + frac * (args.eps_end - args.eps_start)


def train_dqn(method, K, seed, args, device, encoder=None, freeze_encoder=False, oracle=False):
    env = make_env(args, K=K, seed=seed + 10_000, oracle=oracle)
    logger = EpisodeLogger(window=100)

    agent = DQNAgent(
        obs_dim=env.obs_dim,
        n_actions=env.n_actions,
        device=device,
        seed=seed,
        hidden_dim=args.hidden_dim,
        feature_dim=args.feature_dim,
        lr=args.dqn_lr,
        gamma=args.gamma,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        train_freq=args.train_freq,
        target_update_freq=args.target_update_freq,
        grad_clip=args.grad_clip,
        encoder=encoder,
        freeze_encoder=freeze_encoder,
    )

    obs = env.reset()
    episode_return = 0.0
    episode_success = False
    episode = 0
    last_loss = None

    pbar = tqdm(total=args.reward_steps, desc=f"{method} K={K} seed={seed}", leave=False, disable=args.no_progress)
    for env_step in range(1, args.reward_steps + 1):
        action = agent.act(obs, epsilon_at(env_step, args))
        next_obs, reward, done, info = env.step(action)
        agent.add_transition(obs, action, reward, next_obs, done)
        loss = agent.update(env_step)
        if loss is not None:
            last_loss = loss

        episode_return += reward
        episode_success = episode_success or bool(info["success"])
        obs = next_obs

        if done:
            episode += 1
            logger.add_episode(
                method=method,
                K=K,
                seed=seed,
                env_step=env_step,
                episode=episode,
                episode_return=episode_return,
                success=episode_success,
                loss=last_loss,
            )
            obs = env.reset()
            episode_return = 0.0
            episode_success = False

        pbar.update(1)
    pbar.close()

    if episode_return > 0.0 or env.steps > 0:
        episode += 1
        logger.add_episode(
            method=method,
            K=K,
            seed=seed,
            env_step=args.reward_steps,
            episode=episode,
            episode_return=episode_return,
            success=episode_success,
            loss=last_loss,
        )

    return logger.rows


def run_one(method, K, seed, args, device):
    set_global_seeds(seed, deterministic_torch=args.deterministic_torch)

    if method == "reward_only_dqn":
        return train_dqn(method, K, seed, args, device)

    if method == "oracle_latent_dqn":
        return train_dqn(method, K, seed, args, device, oracle=True)

    if method == "random_encoder_dqn":
        env = make_env(args, K=K, seed=seed + 20_000, oracle=False)
        encoder = MLPEncoder(env.obs_dim, args.hidden_dim, args.feature_dim)
        return train_dqn(method, K, seed, args, device, encoder=encoder, freeze_encoder=True)

    if method == "ssl_pretrain_dqn":
        pretrain_env = make_env(args, K=K, seed=seed + 30_000, oracle=False)
        encoder, ssl_info = pretrain_encoder(
            pretrain_env,
            steps=args.pretrain_steps,
            device=device,
            seed=seed,
            hidden_dim=args.hidden_dim,
            feature_dim=args.feature_dim,
            lr=args.ssl_lr,
            batch_size=args.ssl_batch_size,
            beta=args.ssl_beta,
            updates=args.ssl_updates,
            progress=not args.no_progress,
        )
        if not args.no_progress:
            print(f"SSL pretrain done: K={K}, seed={seed}, loss={ssl_info['ssl_loss']}")
        return train_dqn(
            method,
            K,
            seed,
            args,
            device,
            encoder=encoder,
            freeze_encoder=args.freeze_encoder,
        )

    raise ValueError(f"Unknown method: {method}")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare reward-only DQN with reward-free SSL pretraining + DQN.")
    parser.add_argument("--K_values", type=int, nargs="+", default=[0, 8, 32, 128, 512, 2048])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--quick", action="store_true", help="Run a smaller end-to-end debug experiment.")

    parser.add_argument("--grid_size", type=int, default=8)
    parser.add_argument("--max_steps_per_episode", type=int, default=50)
    parser.add_argument("--random_start", type=str2bool, default=False)
    parser.add_argument("--obs_mode", type=str, default="onehot", choices=["onehot", "coords", "onehot_coords"])
    parser.add_argument("--noise_std", type=float, default=1.0)

    parser.add_argument("--reward_steps", type=int, default=200_000)
    parser.add_argument("--pretrain_steps", type=int, default=100_000)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--feature_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--ssl_batch_size", type=int, default=256)
    parser.add_argument("--buffer_size", type=int, default=100_000)
    parser.add_argument("--learning_starts", type=int, default=1_000)
    parser.add_argument("--train_freq", type=int, default=4)
    parser.add_argument("--target_update_freq", type=int, default=1_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--dqn_lr", type=float, default=1e-3)
    parser.add_argument("--ssl_lr", type=float, default=1e-3)
    parser.add_argument("--ssl_beta", type=float, default=1.0)
    parser.add_argument("--ssl_updates", type=int, default=None)
    parser.add_argument("--freeze_encoder", type=str2bool, default=False)
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_decay_steps", type=int, default=50_000)
    parser.add_argument("--grad_clip", type=float, default=10.0)
    parser.add_argument("--deterministic_torch", type=str2bool, default=False)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--no_progress", action="store_true")
    return parser.parse_args()


def apply_quick_defaults(args):
    if not args.quick:
        return args
    args.K_values = [0, 32, 128]
    args.seeds = [0, 1]
    args.reward_steps = 20_000
    args.pretrain_steps = 20_000
    args.buffer_size = min(args.buffer_size, 50_000)
    args.learning_starts = min(args.learning_starts, 500)
    args.eps_decay_steps = min(args.eps_decay_steps, 10_000)
    return args


def main():
    args = apply_quick_defaults(parse_args())
    results_dir = ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"K_values={args.K_values}, seeds={args.seeds}, methods={args.methods}")

    all_rows = []
    for K in args.K_values:
        for seed in args.seeds:
            for method in args.methods:
                rows = run_one(method, K, seed, args, device)
                all_rows.extend(rows)

                partial_df = pd.DataFrame(all_rows)
                partial_df.to_csv(results_dir / "raw_logs.csv", index=False)

    raw_df = pd.DataFrame(all_rows)
    raw_path = results_dir / "raw_logs.csv"
    summary_path = results_dir / "summary.csv"
    raw_df.to_csv(raw_path, index=False)
    summary_df = summarize(raw_df)
    summary_df.to_csv(summary_path, index=False)
    plot_all(raw_df, summary_df, results_dir)

    print("\nFinal success-rate summary:")
    display_cols = ["method", "K", "mean_final_success_rate", "std_final_success_rate", "steps_to_80_success"]
    print(summary_df[display_cols].sort_values(["K", "method"]).to_string(index=False))
    print(f"\nSaved raw logs to {raw_path}")
    print(f"Saved summary to {summary_path}")
    print(f"Saved plots to {results_dir}")


if __name__ == "__main__":
    main()
