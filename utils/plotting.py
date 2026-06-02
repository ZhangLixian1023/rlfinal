from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METHOD_LABELS = {
    "reward_only_dqn": "Reward-only DQN",
    "ssl_pretrain_dqn": "SSL pretrain + DQN",
    "oracle_latent_dqn": "Oracle latent DQN",
    "random_encoder_dqn": "Random frozen encoder + DQN",
}


def plot_all(raw_df, summary_df, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for K in sorted(raw_df["K"].unique()):
        plot_learning_curves(raw_df[raw_df["K"] == K], K, results_dir)
    plot_sample_efficiency(summary_df, results_dir)
    plot_final_performance(summary_df, results_dir)


def plot_learning_curves(df, K, results_dir):
    plt.figure(figsize=(8, 5))
    for method, group in df.groupby("method"):
        curve = _binned_curve(group, value_col="success_rate_100")
        plt.plot(curve["env_step"], curve["success_rate_100"], label=METHOD_LABELS.get(method, method))
    plt.xlabel("Reward environment steps")
    plt.ylabel("Success rate over recent 100 episodes")
    plt.title(f"Learning curves, K={K}")
    plt.ylim(-0.02, 1.02)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(results_dir / f"learning_curves_K{K}.png", dpi=160)
    plt.close()


def plot_sample_efficiency(summary_df, results_dir):
    plt.figure(figsize=(8, 5))
    for method, group in summary_df.groupby("method"):
        group = group.sort_values("K")
        plt.plot(group["K"], group["steps_to_80_success"], marker="o", label=METHOD_LABELS.get(method, method))
    plt.xlabel("Distractor dimensions K")
    plt.ylabel("Steps to 80% success")
    plt.title("Sample efficiency vs K")
    plt.xscale("symlog", linthresh=1)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(results_dir / "sample_efficiency_vs_K.png", dpi=160)
    plt.close()


def plot_final_performance(summary_df, results_dir):
    plt.figure(figsize=(8, 5))
    for method, group in summary_df.groupby("method"):
        group = group.sort_values("K")
        plt.plot(group["K"], group["mean_final_success_rate"], marker="o", label=METHOD_LABELS.get(method, method))
    plt.xlabel("Distractor dimensions K")
    plt.ylabel("Final success rate")
    plt.title("Final performance vs K")
    plt.xscale("symlog", linthresh=1)
    plt.ylim(-0.02, 1.02)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(results_dir / "final_performance_vs_K.png", dpi=160)
    plt.close()


def _binned_curve(group, value_col, bins=100):
    group = group.sort_values("env_step")
    if group["env_step"].nunique() <= bins:
        return group.groupby("env_step", as_index=False)[value_col].mean()
    tmp = group.copy()
    tmp["bin"] = pd.cut(tmp["env_step"], bins=bins, labels=False, duplicates="drop")
    return tmp.groupby("bin", as_index=False).agg(env_step=("env_step", "mean"), **{value_col: (value_col, "mean")})
