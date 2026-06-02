from collections import deque

import pandas as pd


class EpisodeLogger:
    def __init__(self, window=100):
        self.returns = deque(maxlen=window)
        self.successes = deque(maxlen=window)
        self.rows = []

    def add_episode(self, method, K, seed, env_step, episode, episode_return, success, loss):
        self.returns.append(float(episode_return))
        self.successes.append(float(success))
        row = {
            "method": method,
            "K": int(K),
            "seed": int(seed),
            "env_step": int(env_step),
            "episode": int(episode),
            "episode_return": float(episode_return),
            "success": int(success),
            "avg_return_100": sum(self.returns) / len(self.returns),
            "success_rate_100": sum(self.successes) / len(self.successes),
            "loss": float(loss) if loss is not None else None,
        }
        self.rows.append(row)
        return row


def summarize(raw_df):
    rows = []
    for (method, K), group in raw_df.groupby(["method", "K"], sort=True):
        final_rows = []
        steps80 = []
        steps90 = []
        for _seed, seed_group in group.groupby("seed"):
            seed_group = seed_group.sort_values("env_step")
            final_rows.append(seed_group.iloc[-1])
            hit80 = seed_group.loc[seed_group["success_rate_100"] >= 0.8, "env_step"]
            hit90 = seed_group.loc[seed_group["success_rate_100"] >= 0.9, "env_step"]
            steps80.append(float(hit80.iloc[0]) if len(hit80) else float("nan"))
            steps90.append(float(hit90.iloc[0]) if len(hit90) else float("nan"))

        final_df = pd.DataFrame(final_rows)
        rows.append(
            {
                "method": method,
                "K": int(K),
                "mean_final_return": final_df["avg_return_100"].mean(),
                "std_final_return": final_df["avg_return_100"].std(ddof=0),
                "mean_final_success_rate": final_df["success_rate_100"].mean(),
                "std_final_success_rate": final_df["success_rate_100"].std(ddof=0),
                "steps_to_80_success": _nanmean_or_nan(steps80),
                "steps_to_90_success": _nanmean_or_nan(steps90),
                "n_seeds_reached_80": int(pd.Series(steps80).notna().sum()),
                "n_seeds_reached_90": int(pd.Series(steps90).notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def _nanmean_or_nan(values):
    series = pd.Series(values, dtype="float64")
    return float(series.mean()) if series.notna().any() else float("nan")
