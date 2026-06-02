import numpy as np


class NoisyGridWorldEnv:
    """Small deterministic gridworld with irrelevant Gaussian observation noise."""

    ACTIONS = {
        0: (-1, 0),  # up
        1: (1, 0),   # down
        2: (0, -1),  # left
        3: (0, 1),   # right
    }

    def __init__(
        self,
        grid_size=8,
        K=0,
        max_steps=50,
        start=(0, 0),
        goal=None,
        random_start=False,
        obs_mode="onehot",
        seed=0,
        noise_std=1.0,
    ):
        self.grid_size = int(grid_size)
        self.K = int(K)
        self.max_steps = int(max_steps)
        self.start = tuple(start)
        self.goal = tuple(goal) if goal is not None else (self.grid_size - 1, self.grid_size - 1)
        self.random_start = bool(random_start)
        self.obs_mode = obs_mode
        self.noise_std = float(noise_std)
        self.n_actions = 4
        self.rng = np.random.default_rng(seed)
        self.pos = self.start
        self.steps = 0

        if obs_mode not in {"onehot", "coords", "onehot_coords"}:
            raise ValueError(f"Unknown obs_mode={obs_mode}")

    @property
    def latent_dim(self):
        return self.grid_size * self.grid_size

    @property
    def state_code_dim(self):
        if self.obs_mode == "onehot":
            return self.latent_dim
        if self.obs_mode == "coords":
            return 2
        return self.latent_dim + 2

    @property
    def obs_dim(self):
        return self.state_code_dim + self.K

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.steps = 0
        if self.random_start:
            while True:
                x = self.rng.integers(0, self.grid_size)
                y = self.rng.integers(0, self.grid_size)
                if (int(x), int(y)) != self.goal:
                    self.pos = (int(x), int(y))
                    break
        else:
            self.pos = self.start
        return self._obs()

    def step(self, action):
        action = int(action)
        dx, dy = self.ACTIONS[action]
        x, y = self.pos
        nx = int(np.clip(x + dx, 0, self.grid_size - 1))
        ny = int(np.clip(y + dy, 0, self.grid_size - 1))
        self.pos = (nx, ny)
        self.steps += 1

        reached_goal = self.pos == self.goal
        done = reached_goal or self.steps >= self.max_steps
        reward = 1.0 if reached_goal else 0.0
        info = {"success": reached_goal, "latent_state": self.pos}
        return self._obs(), reward, done, info

    def sample_action(self):
        return int(self.rng.integers(0, self.n_actions))

    def latent_onehot(self):
        x, y = self.pos
        idx = x * self.grid_size + y
        vec = np.zeros(self.latent_dim, dtype=np.float32)
        vec[idx] = 1.0
        return vec

    def _state_code(self):
        x, y = self.pos
        pieces = []
        if self.obs_mode in {"onehot", "onehot_coords"}:
            pieces.append(self.latent_onehot())
        if self.obs_mode in {"coords", "onehot_coords"}:
            denom = max(1, self.grid_size - 1)
            pieces.append(np.array([x / denom, y / denom], dtype=np.float32))
        return np.concatenate(pieces).astype(np.float32)

    def _obs(self):
        code = self._state_code()
        if self.K <= 0:
            return code
        noise = self.rng.normal(0.0, self.noise_std, size=self.K).astype(np.float32)
        return np.concatenate([code, noise]).astype(np.float32)
