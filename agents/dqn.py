import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from .networks import MLPEncoder, QNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        obs_dim,
        n_actions,
        device,
        seed=0,
        hidden_dim=128,
        feature_dim=64,
        lr=1e-3,
        gamma=0.99,
        batch_size=64,
        buffer_size=100_000,
        learning_starts=1_000,
        train_freq=4,
        target_update_freq=1_000,
        grad_clip=10.0,
        encoder=None,
        freeze_encoder=False,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip
        self.rng = random.Random(seed)

        if encoder is None:
            encoder = MLPEncoder(obs_dim, hidden_dim, feature_dim)
        self.q_net = QNetwork(obs_dim, n_actions, hidden_dim, feature_dim, encoder=encoder).to(device)
        self.target_q_net = copy.deepcopy(self.q_net).to(device)
        self.target_q_net.eval()

        if freeze_encoder:
            for param in self.q_net.encoder.parameters():
                param.requires_grad = False

        trainable_params = [p for p in self.q_net.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(trainable_params, lr=lr)
        self.replay = ReplayBuffer(obs_dim, buffer_size, seed=seed)
        self.total_updates = 0

    def act(self, obs, epsilon):
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.n_actions)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.q_net(obs_t)
        return int(torch.argmax(q, dim=1).item())

    def add_transition(self, obs, action, reward, next_obs, done):
        self.replay.add(obs, action, reward, next_obs, done)

    def update(self, env_step):
        if len(self.replay) < self.learning_starts:
            return None
        if env_step % self.train_freq != 0:
            return None

        batch = self.replay.sample(self.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_net(obs).gather(1, actions)
        with torch.no_grad():
            next_q = self.target_q_net(next_obs).max(dim=1, keepdim=True).values
            target = rewards + self.gamma * (1.0 - dones) * next_q
        loss = F.smooth_l1_loss(q_values, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip)
        self.optimizer.step()
        self.total_updates += 1

        if env_step % self.target_update_freq == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())
