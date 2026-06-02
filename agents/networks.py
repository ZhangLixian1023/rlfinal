import torch
from torch import nn


class MLPEncoder(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128, feature_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        return self.net(obs)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden_dim=128, feature_dim=64, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else MLPEncoder(obs_dim, hidden_dim, feature_dim)
        self.q_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, obs):
        h = self.encoder(obs)
        return self.q_head(h)


class InverseDynamicsModel(nn.Module):
    def __init__(self, feature_dim, n_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, h, h_next):
        return self.net(torch.cat([h, h_next], dim=-1))


class ForwardDynamicsModel(nn.Module):
    def __init__(self, feature_dim, n_actions, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, h, action_onehot):
        return self.net(torch.cat([h, action_onehot], dim=-1))
