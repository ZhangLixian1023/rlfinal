import torch
import torch.nn.functional as F


def inverse_dynamics_loss(logits, actions):
    return F.cross_entropy(logits, actions)


def forward_latent_loss(h_next_pred, h_next):
    return F.mse_loss(h_next_pred, h_next.detach())


def one_hot_actions(actions, n_actions):
    return F.one_hot(actions, num_classes=n_actions).float()
