import numpy as np
import torch
from tqdm import trange

from agents.networks import ForwardDynamicsModel, InverseDynamicsModel, MLPEncoder
from agents.replay_buffer import ReplayBuffer
from losses import forward_latent_loss, inverse_dynamics_loss, one_hot_actions


def collect_random_transitions(env, steps, seed=0):
    buffer = ReplayBuffer(env.obs_dim, capacity=steps, seed=seed)
    obs = env.reset()
    for _ in range(steps):
        action = env.sample_action()
        next_obs, _reward, done, _info = env.step(action)
        buffer.add(obs, action, 0.0, next_obs, done)
        obs = env.reset() if done else next_obs
    return buffer


def pretrain_encoder(
    env,
    steps,
    device,
    seed=0,
    hidden_dim=128,
    feature_dim=64,
    lr=1e-3,
    batch_size=256,
    beta=1.0,
    updates=None,
    progress=True,
):
    """Reward-free SSL pretraining from random-policy transitions."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = collect_random_transitions(env, steps=steps, seed=seed)
    encoder = MLPEncoder(env.obs_dim, hidden_dim, feature_dim).to(device)
    inverse_model = InverseDynamicsModel(feature_dim, env.n_actions, hidden_dim).to(device)
    forward_model = ForwardDynamicsModel(feature_dim, env.n_actions, hidden_dim).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(inverse_model.parameters()) + list(forward_model.parameters()),
        lr=lr,
    )

    num_updates = int(updates) if updates is not None else max(1, steps // max(1, batch_size))
    iterator = trange(num_updates, desc="SSL pretrain", leave=False, disable=not progress)
    last_loss = None
    for _ in iterator:
        batch = dataset.sample(batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=device)

        h = encoder(obs)
        h_next = encoder(next_obs)
        inv_logits = inverse_model(h, h_next)
        h_next_pred = forward_model(h, one_hot_actions(actions, env.n_actions))

        loss_inv = inverse_dynamics_loss(inv_logits, actions)
        loss_fwd = forward_latent_loss(h_next_pred, h_next)
        loss = loss_inv + beta * loss_fwd

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(inverse_model.parameters()) + list(forward_model.parameters()),
            10.0,
        )
        optimizer.step()
        last_loss = float(loss.item())
        iterator.set_postfix(loss=last_loss)

    return encoder.cpu(), {"ssl_loss": last_loss}
