"""
JAX-based neural network architectures for RL agents.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence, Callable
from functools import partial


class Actor(nn.Module):
    """Actor network for policy-based RL agents."""

    hidden_dims: Sequence[int]
    action_dim: int
    activation: Callable = nn.relu
    use_layer_norm: bool = True
    log_std_min: float = -20
    log_std_max: float = 2

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> tuple:
        """
        Forward pass through actor network.

        Args:
            x: State observations
            training: Whether in training mode

        Returns:
            mean: Action means
            log_std: Log standard deviations
        """
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(hidden_dim)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activation(x)

        # Output mean and log_std for actions
        mean = nn.Dense(self.action_dim)(x)
        mean = nn.tanh(mean)  # Bound actions to [-1, 1]

        log_std = nn.Dense(self.action_dim)(x)
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)

        return mean, log_std


class Critic(nn.Module):
    """Critic network for value-based RL agents."""

    hidden_dims: Sequence[int]
    activation: Callable = nn.relu
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """
        Forward pass through critic network.

        Args:
            state: State observations
            action: Actions taken
            training: Whether in training mode

        Returns:
            Q-value estimate
        """
        x = jnp.concatenate([state, action], axis=-1)

        for hidden_dim in self.hidden_dims:
            x = nn.Dense(hidden_dim)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activation(x)

        q_value = nn.Dense(1)(x)
        return q_value.squeeze(-1)


class DoubleCritic(nn.Module):
    """Double critic network to reduce overestimation bias."""

    hidden_dims: Sequence[int]
    activation: Callable = nn.relu
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, training: bool = False) -> tuple:
        """
        Forward pass through double critic network.

        Args:
            state: State observations
            action: Actions taken
            training: Whether in training mode

        Returns:
            q1: First Q-value estimate
            q2: Second Q-value estimate
        """
        # Shared input
        x = jnp.concatenate([state, action], axis=-1)

        # First critic
        x1 = x
        for hidden_dim in self.hidden_dims:
            x1 = nn.Dense(hidden_dim, name=f'critic1_dense_{hidden_dim}')(x1)
            if self.use_layer_norm:
                x1 = nn.LayerNorm(name=f'critic1_ln_{hidden_dim}')(x1)
            x1 = self.activation(x1)
        q1 = nn.Dense(1, name='critic1_output')(x1).squeeze(-1)

        # Second critic
        x2 = x
        for hidden_dim in self.hidden_dims:
            x2 = nn.Dense(hidden_dim, name=f'critic2_dense_{hidden_dim}')(x2)
            if self.use_layer_norm:
                x2 = nn.LayerNorm(name=f'critic2_ln_{hidden_dim}')(x2)
            x2 = self.activation(x2)
        q2 = nn.Dense(1, name='critic2_output')(x2).squeeze(-1)

        return q1, q2


class DeterministicActor(nn.Module):
    """Deterministic actor network for DDPG."""

    hidden_dims: Sequence[int]
    action_dim: int
    activation: Callable = nn.relu
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """
        Forward pass through deterministic actor.

        Args:
            x: State observations
            training: Whether in training mode

        Returns:
            Deterministic action
        """
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(hidden_dim)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)
            x = self.activation(x)

        action = nn.Dense(self.action_dim)(x)
        action = nn.tanh(action)  # Bound actions to [-1, 1]

        return action


def sample_action(rng: jax.random.PRNGKey, mean: jnp.ndarray, log_std: jnp.ndarray) -> tuple:
    """
    Sample action from Gaussian distribution.

    Args:
        rng: JAX random key
        mean: Action means
        log_std: Log standard deviations

    Returns:
        action: Sampled action
        log_prob: Log probability of action
    """
    std = jnp.exp(log_std)
    noise = jax.random.normal(rng, shape=mean.shape)
    action = mean + noise * std

    # Apply tanh squashing
    action = jnp.tanh(action)

    # Compute log probability
    log_prob = -0.5 * jnp.sum(jnp.square((action - mean) / std), axis=-1)
    log_prob -= jnp.sum(log_std, axis=-1)
    log_prob -= 0.5 * jnp.log(2 * jnp.pi) * mean.shape[-1]

    # Adjust for tanh squashing
    log_prob -= jnp.sum(jnp.log(1 - jnp.square(action) + 1e-6), axis=-1)

    return action, log_prob


def create_actor(
    state_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    use_layer_norm: bool = True,
) -> Actor:
    """Create actor network."""
    return Actor(
        hidden_dims=hidden_dims,
        action_dim=action_dim,
        use_layer_norm=use_layer_norm,
    )


def create_critic(
    state_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    use_layer_norm: bool = True,
    double: bool = True,
) -> nn.Module:
    """Create critic network."""
    if double:
        return DoubleCritic(
            hidden_dims=hidden_dims,
            use_layer_norm=use_layer_norm,
        )
    else:
        return Critic(
            hidden_dims=hidden_dims,
            use_layer_norm=use_layer_norm,
        )


def create_deterministic_actor(
    state_dim: int,
    action_dim: int,
    hidden_dims: Sequence[int] = (256, 256),
    use_layer_norm: bool = True,
) -> DeterministicActor:
    """Create deterministic actor network for DDPG."""
    return DeterministicActor(
        hidden_dims=hidden_dims,
        action_dim=action_dim,
        use_layer_norm=use_layer_norm,
    )
