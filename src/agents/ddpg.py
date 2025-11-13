"""
Deep Deterministic Policy Gradient (DDPG) agent implementation using JAX.
"""

import jax
import jax.numpy as jnp
import optax
import flax
from flax.training import train_state
from typing import Dict, Tuple
import numpy as np

from .networks import DeterministicActor, Critic
from .replay_buffer import ReplayBuffer


class DDPGAgent:
    """Deep Deterministic Policy Gradient agent for continuous control."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        hidden_dims: Tuple[int, ...] = (256, 256),
        noise_std: float = 0.1,
        noise_clip: float = 0.5,
        use_layer_norm: bool = True,
    ):
        """
        Initialize DDPG agent.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            tau: Target network update rate
            hidden_dims: Hidden layer dimensions
            noise_std: Standard deviation for exploration noise
            noise_clip: Noise clipping range
            use_layer_norm: Whether to use layer normalization
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.noise_std = noise_std
        self.noise_clip = noise_clip

        # Initialize networks
        self.actor = DeterministicActor(
            hidden_dims=hidden_dims,
            action_dim=action_dim,
            use_layer_norm=use_layer_norm,
        )

        self.critic = Critic(
            hidden_dims=hidden_dims,
            use_layer_norm=use_layer_norm,
        )

        # Initialize parameters
        self.rng = jax.random.PRNGKey(0)
        self.rng, actor_key, critic_key = jax.random.split(self.rng, 3)

        # Dummy inputs for initialization
        dummy_state = jnp.ones((1, state_dim))
        dummy_action = jnp.ones((1, action_dim))

        # Initialize actor and target actor
        actor_params = self.actor.init(actor_key, dummy_state)
        self.actor_state = train_state.TrainState.create(
            apply_fn=self.actor.apply,
            params=actor_params,
            tx=optax.adam(actor_lr),
        )
        self.target_actor_params = flax.core.copy(actor_params)

        # Initialize critic and target critic
        critic_params = self.critic.init(critic_key, dummy_state, dummy_action)
        self.critic_state = train_state.TrainState.create(
            apply_fn=self.critic.apply,
            params=critic_params,
            tx=optax.adam(critic_lr),
        )
        self.target_critic_params = flax.core.copy(critic_params)

    def select_action(self, state: np.ndarray, add_noise: bool = True) -> np.ndarray:
        """
        Select action given state.

        Args:
            state: Current state
            add_noise: Whether to add exploration noise

        Returns:
            Selected action
        """
        state = jnp.array(state).reshape(1, -1)
        action = self.actor_state.apply_fn(self.actor_state.params, state)
        action = np.array(action[0])

        if add_noise:
            self.rng, noise_key = jax.random.split(self.rng)
            noise = np.random.normal(0, self.noise_std, size=action.shape)
            noise = np.clip(noise, -self.noise_clip, self.noise_clip)
            action = np.clip(action + noise, -1.0, 1.0)

        return action

    @staticmethod
    @jax.jit
    def _update_critic(
        critic_state: train_state.TrainState,
        target_critic_params: flax.core.FrozenDict,
        target_actor_params: flax.core.FrozenDict,
        actor_apply_fn,
        batch: Dict[str, jnp.ndarray],
        gamma: float,
    ) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """Update critic network."""

        def critic_loss_fn(critic_params):
            # Compute target Q-values
            next_actions = actor_apply_fn(target_actor_params, batch['next_states'])
            target_q = critic_state.apply_fn(
                target_critic_params,
                batch['next_states'],
                next_actions
            )
            target_q = batch['rewards'] + gamma * (1 - batch['dones']) * target_q

            # Compute current Q-values
            current_q = critic_state.apply_fn(
                critic_params,
                batch['states'],
                batch['actions']
            )

            # Compute critic loss (MSE)
            critic_loss = jnp.mean((current_q - target_q) ** 2)

            return critic_loss, {'critic_loss': critic_loss, 'q_mean': jnp.mean(current_q)}

        (loss, info), grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_state.params)
        critic_state = critic_state.apply_gradients(grads=grads)

        return critic_state, info

    @staticmethod
    @jax.jit
    def _update_actor(
        actor_state: train_state.TrainState,
        critic_params: flax.core.FrozenDict,
        critic_apply_fn,
        batch: Dict[str, jnp.ndarray],
    ) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """Update actor network."""

        def actor_loss_fn(actor_params):
            # Compute actions
            actions = actor_state.apply_fn(actor_params, batch['states'])

            # Compute Q-values
            q_values = critic_apply_fn(critic_params, batch['states'], actions)

            # Actor loss (negative Q-value)
            actor_loss = -jnp.mean(q_values)

            return actor_loss, {'actor_loss': actor_loss}

        (loss, info), grads = jax.value_and_grad(actor_loss_fn, has_aux=True)(actor_state.params)
        actor_state = actor_state.apply_gradients(grads=grads)

        return actor_state, info

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Update agent parameters.

        Args:
            batch: Batch of experiences

        Returns:
            Dictionary of training metrics
        """
        # Convert batch to JAX arrays
        jax_batch = {k: jnp.array(v) for k, v in batch.items()}

        # Update critic
        self.critic_state, critic_info = self._update_critic(
            self.critic_state,
            self.target_critic_params,
            self.target_actor_params,
            self.actor.apply,
            jax_batch,
            self.gamma,
        )

        # Update actor
        self.actor_state, actor_info = self._update_actor(
            self.actor_state,
            self.critic_state.params,
            self.critic.apply,
            jax_batch,
        )

        # Soft update target networks
        self.target_actor_params = jax.tree_map(
            lambda target, online: self.tau * online + (1 - self.tau) * target,
            self.target_actor_params,
            self.actor_state.params,
        )

        self.target_critic_params = jax.tree_map(
            lambda target, online: self.tau * online + (1 - self.tau) * target,
            self.target_critic_params,
            self.critic_state.params,
        )

        # Combine all info
        info = {**critic_info, **actor_info}
        return {k: float(v) for k, v in info.items()}

    def save(self, filepath: str):
        """Save agent parameters."""
        checkpoint = {
            'actor_params': self.actor_state.params,
            'critic_params': self.critic_state.params,
            'target_actor_params': self.target_actor_params,
            'target_critic_params': self.target_critic_params,
        }
        with open(filepath, 'wb') as f:
            f.write(flax.serialization.to_bytes(checkpoint))

    def load(self, filepath: str):
        """Load agent parameters."""
        with open(filepath, 'rb') as f:
            checkpoint = flax.serialization.from_bytes(None, f.read())

        self.actor_state = self.actor_state.replace(params=checkpoint['actor_params'])
        self.critic_state = self.critic_state.replace(params=checkpoint['critic_params'])
        self.target_actor_params = checkpoint['target_actor_params']
        self.target_critic_params = checkpoint['target_critic_params']
