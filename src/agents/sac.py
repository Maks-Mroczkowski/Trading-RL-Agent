"""
Soft Actor-Critic (SAC) agent implementation using JAX.
"""

import jax
import jax.numpy as jnp
import optax
import flax
from flax.training import train_state
from typing import Dict, Tuple, Any
import numpy as np

from .networks import Actor, DoubleCritic, sample_action
from .replay_buffer import ReplayBuffer


class SACAgent:
    """Soft Actor-Critic agent for continuous control."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        hidden_dims: Tuple[int, ...] = (256, 256),
        init_alpha: float = 0.2,
        target_entropy: float = None,
        automatic_entropy_tuning: bool = True,
        use_layer_norm: bool = True,
    ):
        """
        Initialize SAC agent.

        Args:
            state_dim: State space dimension
            action_dim: Action space dimension
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            alpha_lr: Temperature parameter learning rate
            gamma: Discount factor
            tau: Target network update rate
            hidden_dims: Hidden layer dimensions
            init_alpha: Initial temperature parameter
            target_entropy: Target entropy (if None, -action_dim is used)
            automatic_entropy_tuning: Whether to tune entropy automatically
            use_layer_norm: Whether to use layer normalization
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.automatic_entropy_tuning = automatic_entropy_tuning

        # Initialize networks
        self.actor = Actor(
            hidden_dims=hidden_dims,
            action_dim=action_dim,
            use_layer_norm=use_layer_norm,
        )

        self.critic = DoubleCritic(
            hidden_dims=hidden_dims,
            use_layer_norm=use_layer_norm,
        )

        # Initialize parameters
        self.rng = jax.random.PRNGKey(0)
        self.rng, actor_key, critic_key = jax.random.split(self.rng, 3)

        # Dummy inputs for initialization
        dummy_state = jnp.ones((1, state_dim))
        dummy_action = jnp.ones((1, action_dim))

        # Initialize actor
        actor_params = self.actor.init(actor_key, dummy_state)
        self.actor_state = train_state.TrainState.create(
            apply_fn=self.actor.apply,
            params=actor_params,
            tx=optax.adam(actor_lr),
        )

        # Initialize critic and target critic
        critic_params = self.critic.init(critic_key, dummy_state, dummy_action)
        self.critic_state = train_state.TrainState.create(
            apply_fn=self.critic.apply,
            params=critic_params,
            tx=optax.adam(critic_lr),
        )
        self.target_critic_params = flax.core.copy(critic_params)

        # Initialize temperature parameter
        if target_entropy is None:
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy

        self.log_alpha = jnp.array([jnp.log(init_alpha)])
        if automatic_entropy_tuning:
            self.alpha_optimizer = optax.adam(alpha_lr)
            self.alpha_opt_state = self.alpha_optimizer.init(self.log_alpha)

    @property
    def alpha(self) -> float:
        """Current temperature parameter."""
        return jnp.exp(self.log_alpha).item()

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Select action given state.

        Args:
            state: Current state
            deterministic: Whether to use deterministic policy

        Returns:
            Selected action
        """
        self.rng, key = jax.random.split(self.rng)
        state = jnp.array(state).reshape(1, -1)

        mean, log_std = self.actor_state.apply_fn(self.actor_state.params, state)

        if deterministic:
            action = jnp.tanh(mean)
        else:
            action, _ = sample_action(key, mean, log_std)

        return np.array(action[0])

    @staticmethod
    @jax.jit
    def _update_critic(
        critic_state: train_state.TrainState,
        target_critic_params: flax.core.FrozenDict,
        actor_params: flax.core.FrozenDict,
        batch: Dict[str, jnp.ndarray],
        rng: jax.random.PRNGKey,
        gamma: float,
        alpha: float,
    ) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """Update critic networks."""

        def critic_loss_fn(critic_params):
            # Sample next actions
            next_mean, next_log_std = actor_params
            next_actions, next_log_probs = sample_action(rng, next_mean, next_log_std)

            # Compute target Q-values
            next_q1, next_q2 = target_critic_params['critic'].apply(
                {'params': target_critic_params},
                batch['next_states'],
                next_actions
            )
            next_q = jnp.minimum(next_q1, next_q2) - alpha * next_log_probs
            target_q = batch['rewards'] + gamma * (1 - batch['dones']) * next_q

            # Compute current Q-values
            q1, q2 = critic_state.apply_fn(
                critic_params,
                batch['states'],
                batch['actions']
            )

            # Compute critic loss
            critic_loss = jnp.mean((q1 - target_q) ** 2 + (q2 - target_q) ** 2)

            return critic_loss, {'critic_loss': critic_loss, 'q1_mean': jnp.mean(q1), 'q2_mean': jnp.mean(q2)}

        (loss, info), grads = jax.value_and_grad(critic_loss_fn, has_aux=True)(critic_state.params)
        critic_state = critic_state.apply_gradients(grads=grads)

        return critic_state, info

    @staticmethod
    @jax.jit
    def _update_actor(
        actor_state: train_state.TrainState,
        critic_params: flax.core.FrozenDict,
        batch: Dict[str, jnp.ndarray],
        rng: jax.random.PRNGKey,
        alpha: float,
    ) -> Tuple[train_state.TrainState, Dict[str, float]]:
        """Update actor network."""

        def actor_loss_fn(actor_params):
            # Sample actions
            mean, log_std = actor_state.apply_fn(actor_params, batch['states'])
            actions, log_probs = sample_action(rng, mean, log_std)

            # Compute Q-values
            q1, q2 = critic_params['critic'].apply(
                {'params': critic_params},
                batch['states'],
                actions
            )
            q_values = jnp.minimum(q1, q2)

            # Actor loss
            actor_loss = jnp.mean(alpha * log_probs - q_values)

            return actor_loss, {'actor_loss': actor_loss, 'log_prob_mean': jnp.mean(log_probs)}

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
        self.rng, critic_key, actor_key, alpha_key = jax.random.split(self.rng, 4)

        # Convert batch to JAX arrays
        jax_batch = {k: jnp.array(v) for k, v in batch.items()}

        # Update critic
        self.critic_state, critic_info = self._update_critic(
            self.critic_state,
            self.target_critic_params,
            self.actor_state.params,
            jax_batch,
            critic_key,
            self.gamma,
            self.alpha,
        )

        # Update actor
        self.actor_state, actor_info = self._update_actor(
            self.actor_state,
            self.critic_state.params,
            jax_batch,
            actor_key,
            self.alpha,
        )

        # Update alpha (temperature parameter)
        if self.automatic_entropy_tuning:
            def alpha_loss_fn(log_alpha):
                alpha = jnp.exp(log_alpha)
                # Sample actions for alpha update
                mean, log_std = self.actor_state.apply_fn(self.actor_state.params, jax_batch['states'])
                _, log_probs = sample_action(alpha_key, mean, log_std)
                alpha_loss = -jnp.mean(alpha * (log_probs + self.target_entropy))
                return alpha_loss

            alpha_loss, alpha_grad = jax.value_and_grad(alpha_loss_fn)(self.log_alpha)
            updates, self.alpha_opt_state = self.alpha_optimizer.update(alpha_grad, self.alpha_opt_state)
            self.log_alpha = optax.apply_updates(self.log_alpha, updates)

            alpha_info = {'alpha': self.alpha, 'alpha_loss': float(alpha_loss)}
        else:
            alpha_info = {'alpha': self.alpha}

        # Soft update target networks
        self.target_critic_params = jax.tree_map(
            lambda target, online: self.tau * online + (1 - self.tau) * target,
            self.target_critic_params,
            self.critic_state.params,
        )

        # Combine all info
        info = {**critic_info, **actor_info, **alpha_info}
        return {k: float(v) for k, v in info.items()}

    def save(self, filepath: str):
        """Save agent parameters."""
        checkpoint = {
            'actor_params': self.actor_state.params,
            'critic_params': self.critic_state.params,
            'target_critic_params': self.target_critic_params,
            'log_alpha': self.log_alpha,
        }
        with open(filepath, 'wb') as f:
            f.write(flax.serialization.to_bytes(checkpoint))

    def load(self, filepath: str):
        """Load agent parameters."""
        with open(filepath, 'rb') as f:
            checkpoint = flax.serialization.from_bytes(None, f.read())

        self.actor_state = self.actor_state.replace(params=checkpoint['actor_params'])
        self.critic_state = self.critic_state.replace(params=checkpoint['critic_params'])
        self.target_critic_params = checkpoint['target_critic_params']
        self.log_alpha = checkpoint['log_alpha']
