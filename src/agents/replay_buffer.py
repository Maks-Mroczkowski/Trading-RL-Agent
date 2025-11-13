"""
Experience replay buffer for RL training.
"""

import numpy as np
from typing import Tuple, Dict
import jax.numpy as jnp


class ReplayBuffer:
    """Simple replay buffer for off-policy RL algorithms."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 1000000,
    ):
        """
        Initialize replay buffer.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            capacity: Maximum buffer capacity
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Pre-allocate arrays
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """
        Add experience to buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, jnp.ndarray]:
        """
        Sample batch of experiences.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            Dictionary containing batch of experiences
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        return {
            'states': jnp.array(self.states[indices]),
            'actions': jnp.array(self.actions[indices]),
            'rewards': jnp.array(self.rewards[indices]),
            'next_states': jnp.array(self.next_states[indices]),
            'dones': jnp.array(self.dones[indices]),
        }

    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size

    def save(self, filepath: str):
        """Save buffer to disk."""
        np.savez(
            filepath,
            states=self.states[:self.size],
            actions=self.actions[:self.size],
            rewards=self.rewards[:self.size],
            next_states=self.next_states[:self.size],
            dones=self.dones[:self.size],
            ptr=self.ptr,
            size=self.size,
        )

    def load(self, filepath: str):
        """Load buffer from disk."""
        data = np.load(filepath)
        self.size = int(data['size'])
        self.ptr = int(data['ptr'])

        self.states[:self.size] = data['states']
        self.actions[:self.size] = data['actions']
        self.rewards[:self.size] = data['rewards']
        self.next_states[:self.size] = data['next_states']
        self.dones[:self.size] = data['dones']


class PrioritizedReplayBuffer(ReplayBuffer):
    """Prioritized experience replay buffer."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        capacity: int = 1000000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_annealing_steps: int = 100000,
    ):
        """
        Initialize prioritized replay buffer.

        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            capacity: Maximum buffer capacity
            alpha: Priority exponent
            beta: Importance sampling exponent
            beta_annealing_steps: Steps to anneal beta to 1.0
        """
        super().__init__(state_dim, action_dim, capacity)

        self.alpha = alpha
        self.beta_start = beta
        self.beta_annealing_steps = beta_annealing_steps
        self.step = 0

        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0

    @property
    def beta(self) -> float:
        """Calculate current beta value with annealing."""
        progress = min(self.step / self.beta_annealing_steps, 1.0)
        return self.beta_start + (1.0 - self.beta_start) * progress

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add experience with maximum priority."""
        super().add(state, action, reward, next_state, done)
        self.priorities[self.ptr - 1] = self.max_priority

    def sample(self, batch_size: int) -> Tuple[Dict[str, jnp.ndarray], np.ndarray, np.ndarray]:
        """
        Sample batch with priority-based sampling.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            batch: Dictionary containing experiences
            indices: Sampled indices
            weights: Importance sampling weights
        """
        self.step += 1

        # Calculate sampling probabilities
        priorities = self.priorities[:self.size] ** self.alpha
        probabilities = priorities / priorities.sum()

        # Sample indices
        indices = np.random.choice(self.size, size=batch_size, p=probabilities)

        # Calculate importance sampling weights
        weights = (self.size * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()

        batch = {
            'states': jnp.array(self.states[indices]),
            'actions': jnp.array(self.actions[indices]),
            'rewards': jnp.array(self.rewards[indices]),
            'next_states': jnp.array(self.next_states[indices]),
            'dones': jnp.array(self.dones[indices]),
        }

        return batch, indices, jnp.array(weights, dtype=jnp.float32)

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """
        Update priorities for sampled experiences.

        Args:
            indices: Indices of experiences
            priorities: New priority values
        """
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, priorities.max())
