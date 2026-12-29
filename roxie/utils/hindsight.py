"""Hindsight Experience Replay (Andrychowicz et al., 2017, arXiv:1707.01495).

A replayed step is also a lesson about the goals its episode did reach. The
paper stores each step once under its own goal and `k` more times under goals
achieved in the same episode; here each step is stored once, and every draw
swaps its goal with probability `k / (k + 1)`, which samples the same mixture
without a replay `k + 1` times the size.

It rests on the multi-task replay: a row is one world's unbroken stream and
holds one task, so the row says which `GoalSpec` applies and the slots after a
step are that step's future.
"""

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flashbax.buffers.trajectory_buffer import TrajectoryBufferState

if TYPE_CHECKING:
    from roxie.agents.utils import Transition
    from roxie.environment.multitask import MultiTaskEnv
    from roxie.environment.vector import JaxVectorEnv

STRATEGIES = ("future", "final")


class HindsightGoals:
    """Relabels replay draws with goals their own episodes went on to achieve.

    Attributes:
        goal_size: width of the stored achieved goal, the widest task's.
    """

    def __init__(
        self,
        env: "JaxVectorEnv | MultiTaskEnv",
        goals_per_transition: int = 4,
        strategy: str = "future",
    ) -> None:
        """Reads the goals off a vector env.

        Args:
            env: the training env; each of its tasks may declare a `GoalSpec`,
              and a task that declares none is replayed as it was collected.
            goals_per_transition: the paper's `k`, hindsight goals per original.
            strategy: `future` draws a goal achieved from the step on, `final`
              takes the episode's last. In an episode still running, the last
              is the latest one stored.

        Raises:
            ValueError: if no task has a goal, a goal's two column sets differ
              in size, or a setting is out of range.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy {strategy!r} is not one of {STRATEGIES}")
        if goals_per_transition < 1:
            raise ValueError(
                f"goals_per_transition={goals_per_transition} must be at least 1"
            )
        self._goals = env.goals
        declared = [goal for goal in self._goals if goal is not None]
        if not declared:
            raise ValueError("hindsight needs an env with a `GoalSpec`")
        for goal in declared:
            if len(goal.achieved) != len(goal.desired):
                raise ValueError(f"{goal} maps goals of different sizes")

        self.goal_size = max(len(goal.achieved) for goal in declared)
        self._relabel_prob = goals_per_transition / (goals_per_transition + 1)
        self._strategy = strategy
        self._max_episode_steps = env.max_episode_steps

        task_ids = getattr(env, "task_ids", None)
        self._row_tasks = (np.zeros(env.num_envs, dtype=int) if task_ids is None
                           else np.asarray(task_ids))
        # A narrower goal leaves its spare columns at 0, which nothing reads.
        columns = np.zeros((len(self._goals), self.goal_size), dtype=int)
        for task, goal in enumerate(self._goals):
            if goal is not None:
                columns[task, :len(goal.achieved)] = goal.achieved
        self._achieved_columns = columns[self._row_tasks]

    def achieved_goal(self, next_obs: jnp.ndarray) -> jnp.ndarray:
        """Each world's achieved goal, off `(..., N, D)` landed observations."""
        worlds = np.arange(len(self._row_tasks))[:, None]
        return next_obs[..., worlds, self._achieved_columns]

    def _steps_left(
        self,
        state: TrajectoryBufferState,
        rows: jnp.ndarray,
        start: jnp.ndarray,
    ) -> jnp.ndarray:
        """How many stored steps each episode has from `start` on, inclusive."""
        done = state.experience.terminal | state.experience.truncation
        slots = done.shape[1]
        horizon = min(self._max_episode_steps or slots, slots)
        ahead = jnp.arange(horizon)
        ended = done[rows[:, None], (start[:, None] + ahead) % slots]
        # Slots past the newest step hold older data, or none at all.
        stored = (state.current_index - start - 1) % slots + 1
        to_end = jnp.where(
            jnp.any(ended, axis=1), jnp.argmax(ended, axis=1) + 1, horizon,
        )
        return jnp.minimum(to_end, stored)

    def relabel(
        self,
        state: TrajectoryBufferState,
        key: jax.Array,
        sequence: "Transition",
        rows: jnp.ndarray,
        start: jnp.ndarray,
    ) -> "Transition":
        """Swaps the goal of a random share of the drawn sequences.

        Args:
            state: the replay the sequences came from.
            key: the draw's key.
            sequence: `(B, T, ...)` transitions.
            rows: `(B,)` replay rows they were read from.
            start: `(B,)` time slots of their first steps.

        Returns:
            `sequence` with the goal columns and rewards of that share replaced.
            One goal holds for a whole sequence; steps past the episode's end
            get it too, but n-step returns stop before them.
        """
        swap_key, future_key = jax.random.split(key)
        left = self._steps_left(state, rows, start)
        if self._strategy == "future":
            offset = jax.random.randint(future_key, left.shape, 0, left)
        else:
            offset = left - 1
        achieved = state.experience.achieved_goal
        goals = achieved[rows, (start + offset) % achieved.shape[1]]

        swap = jax.random.bernoulli(swap_key, self._relabel_prob, rows.shape)
        tasks = jnp.asarray(self._row_tasks)[rows]
        observation, reward = sequence.observation, sequence.reward
        for task, spec in enumerate(self._goals):
            if spec is None:
                continue
            size = len(spec.desired)
            goal = goals[:, :size]
            chosen = (swap & (tasks == task))[:, None]
            relabelled = observation.at[..., np.asarray(spec.desired)].set(
                goal[:, None]
            )
            observation = jnp.where(chosen[..., None], relabelled, observation)
            # The reward is defined for one step: over the sequence, whose goal
            # is shared, then over the batch.
            rewards = jax.vmap(jax.vmap(spec.reward, in_axes=(0, None)))(
                sequence.achieved_goal[..., :size], goal
            )
            reward = jnp.where(chosen, rewards, reward)
        return sequence.replace(observation=observation, reward=reward)
