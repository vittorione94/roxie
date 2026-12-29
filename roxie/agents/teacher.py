"""The frozen policy a student imitates, read from another run's checkpoint."""

import dataclasses
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx
from hydra.utils import instantiate

from roxie.agents.hyperparams import AgentHyperparams
from roxie.agents.utils import greedy_action
from roxie.environment.loader import plain, publish_env_shapes
from roxie.utils.checkpoint import (
    AgentCheckpointer,
    find_checkpoint,
    read_checkpoint,
)
from roxie.utils.math import ObsStats
from roxie.utils.playback import load_config
from roxie.utils.precision import FLOAT


class Teacher(nnx.Module):
    """A trained policy of any roxie agent, reduced to what acting takes.

    Attributes:
        actor: its network.
        obs_stats: the statistics its observations are normalized by.
        hp: its hyperparameters, read for how it normalizes them.
        obs_size: the observation width it trained on.
    """

    obs_stats: Any = nnx.data()

    def __init__(
        self,
        actor: nnx.Module,
        obs_stats: ObsStats,
        hp: AgentHyperparams,
        obs_size: int,
    ) -> None:
        self.actor = actor
        self.obs_stats = obs_stats
        self.hp = hp
        self.obs_size = obs_size

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Returns the deterministic action, in [-1, 1]."""
        if observation.shape[-1] != self.obs_size:
            raise ValueError(
                f"the teacher trained on {self.obs_size} observation columns, "
                f"but this env's `teacher_observation` has "
                f"{observation.shape[-1]}"
            )
        return greedy_action(self.actor, observation, self.obs_stats, self.hp)


def load_teacher(
    path: str | Path,
    action_low: jnp.ndarray,
    action_high: jnp.ndarray,
    pixel_shape: tuple[int, ...] | None = None,
) -> Teacher:
    """Restores the policy of a finished run, without its critic or replay.

    Args:
        path: the run's directory, its `checkpoints/`, or one step of them.
        action_low: the student env's lower action bounds.
        action_high: the student env's upper action bounds.
        pixel_shape: the env's, for a teacher that reads images.

    Raises:
        ValueError: if the teacher acted within other bounds, where the same
          action in [-1, 1] means something else.
    """
    checkpoint = find_checkpoint(path)
    loaded = read_checkpoint(checkpoint, only=("trainstate_state", "hyperparams"))
    state, saved = loaded["trainstate_state"], loaded["hyperparams"]
    for name, bound in (("action_low", action_low), ("action_high", action_high)):
        trained = np.asarray(saved[name], np.float32)
        if not np.array_equal(trained, np.asarray(bound)):
            raise ValueError(
                f"{checkpoint} trained with {name}={trained}, but this env has "
                f"{np.asarray(bound)}"
            )

    obs_stats = ObsStats(**{
        name: jnp.asarray(value, FLOAT)
        for name, value in state["obs_stats"].items()
    })
    # A multi-task observation ends in a one-hot the statistics leave out.
    obs_size = obs_stats.sum.shape[-1] + len(saved.get("task_counts") or ())

    cfg = load_config(str(checkpoint))
    publish_env_shapes(
        cfg.env, saved["actor_columns"], saved["critic_columns"],
        len(action_low), pixel_shape,
    )
    fields = {f.name for f in dataclasses.fields(AgentHyperparams)}
    teacher = Teacher(
        instantiate(plain(cfg.agent.actor_config)),
        obs_stats,
        AgentHyperparams(**{k: v for k, v in saved.items() if k in fields}),
        obs_size,
    )
    AgentCheckpointer.restore_module(teacher, "actor", state)
    return teacher
