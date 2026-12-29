"""Deep Deterministic Policy Gradient (DDPG) agent."""

import functools
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import hydra
import jax
import jax.numpy as jnp
from flax import nnx
from omegaconf import DictConfig

from roxie.agents.agent import Agent, LearningOutput, TrainState
from roxie.agents.hyperparams import DDPGHyperparams, build_hyperparams
from roxie.agents.utils import (
    build_replay,
    fused_grad_steps,
    imitate_teacher,
    reduce_diagnostics,
    sample_replay,
    soft_update,
    transition_prototype,
)
from roxie.losses.actor_losses import ddpg_actor_loss_fn
from roxie.losses.critic_losses import ddpg_critic_loss_fn
from roxie.models.actors import deterministic_step_fn
from roxie.utils.hindsight import HindsightGoals
from roxie.utils.math import (
    ObsStats,
    normalize_obs,
    obs_mean_std,
    scale_to_env,
)


def _ddpg_grad_step(
    state: TrainState,
    key: jax.Array,
    *,
    hp: DDPGHyperparams,
    replay_sample_fn: Callable,
    action_low: jnp.ndarray,
    action_high: jnp.ndarray,
    obs_mean: jnp.ndarray,
    obs_std: jnp.ndarray,
) -> tuple[
    jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray], dict[str, jnp.ndarray],
]:
    """Executes a single DDPG gradient step updating actor and critic networks."""
    key, noise_key = jax.random.split(key)
    re_packed_samples = sample_replay(
        state, key, hp, replay_sample_fn, obs_mean, obs_std
    )

    (critic_loss, critic_aux), critic_grads = nnx.value_and_grad(
        ddpg_critic_loss_fn, has_aux=True
    )(
        state.critic,
        state.target_actor,
        state.target_critic,
        re_packed_samples,
        noise_key,
        hp.target_policy_noise,
        hp.target_noise_clip,
        action_low,
        action_high,
    )
    state.critic_optimizer.update(state.critic, critic_grads)

    (actor_loss, actor_aux), actor_grads = nnx.value_and_grad(
        ddpg_actor_loss_fn, has_aux=True
    )(
        state.actor,
        state.critic,
        re_packed_samples,
        action_low,
        action_high,
        hp.pre_activation_coef,
    )
    actor_loss, actor_aux, actor_grads = imitate_teacher(
        state, re_packed_samples["observations"],
        re_packed_samples["teacher_actions"], actor_loss, actor_aux, actor_grads,
    )
    state.actor_optimizer.update(state.actor, actor_grads)

    soft_update(state.target_actor, state.actor, hp.tau)
    soft_update(state.target_critic, state.critic, hp.tau)

    return actor_loss, critic_loss, actor_aux, critic_aux


@functools.partial(
    jax.jit,
    static_argnames=("hp", "replay_sample_fn", "n_steps"),
    donate_argnums=(0,),
)
def _ddpg_grad_steps(
    state: TrainState,
    key: jax.Array,
    n_steps: int,
    hp: DDPGHyperparams,
    replay_sample_fn: Callable,
    action_low: jnp.ndarray,
    action_high: jnp.ndarray,
) -> LearningOutput:
    """Runs one learning pass of DDPG gradient steps via `jax.lax.scan`."""
    obs_mean, obs_std = obs_mean_std(state.obs_stats, hp.obs_norm_eps)

    state, (actor_losses, critic_losses, actor_aux, critic_aux) = fused_grad_steps(
        state,
        key,
        n_steps,
        functools.partial(
            _ddpg_grad_step,
            hp=hp,
            replay_sample_fn=replay_sample_fn,
            action_low=action_low,
            action_high=action_high,
            obs_mean=obs_mean,
            obs_std=obs_std,
        ),
    )

    return LearningOutput(
        state=state,
        actor_loss=jnp.mean(actor_losses),
        critic_loss=jnp.mean(critic_losses),
        diagnostics={
            **reduce_diagnostics(actor_aux, n_steps),
            **reduce_diagnostics(critic_aux, n_steps),
        },
    )


class DDPG(Agent):
    """Deep Deterministic Policy Gradient agent.

    Reference:
        Lillicrap et al., 2015: https://arxiv.org/abs/1509.02971
    """

    hyperparams_cls = DDPGHyperparams

    def __init__(
        self,
        env_obs_size: int,
        env_action_size: int,
        action_low: jnp.ndarray,
        action_high: jnp.ndarray,
        actor_config: DictConfig,
        critic_config: DictConfig,
        memory_config: DictConfig,
        noise_config: DictConfig,
        *,
        hyperparams: DDPGHyperparams | DictConfig | None = None,
        actor_optimizer_config: DictConfig | None = None,
        critic_optimizer_config: DictConfig | None = None,
        env_task_counts: Sequence[int] | None = None,
        hindsight: HindsightGoals | None = None,
    ) -> None:
        self.hp = build_hyperparams(type(self).hyperparams_cls, hyperparams)
        self._bind_tasks(env_task_counts)

        actor = hydra.utils.instantiate(actor_config)
        critic = hydra.utils.instantiate(critic_config)

        self.replay = build_replay(
            memory_config, self.hp.n_step,
            transition_prototype(env_obs_size, env_action_size),
            task_ids=self.task_ids, hindsight=hindsight,
        )
        self.batch_size = memory_config.sample_batch_size
        self.buffer_size = memory_config.max_length

        buffer_state = self.replay.init()

        self.noise_module = hydra.utils.instantiate(
            noise_config,
            action_shape=(int(memory_config.add_batch_size), env_action_size),
        )

        self._init_train_state(
            actor,
            critic,
            buffer_state,
            actor_optimizer_config=actor_optimizer_config,
            critic_optimizer_config=critic_optimizer_config,
        )

        self.action_low = action_low
        self.action_high = action_high

        print(f"{type(self).__name__} agent initialized.")
        print("Noise module hyperparameters:", self.noise_module.hyperparameters())
        print("Hyper Params:", self._export_hyperparams())

    def _checkpoint_modules(self) -> dict:
        """Returns extra stateful modules outside `TrainState` to checkpoint."""
        return {"noise_module": self.noise_module}

    def restore(self, path: str | Path) -> dict[str, Any]:
        """Loads a checkpoint and starts the noise afresh, as the episodes do."""
        metadata = super().restore(path)
        # The saved noise has one row per env of the run that wrote it, and
        # this run may have another number of envs.
        self.noise_module.reset_noise()
        return metadata

    def select_action(
        self,
        observation: jnp.ndarray,
        key: jax.Array | None = None,
        evaluate: bool = False,
        *,
        actor: nnx.Module | None = None,
        obs_stats: ObsStats | None = None,
        noise_module: nnx.Module | None = None,
        critic: nnx.Module | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
        """Selects an action given an observation and applies exploration noise."""
        del critic
        if self.hp.normalize_observations:
            stats = self.state.obs_stats if obs_stats is None else obs_stats
            mean, std = obs_mean_std(stats, self.hp.obs_norm_eps)
            observation = normalize_obs(observation, mean, std, self.hp.obs_norm_clip)

        action, noise = deterministic_step_fn(
            self.state.actor if actor is None else actor,
            observation,
            key,
            self.noise_module if noise_module is None else noise_module,
            evaluate,
        )
        return (
            scale_to_env(action, self.action_low, self.action_high),
            noise,
            {},
        )

    def _compile_and_run(
        self, agent_rng: jax.Array, target_steps: int
    ) -> tuple[int, LearningOutput]:
        """Runs one fused learning pass to update the agent."""
        return target_steps, _ddpg_grad_steps(
            self.state,
            agent_rng,
            target_steps,
            self.hp,
            self.replay.draw,
            self.action_low,
            self.action_high,
        )

    def _export_hyperparams(self) -> dict:
        params = super()._export_hyperparams()
        params.update(self._replay_hyperparams())
        return params