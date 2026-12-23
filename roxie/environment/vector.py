"""Vectorized environment drivers for the JIT-compiled training loop.

`JaxVectorEnv` vmaps a `FuncEnv`. `BatchVectorEnv` is the same driver with the
physics swapped for a `mujoco.batch` thread pool behind a host callback.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping
from types import ModuleType
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
# `dce_jaxpr` has no public alias (JAX 0.11).
from jax._src.interpreters import partial_eval as pe
from jax.experimental import io_callback
from mujoco import batch, mjx
from mujoco_playground._src import mjx_env

from roxie.environment.functional import FuncEnv, space_size
from roxie.utils.precision import FLOAT


@struct.dataclass
class VecState:
    """The environment-side carry for the next step.

    Attributes:
        env_state: The internal state of the environment.
        obs: The current observation to act upon.
        steps: Step counters for truncation limits.
    """
    env_state: Any
    obs: jax.Array
    steps: Any = None


class Timestep(NamedTuple):
    """The pre-reset transition outcome. Unpacks as 
    `(obs, reward, terminated, truncated, info)`."""
    obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    info: dict


# Past this a finite observation is a diverged world: one in `ObsStats` sank
# humanoid `stand` 985 -> 34 on Warp (2026-11-07). Healthy ones stay under 78.
DIVERGED_OBS_LIMIT = 1e3

# Eval episode length when `max_episode_steps=0` sets no cutoff.
UNCAPPED_EVAL_STEPS = 1000


def nonfinite_worlds(
    obs: jax.Array, reward: jax.Array, xp: ModuleType = jnp
) -> jax.Array:
    """Identifies worlds whose step diverged: non-finite, or past the limit."""
    n = obs.shape[0]
    # `<=` is False on NaN and on Inf, so this also catches non-finite values.
    sane_obs = xp.all(
        (xp.abs(obs) <= DIVERGED_OBS_LIMIT).reshape(n, -1), axis=1
    )
    return ~(sane_obs & xp.isfinite(reward))


def zero_worlds(
    mask: jax.Array, x: jax.Array, xp: ModuleType = jnp
) -> jax.Array:
    """Selectively zeroes worlds based on a boolean mask."""
    x = xp.asarray(x)
    return xp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), 0.0, x)


class JaxVectorEnv:
    """A `FuncEnv` batched across `num_envs` worlds via `jax.vmap`."""

    def __init__(
        self, func_env: FuncEnv, num_envs: int, max_episode_steps: int = 0
    ) -> None:
        self.func_env = func_env
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)

        self.single_observation_space = func_env.observation_space
        self.single_action_space = func_env.action_space
        self.pixel_shape = getattr(func_env, "pixel_shape", None)
        width = space_size(func_env.observation_space)
        self.observation_parts = dict(
            getattr(func_env, "observation_parts", None) or {"state": width}
        )
        if sum(self.observation_parts.values()) != width:
            raise ValueError(
                f"observation_parts={self.observation_parts} do not add up to "
                f"the observation's {width} columns"
            )
        self.actor_reads, self.critic_reads = (
            tuple(getattr(func_env, name, None) or self.observation_parts)
            for name in ("actor_reads", "critic_reads")
        )
        # One entry per task, which here is one.
        self.goals = (getattr(func_env, "goal", None),)
        self.metadata = dict(getattr(func_env, "metadata", {}) or {})

        self._v_initial = jax.vmap(func_env.initial, in_axes=(0, None))
        self._v_transition = jax.vmap(func_env.transition, in_axes=(0, 0, 0, None))
        self._v_observation = jax.vmap(func_env.observation, in_axes=(0, 0, None))
        self._v_reward = jax.vmap(func_env.reward, in_axes=(0, 0, 0, 0, None))
        self._v_terminal = jax.vmap(func_env.terminal, in_axes=(0, 0, None))
        self._v_truncal = jax.vmap(func_env.truncal, in_axes=(0, 0, None))
        self._v_state_info = jax.vmap(func_env.state_info, in_axes=(0, None))
        self._v_transition_info = jax.vmap(
            func_env.transition_info, in_axes=(0, 0, 0, None)
        )

    def reset(
        self, key: jax.Array, params: Any = None, num_envs: int | None = None
    ) -> tuple[VecState, Timestep]:
        """Initializes fresh episodes for `num_envs` worlds."""
        n = self.num_envs if num_envs is None else int(num_envs)
        keys = jax.random.split(key, n)
        env_state = self._v_initial(keys, params)
        obs = self._v_observation(env_state, keys, params)
        state = VecState(
            env_state=env_state, obs=obs, steps=jnp.zeros(n, dtype=jnp.int32),
        )
        zeros = jnp.zeros(n, dtype=jnp.float32)
        false = jnp.zeros(n, dtype=jnp.bool_)
        return state, Timestep(
            obs=obs, reward=zeros, terminated=false, truncated=false,
            info=self._v_state_info(env_state, params),
        )

    def step(
        self,
        state: VecState,
        action: jax.Array,
        key: jax.Array,
        reset_pool: VecState | None = None,
        params: Any = None,
    ) -> tuple[VecState, Timestep]:
        """Executes one control step and gathers fresh starts for done worlds."""
        step_key, pool_key = jax.random.split(key)
        keys = jax.random.split(step_key, self.num_envs)

        prev_env_state = state.env_state
        next_env_state = self._v_transition(prev_env_state, action, keys, params)
        reward = self._v_reward(prev_env_state, action, next_env_state, keys, params)
        obs = self._v_observation(next_env_state, keys, params)
        info = self._v_transition_info(
            prev_env_state, action, next_env_state, params,
        )

        terminal = self._v_terminal(next_env_state, keys, params)
        truncal = self._v_truncal(next_env_state, keys, params)

        diverged = nonfinite_worlds(obs, reward)
        obs = zero_worlds(diverged, obs)
        reward = zero_worlds(diverged, reward)

        steps = state.steps + 1
        step_truncated = (
            steps >= self.max_episode_steps if self.max_episode_steps > 0
            else jnp.zeros_like(terminal)
        )
        terminated = jnp.logical_or(
            jnp.logical_and(terminal, jnp.logical_not(truncal)), diverged
        )
        # A blown-up world still runs its predicates, and a large finite state
        # can trip `truncal`; a truncation would bootstrap off that state.
        truncated = jnp.logical_and(
            jnp.logical_or(truncal, step_truncated), jnp.logical_not(diverged)
        )
        done = jnp.logical_or(jnp.logical_or(terminated, truncal), step_truncated)

        info = {
            **info,
            "metrics": {
                **{
                    key: zero_worlds(diverged, value)
                    for key, value in info.get("metrics", {}).items()
                },
                "nonfinite": diverged.astype(jnp.float32),
            },
        }

        timestep = Timestep(
            obs=obs, reward=reward, terminated=terminated, truncated=truncated,
            info=info,
        )
        stepped = VecState(env_state=next_env_state, obs=obs, steps=steps)
        if reset_pool is None:
            return stepped, timestep
        return self._autoreset(stepped, done, reset_pool, pool_key), timestep

    def teacher_observation(
        self, state: VecState, key: jax.Array, params: Any = None
    ) -> jax.Array:
        """What a teacher policy sees of every world's current state."""
        keys = jax.random.split(key, self.num_envs)
        return jax.vmap(self.func_env.teacher_observation, in_axes=(0, 0, None))(
            state.env_state, keys, params,
        )

    def _autoreset(
        self,
        stepped: VecState,
        done: jax.Array,
        reset_pool: VecState,
        key: jax.Array,
    ) -> VecState:
        """Replaces done worlds with randomly gathered starts from the pool."""
        pool_size = reset_pool.obs.shape[0]
        idx = jax.random.randint(key, (self.num_envs,), 0, pool_size)

        def _leaf(pool_leaf: Any, s: Any) -> Any:
            if not (isinstance(s, jnp.ndarray) and s.shape[:1] == done.shape):
                return s
            return jnp.where(
                done.reshape(done.shape + (1,) * (s.ndim - 1)), pool_leaf[idx], s,
            )

        return jax.tree.map(_leaf, reset_pool, stepped)


# A task may read only these off `data`. Add only fields `mj_step` always
# computes: the batch shares one MjData across worlds.
_BATCH_CARRIED = (
    "qpos", "qvel", "act", "qacc_warmstart", "mocap_pos", "mocap_quat", "time",
)
_BATCH_DERIVED = (
    "xpos", "xmat", "xipos", "xanchor", "geom_xpos", "geom_xmat", "site_xpos",
    "subtree_com", "sensordata",
)


@contextlib.contextmanager
def _physics_already_stepped(
    action: jax.Array, fields: Mapping[str, jax.Array], n_substeps: int
) -> Iterator[None]:
    """Makes a task's `mjx_env.step` return results the batch already computed."""
    real = mjx_env.step

    def step(
        model: mjx.Model,
        data: mjx.Data,
        task_action: jax.Array,
        task_substeps: int = 1,
    ) -> mjx.Data:
        del model
        if task_action is not action or task_substeps != n_substeps:
            raise ValueError(
                "impl=batch steps physics before the task runs, so the task must "
                "hand mjx_env.step its action and n_substeps unchanged."
            )
        return data.replace(ctrl=action, **fields)

    mjx_env.step = step
    try:
        yield
    finally:
        mjx_env.step = real


def fields_the_task_reads_that_batch_never_updates(
    func_env: FuncEnv, n_substeps: int
) -> list[str]:
    """The `data` fields the task's step reads that the batch does not return."""
    key = jax.random.PRNGKey(0)
    state = jax.eval_shape(func_env.initial, key)
    returned = {"ctrl", *_BATCH_CARRIED, *_BATCH_DERIVED}
    fields = {name: getattr(state.data, name) for name in returned - {"ctrl"}}
    action = jax.ShapeDtypeStruct(func_env.action_space.shape, FLOAT)

    def outputs(
        state: mjx_env.State, fields: dict[str, jax.Array], action: jax.Array
    ) -> mjx_env.State:
        with _physics_already_stepped(action, fields, n_substeps):
            next_state = func_env.transition(state, action, key)
        # The next `data` passes every field through, read or not.
        return next_state.replace(data=None)

    jaxpr = jax.make_jaxpr(outputs)(state, fields, action).jaxpr
    _, used = pe.dce_jaxpr(jaxpr, [True] * len(jaxpr.outvars))
    paths = jax.tree_util.tree_flatten_with_path(state)[0]
    read = {
        path[1].name
        for (path, _), is_used in zip(paths, used)
        if is_used and path[0].name == "data"
    }
    return sorted(read - returned)


def _available_cores() -> int:
    """The cores this process may run on, which a pinned run narrows."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


class BatchVectorEnv(JaxVectorEnv):
    """A playground task whose physics runs on a `mujoco.batch` thread pool.

    Everything but the physics is `JaxVectorEnv`: resets, auto-reset and the
    upstream task's observation and reward stay in the compiled program.
    """

    def __init__(
        self,
        func_env: FuncEnv,
        num_envs: int,
        max_episode_steps: int = 0,
        num_threads: int | None = None,
    ) -> None:
        super().__init__(func_env, num_envs, max_episode_steps)
        nthread = int(num_threads or _available_cores())
        self._batch = batch.Batch(
            func_env.mj_model, nsim=self.num_envs,
            nthread=min(nthread, self.num_envs),
        )
        self._n_substeps = int(func_env.n_substeps)
        stale_fields = fields_the_task_reads_that_batch_never_updates(
            func_env, self._n_substeps,
        )
        if stale_fields:
            raise ValueError(
                f"impl=batch cannot run {type(func_env.env).__name__}: it reads "
                f"data.{stale_fields}, which mujoco.batch never updates."
            )
        self._rows = {
            name: self._batch.bind(name)
            for name in (*_BATCH_CARRIED, *_BATCH_DERIVED, "ctrl")
        }
        self._spec = {
            name: jax.ShapeDtypeStruct(self._field_shape(name), FLOAT)
            for name in (*_BATCH_CARRIED, *_BATCH_DERIVED)
        }
        self._last = {
            name: np.full(self._spec[name].shape, np.nan, FLOAT)
            for name in _BATCH_CARRIED
        }
        randomization = getattr(func_env, "randomization", None)
        if randomization is not None and not randomization.nominal:
            self._physics = np.full(
                (self.num_envs, randomization.size), np.nan, FLOAT
            )
        else:
            self._physics = None
        self._v_transition = self._transition

    def _field_shape(self, name: str) -> tuple[int, ...]:
        """The shape MJX gives a field, where the batch's rows hold it flat."""
        shape = self._rows[name].shape
        if name == "time":
            return (self.num_envs,)
        return shape[:-1] + (3, 3) if name.endswith("xmat") else shape

    def _load_physics(self, physics: np.ndarray) -> np.ndarray:
        """Gives the worlds that drew new physics their own model values.

        Returns:
            Which worlds those are, as a mask.
        """
        redrawn = (physics != self._physics).any(axis=1)
        ids = np.flatnonzero(redrawn)
        if ids.size:
            fields = self.func_env.randomization.scaled_fields(
                self.func_env.mj_model, physics[ids], xp=np,
            )
            for name, values in fields.items():
                self._batch.expand(name)[ids] = values
            self._batch.set_const(ids)
            self._physics[ids] = physics[ids]
        return redrawn

    def _step_physics(
        self,
        carried: dict[str, jax.Array],
        action: jax.Array,
        physics: jax.Array | None = None,
    ) -> dict[str, np.ndarray]:
        """Steps every world, reloading those the program moved since last time.

        The rows stay authoritative at float64 between steps. A world's carried
        float32 fields only differ from what was last returned when the program
        replaced them: an auto-reset, a fresh reset, or a task editing `data`.
        """
        stale = np.zeros(self.num_envs, dtype=bool)
        if physics is not None:
            stale |= self._load_physics(np.asarray(physics))
        for name, value in carried.items():
            stale |= (np.asarray(value) != self._last[name]).reshape(
                self.num_envs, -1,
            ).any(axis=1)
        ids = np.flatnonzero(stale)
        if ids.size:
            for name, value in carried.items():
                row = self._rows[name]
                row[ids] = np.asarray(value)[ids].reshape(row[ids].shape)

        self._rows["ctrl"][:] = np.asarray(action)
        # mjSTAGE_NONE: derived fields lag a substep, as after `mjx.step`.
        self._batch.step(nstep=self._n_substeps)

        out = {
            name: self._rows[name].reshape(self._spec[name].shape).astype(FLOAT)
            for name in self._spec
        }
        self._last = {name: out[name] for name in _BATCH_CARRIED}
        return out

    def _transition(
        self,
        state: mjx_env.State,
        action: jax.Array,
        keys: jax.Array,
        params: Any,
    ) -> mjx_env.State:
        carried = {name: getattr(state.data, name) for name in _BATCH_CARRIED}
        # Ordered: the rows are stateful, so steps must run in sequence with each
        # other and with the loop feeding them.
        fields = io_callback(
            self._step_physics, self._spec, carried, action,
            None if self._physics is None else state.info["physics"],
            ordered=True,
        )

        def one(
            world: mjx_env.State,
            world_action: jax.Array,
            key: jax.Array,
            world_fields: dict[str, jax.Array],
        ) -> mjx_env.State:
            with _physics_already_stepped(
                world_action, world_fields, self._n_substeps,
            ):
                return self.func_env.transition(world, world_action, key, params)

        return jax.vmap(one)(state, action, keys, fields)
