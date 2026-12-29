"""Non-learning baselines — PLAY-ONLY, not trainable.

They exist to drive an env with a fixed policy: a sanity check that a task is
wired up, a floor to read a learned return against, something to hand `play.py`.
None of them can be *trained*: the training loop's `collect` compiles a whole
chunk of acting against an actor and observation statistics it hands in, and
these policies ARE their own Python state — there is nothing to hand them. So
`learn` raises here rather than returning a silent zero, which would read as a
converged loss.
"""

from pathlib import Path
from typing import Any, Dict, NoReturn, Self

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

from roxie.agents.agent import Agent, TrainState
from roxie.agents.utils import Transition
from roxie.utils.checkpoint import read_checkpoint
from roxie.utils.math import scale_to_env
from roxie.utils.precision import FLOAT


class PlayOnlyAgent(Agent):
    """The half of the agent contract a fixed policy can honour.

    `Agent._compile_and_run` is abstract, so every agent answers for a
    learning pass; these answer that they have no gradient work at all. `learn`
    itself is overridden because the base sizes the pass off `hp`, which a
    baseline does not have. One base rather than four copies, so the message a
    user who points `train.py` at a baseline sees is written once.
    """

    def learn(
        self, agent_rng: jax.Array, n_steps: int | None = None
    ) -> NoReturn:
        raise NotImplementedError(
            f"{type(self).__name__} is a non-learning baseline and cannot be "
            f"trained — it has nothing to learn, and its acting cannot be "
            f"compiled against a handed-in actor. Drive it with "
            f"`roxie/play.py` instead."
        )

    def _compile_and_run(
        self, agent_rng: jax.Array, target_steps: int
    ) -> NoReturn:
        """Unreachable: `learn` raises before it sizes a pass."""
        self.learn(agent_rng)

    def _export_hyperparams(self) -> Dict[str, Any]:
        """No knobs by default; a baseline with its own replaces this."""
        return {}


class NormalRandom(PlayOnlyAgent):
    """Random agent producing actions from normal distributions."""

    def __init__(
        self,
        env_obs_size: int,
        env_action_size: int,
        action_low: jnp.ndarray,
        action_high: jnp.ndarray,
        seed: int = 0,
        loc: float = 0,
        scale: float = 1,
    ) -> None:
        self.loc = loc
        self.scale = scale
        self.action_size = env_action_size
        self.action_low = action_low
        self.action_high = action_high
        self.np_random = np.random.RandomState(seed)

    def select_action(
        self,
        observation: jnp.ndarray,
        key: jax.Array | None = None,
        evaluate: bool = False,
    ) -> tuple[np.ndarray, None, dict]:
        return self._policy(observation), None, {}

    def _policy(self, observations: jnp.ndarray) -> np.ndarray:
        return self.np_random.normal(self.loc, self.scale, self.action_size)


class UniformRandom(PlayOnlyAgent):
    """Random agent producing actions from uniform distributions."""

    def initialize(
        self,
        observation_space: spaces.Space,
        action_size: int,
        seed: int | None = None,
    ) -> None:
        self.action_size = action_size
        self.np_random = np.random.RandomState(seed)

    def select_action(
        self,
        observation: jnp.ndarray,
        key: jax.Array | None = None,
        evaluate: bool = False,
    ) -> tuple[np.ndarray, None, dict]:
        return self._policy(observation), None, {}

    def _policy(self, observations: jnp.ndarray) -> np.ndarray:
        return self.np_random.uniform(-1, 1, self.action_size)


class OrnsteinUhlenbeck(PlayOnlyAgent):
    """Non-learning baseline that drives the env with a temporally correlated
    Ornstein-Uhlenbeck process instead of a learned policy.

    Useful as a sanity-check / exploration baseline: it conforms to the half of
    the agent contract the ``play`` loop expects (``select_action`` /
    ``buffer_transitions`` / ``save`` / ``load`` with batched JAX actions in env
    units), but never learns. The OU state is kept per env and decorrelated back
    to zero when an episode resets.
    """

    def __init__(
        self,
        env_obs_size: int,
        env_action_size: int,
        action_low: jnp.ndarray,
        action_high: jnp.ndarray,
        *,
        scale: float = 0.2,
        theta: float = 0.15,
        dt: float = 1e-2,
        clip: float = 2.0,
        mu: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.action_size = int(env_action_size)
        self.action_low = action_low
        self.action_high = action_high
        self.scale = scale
        self.theta = theta
        self.dt = dt
        self.clip = clip
        self.mu = mu
        self.seed = int(seed)

        # Sized on the first `step`, once the number of envs is known.
        self.actions = None
        # Folded into the key so the noise advances under a constant key (play).
        self._t = 0

        print("OrnsteinUhlenbeck agent initialized.")
        print("Hyper Params:", self._export_hyperparams())

    def select_action(
        self,
        observation: jnp.ndarray,
        key: jax.Array | None = None,
        evaluate: bool = False,
    ) -> tuple[jnp.ndarray, None, dict]:
        """The agent contract's one acting method, minus its keyword-only half:
        this policy is its own state, so there is nothing a caller could hand it
        to trace against — which is why these baselines are play-only."""
        batch = observation.shape[0]
        if self.actions is None or self.actions.shape[0] != batch:
            self.actions = jnp.zeros((batch, self.action_size), dtype=FLOAT)

        step_key = jax.random.fold_in(key, self._t)
        self._t += 1

        noise = jnp.clip(
            jax.random.normal(step_key, self.actions.shape, dtype=FLOAT),
            -self.clip, self.clip,
        )
        actions = self.actions + self.theta * self.dt * (self.mu - self.actions)
        actions = actions + self.scale * jnp.sqrt(self.dt) * noise
        self.actions = jnp.clip(actions, -1.0, 1.0)

        action = scale_to_env(self.actions, self.action_low, self.action_high)
        return action, None, {}

    def buffer_transitions(
        self,
        transition: Transition,
        next_obs: jnp.ndarray,
        *,
        state: TrainState | None = None,
        update_stats: bool = True,
    ) -> None:
        # Nothing to store; a fresh episode starts from zero noise.
        if self.actions is not None:
            done = jnp.logical_or(transition.terminal, transition.truncation)
            keep = (1.0 - done.astype(self.actions.dtype))[:, None]
            self.actions = self.actions * keep

    def _export_hyperparams(self) -> Dict[str, Any]:
        return {
            "scale": float(self.scale),
            "theta": float(self.theta),
            "dt": float(self.dt),
            "clip": float(self.clip),
            "mu": float(self.mu),
            "seed": int(self.seed),
            "env_action_size": int(self.action_size),
        }

    # Only the payload is overridden, so `Agent`'s reader still reads it.
    def checkpoint_payload(
        self, *, extra_metadata: dict[str, Any] | None = None, **_: Any
    ) -> dict[str, Any]:
        return {
            "format_version": 1,
            "hyperparams": self._export_hyperparams(),
            "action_low": np.asarray(jax.device_get(self.action_low)),
            "action_high": np.asarray(jax.device_get(self.action_high)),
            "metadata": (extra_metadata or {}),
        }

    @classmethod
    def load(
        cls, path: str | Path, env_obs_size: int, env_act_size: int, **_: Any
    ) -> Self:
        path = Path(path).resolve()
        loaded = read_checkpoint(path)
        hyper = loaded.get("hyperparams", {}) or {}
        agent = cls(
            env_obs_size=env_obs_size,
            env_action_size=env_act_size,
            action_low=jnp.asarray(loaded["action_low"], dtype=FLOAT),
            action_high=jnp.asarray(loaded["action_high"], dtype=FLOAT),
            scale=hyper.get("scale", 0.2),
            theta=hyper.get("theta", 0.15),
            dt=hyper.get("dt", 1e-2),
            clip=hyper.get("clip", 2.0),
            mu=hyper.get("mu", 0.0),
            seed=hyper.get("seed", 0),
        )
        print(f"OrnsteinUhlenbeck agent loaded from {path}")
        return agent


class Constant(PlayOnlyAgent):
    """Agent producing a unique constant action."""

    def __init__(self, constant: float = 0.0) -> None:
        self.constant = constant

    def initialize(
        self,
        observation_space: spaces.Space,
        action_size: int,
        seed: int | None = None,
    ) -> None:
        self.action_size = action_size

    def select_action(
        self,
        observation: jnp.ndarray,
        key: jax.Array | None = None,
        evaluate: bool = False,
    ) -> tuple[np.ndarray, None, dict]:
        return self._policy(observation), None, {}

    def _policy(self, observations: jnp.ndarray) -> np.ndarray:
        return np.full(self.action_size, self.constant)
