"""Physics that differs between episodes, for `mujoco_playground` tasks.

An episode draws factors that multiply the model's own values. They travel in
the env state as one vector, so a reset changes a world's physics without
recompiling, and the critic can be shown exactly what was drawn.
"""

from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from roxie.utils.precision import FLOAT

_LINEAR_GAINS = (mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtGain.mjGAIN_AFFINE)


class PhysicsRandomization:
    """The ranges an episode's physics is drawn from.

    Attributes:
        nominal: whether every draw is 1, the model's own physics.
        size: how many factors an episode draws.
    """

    def __init__(
        self,
        ranges: Mapping[str, Sequence[float]],
        model: mujoco.MjModel,
        nominal: bool = False,
    ) -> None:
        """Lays the factors out as one vector.

        Args:
            ranges: `(low, high)` of the uniform draw for any of `mass`, one
              factor per body, which its inertia follows; `friction`, one for
              every contact; and `strength`, one for the force of every
              actuator.
            model: the task's.
            nominal: draw 1 whatever the ranges, as evaluation does.
        """
        # The world body, which comes first, has no mass to scale.
        widths = {"mass": model.nbody - 1, "friction": 1, "strength": 1}
        unknown = sorted(set(ranges) - set(widths))
        if unknown:
            raise ValueError(
                f"randomize: cannot randomize {unknown}, only {list(widths)}"
            )
        for name, (low, high) in ranges.items():
            if not 0.0 < low <= high:
                raise ValueError(
                    f"randomize.{name}=[{low}, {high}] is no range of factors"
                )
        if "strength" in ranges and not np.isin(
                model.actuator_gaintype, _LINEAR_GAINS).all():
            raise ValueError(
                "randomize.strength scales motors and servos, but this model "
                "has actuators of another kind"
            )
        self.nominal = nominal
        self._slices, bounds, start = {}, [], 0
        for name in ranges:
            self._slices[name] = slice(start, start + widths[name])
            bounds += [ranges[name]] * widths[name]
            start += widths[name]
        self.size = start
        self._low, self._high = np.asarray(bounds, FLOAT).T

    def draw(self, key: jax.Array) -> jax.Array:
        """The `(size,)` factors of one episode."""
        if self.nominal:
            return jnp.ones(self.size, FLOAT)
        return jax.random.uniform(key, (self.size,), FLOAT, self._low, self._high)

    def scaled_fields(
        self, model: Any, factors: jax.Array | np.ndarray, xp: ModuleType = jnp
    ) -> dict[str, Any]:
        """The model fields the factors change, by name.

        Args:
            model: an MJX or a C model.
            factors: `(..., size)`; the fields get the same leading axes.
            xp: `jnp`, or `np` to stay on the host at the C model's precision.
        """
        drawn = {name: factors[..., cols] for name, cols in self._slices.items()}
        fields = {}
        if "mass" in drawn:
            mass = xp.concatenate(
                [xp.ones_like(factors[..., :1]), drawn["mass"]], axis=-1
            )
            fields["body_mass"] = model.body_mass * mass
            fields["body_inertia"] = model.body_inertia * mass[..., None]
        if "friction" in drawn:
            # Some feet collide through `<pair>`s, which ignore their geoms'.
            for name in ("geom_friction", "pair_friction"):
                fields[name] = getattr(model, name) * drawn["friction"][..., None]
        if "strength" in drawn:
            # Limits too, or a saturated actuator would push as hard as before.
            for name in ("actuator_gainprm", "actuator_biasprm",
                         "actuator_forcerange", "jnt_actfrcrange",
                         "tendon_actfrcrange"):
                fields[name] = getattr(model, name) * drawn["strength"][..., None]
        return fields
