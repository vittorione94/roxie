"""The dm_control reacher as a goal-conditioned env with a sparse reward.

mujoco_playground's `Reacher` shows the policy its goal only as the vector from
the finger to the target, which hindsight replay cannot rewrite. This subclass
observes both positions instead and declares them as its `GoalSpec`. It pays
the paper's reward: 0 on the target and -1 everywhere else.

Importing this module registers `GoalReacherEasy` and `GoalReacherHard`, which
differ in target size. `experiments/hindsight/reacher_ddpg.yaml` trains both.
"""

import functools

import jax.numpy as jnp
from mujoco_playground import dm_control_suite
from mujoco_playground._src.dm_control_suite import reacher

from roxie.environment.functional import GoalSpec
# An `env._target_` names the builder through this module, not `loader`, so that
# building the env registers it first.
from roxie.environment.loader import build_playground_env  # noqa: F401


class GoalReacher(reacher.Reacher):
    """A reacher observing `[qpos, qvel, finger xy, target xy]`."""

    def _post_init(self):
        super()._post_init()
        joints = self.mj_model.nq + self.mj_model.nv
        self.goal = GoalSpec(
            achieved=(joints, joints + 1),
            desired=(joints + 2, joints + 3),
            reward=self._reached,
        )

    def _reached(self, finger, target):
        return -(jnp.linalg.norm(finger - target) > self._radii).astype(jnp.float32)

    def _finger_and_target(self, data):
        # The target off `mocap_pos`: `geom_xpos` still holds the model's default
        # at reset, and the goal must not change within an episode.
        return (data.geom_xpos[self._finger_geom_id, :2],
                data.mocap_pos[self._target_mocap_body_id, :2])

    def _get_obs(self, data, info):
        return jnp.concatenate([data.qpos, data.qvel, *self._finger_and_target(data)])

    def _get_reward(self, data, action, info, metrics):
        return self._reached(*self._finger_and_target(data))


for _name, _size in (("GoalReacherEasy", reacher.BIG_TARGET),
                     ("GoalReacherHard", reacher.SMALL_TARGET)):
    dm_control_suite.register_environment(
        _name, functools.partial(GoalReacher, target_size=_size),
        reacher.default_config,
    )
