"""Hindsight replay: which goals a draw is given, and what it is paid for them."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from roxie.agents.utils import Transition, build_replay, transition_prototype
from roxie.environment.functional import FuncEnv, GoalSpec, box, unbounded_box
from roxie.environment.multitask import MultiTaskEnv
from roxie.environment.vector import JaxVectorEnv
from roxie.utils.hindsight import HindsightGoals
from tests import harness

EPISODE = 7
UNREACHABLE = -50.0


def _sparse(achieved, desired):
    return -jnp.any(achieved != desired).astype(jnp.float32)


class Walker1D(FuncEnv):
    """Walks right one unit a step from a random origin, towards no real goal.

    Observes `[*pad, position, goal]`, so tasks differ in where the goal sits.
    """

    action_space = box(-1.0, 1.0, shape=(1,))

    def __init__(self, pad=0, goal=True):
        self.pad = pad
        self.observation_space = unbounded_box(pad + 2)
        if goal:
            self.goal = GoalSpec((pad,), (pad + 1,), _sparse)

    def initial(self, rng, params=None):
        return jnp.floor(jax.random.uniform(rng) * 50.0)

    def transition(self, state, action, rng, params=None):
        return state + 1.0

    def observation(self, state, rng, params=None):
        return jnp.concatenate([jnp.full(self.pad, 9.0),
                                jnp.stack([state, UNREACHABLE])])

    def reward(self, state, action, next_state, rng, params=None):
        return jnp.float32(-1.0)

    def terminal(self, state, rng, params=None):
        return jnp.bool_(False)


def _multitask():
    """Two goal tasks with different goal columns, and one without a goal."""
    return MultiTaskEnv({
        name: JaxVectorEnv(env, 2, max_episode_steps=EPISODE)
        for name, env in (("near", Walker1D()), ("far", Walker1D(pad=2)),
                          ("plain", Walker1D(goal=False)))
    })


def _single():
    return JaxVectorEnv(Walker1D(), 4, max_episode_steps=EPISODE)


def _filled(env, n_step, steps, slots=32, **hindsight):
    n = env.num_envs
    width = env.single_observation_space.shape[0]
    memory = OmegaConf.create({
        "_target_": "flashbax.buffers.make_flat_buffer",
        "max_length": n * slots, "min_length": n, "sample_batch_size": n * slots,
        "add_sequences": False, "add_batch_size": n,
    })
    replay = build_replay(
        memory, n_step, transition_prototype(width, 1),
        task_ids=getattr(env, "task_ids", None),
        hindsight=HindsightGoals(env, **hindsight),
    )
    buffer = replay.init()
    key = jax.random.PRNGKey(0)
    step = jax.jit(env.step)
    state, _ = env.reset(key)
    for t in range(steps):
        pool, _ = env.reset(jax.random.fold_in(key, t))
        action = jnp.zeros((n, 1), jnp.float32)
        obs = state.obs
        state, ts = step(state, action, jax.random.fold_in(key, t), pool)
        buffer = replay.add(buffer, replay.with_achieved_goal(Transition(
            observation=obs, action=action, reward=ts.reward,
            terminal=ts.terminated, truncation=ts.truncated,
        ), ts.obs))
    return replay, buffer


def _draws(replay, buffer, n_step, weights=None):
    """64 draws' first step, plus the window's later observations."""
    draw = jax.jit(replay.draw)
    out = []
    for i in range(64):
        exp = draw(buffer, jax.random.PRNGKey(i), weights).experience
        if n_step == 1:
            out.append((exp.first.observation, exp.first.reward,
                        exp.second.observation))
        else:
            out.append((exp.observation[:, 0], exp.reward[:, 0],
                        exp.observation[:, 1]))
    return [np.concatenate(x) for x in zip(*out)]


# 20 steps leave the last episode running and the buffer short; 45 wrap it.
@pytest.mark.parametrize("steps", [20, 45], ids=["partial", "wrapped"])
@pytest.mark.parametrize("n_step", [1, 3], ids=["flat", "trajectory"])
def test_hindsight_goals_come_from_the_steps_own_future(n_step, steps):
    replay, buffer = _filled(_single(), n_step, steps)
    obs, reward, next_obs = _draws(replay, buffer, n_step)
    swapped = obs[:, 1] != UNREACHABLE
    np.testing.assert_allclose(swapped.mean(), 0.8, atol=0.03)

    ahead = (obs[:, 1] - obs[:, 0])[swapped]
    # The position grows by one a step, so this is how far ahead the goal was.
    assert set(np.unique(ahead)) == set(range(1, EPISODE + 1))
    np.testing.assert_array_equal(reward[swapped], np.where(ahead == 1, 0.0, -1.0))
    np.testing.assert_array_equal(reward[~swapped], -1.0)
    # The critic's bootstrap has to be asked about the same goal.
    np.testing.assert_array_equal(next_obs[:, 1], obs[:, 1])


def test_a_future_goal_never_crosses_an_episode_or_the_newest_step():
    replay, buffer = _filled(_single(), 1, steps=20)
    exp = buffer.experience
    done = np.asarray(exp.truncation)[:, :20]
    achieved = np.asarray(exp.achieved_goal)[:, :20, 0]
    rows, start = np.divmod(np.arange(4 * 20), 20)
    left = np.asarray(replay.hindsight._steps_left(buffer, rows, start))
    for row, first, count in zip(rows, start, left):
        last = first + count - 1
        assert last == 19 or done[row, last]
        assert not done[row, first:last].any()
        assert achieved[row, last] - achieved[row, first] == count - 1


def test_final_takes_the_episodes_last_goal():
    # Two whole episodes, so every draw has a known end.
    replay, buffer = _filled(_single(), 1, steps=2 * EPISODE, strategy="final")
    obs, _, _ = _draws(replay, buffer, 1)
    exp = buffer.experience
    ends = {(float(e - k)): float(e)
            for row in np.asarray(exp.achieved_goal)[:, [EPISODE - 1, 2 * EPISODE - 1], 0]
            for e in row for k in range(1, EPISODE + 1)}
    swapped = obs[:, 1] != UNREACHABLE
    ahead = obs[swapped, 1] - obs[swapped, 0]
    assert ahead.min() >= 1 and ahead.max() == EPISODE
    assert set(obs[swapped, 1]) <= set(ends.values())


def test_each_task_is_relabelled_in_its_own_columns():
    env = _multitask()
    replay, buffer = _filled(env, 1, steps=20)
    obs, reward, _ = _draws(replay, buffer, 1, jnp.asarray([0.2, 0.5, 0.3]))
    tasks = obs[:, -3:].argmax(-1)
    np.testing.assert_allclose(np.bincount(tasks) / tasks.size, [0.2, 0.5, 0.3],
                               atol=0.03)
    for task, column in ((0, 0), (1, 2)):
        mine = obs[tasks == task]
        ahead = mine[:, column + 1] - mine[:, column]
        swapped = mine[:, column + 1] != UNREACHABLE
        np.testing.assert_allclose(swapped.mean(), 0.8, atol=0.05)
        assert ahead[swapped].min() >= 1 and ahead[swapped].max() <= EPISODE
        np.testing.assert_array_equal(
            reward[tasks == task], np.where(ahead == 1, 0.0, -1.0))
    np.testing.assert_array_equal(obs[tasks == 1][:, :2], 9.0)
    np.testing.assert_array_equal(obs[tasks == 2][:, 1], UNREACHABLE)


def test_a_goal_moves_with_its_columns_when_an_earlier_part_is_padded():
    envs = {"narrow": Walker1D(pad=1), "wide": Walker1D(pad=3)}
    for env in envs.values():
        env.observation_parts = {"pad": env.pad, "state": 2}
    goals = MultiTaskEnv({
        name: JaxVectorEnv(env, 1) for name, env in envs.items()
    }).goals
    assert [(g.achieved, g.desired) for g in goals] == [((3,), (4,))] * 2


def test_hindsight_refuses_what_it_cannot_honour():
    goalless = JaxVectorEnv(Walker1D(goal=False), 2, max_episode_steps=EPISODE)
    with pytest.raises(ValueError, match="GoalSpec"):
        HindsightGoals(goalless)
    with pytest.raises(ValueError, match="strategy"):
        HindsightGoals(_single(), strategy="random")
    with pytest.raises(ValueError, match="at least 1"):
        HindsightGoals(_single(), goals_per_transition=0)
    agent = harness.build("ddpg")
    agent.replay.hindsight = HindsightGoals(_single())
    with pytest.raises(ValueError, match="teacher"):
        agent.set_teacher(None, None)


def test_the_reacher_is_paid_by_the_goal_it_declares(rng_key):
    """Relabelling with the original goal must reproduce the env's own reward."""
    from examples.hindsight.reacher import build_playground_env

    env = build_playground_env(
        "GoalReacherEasy", num_envs=64, test_episodes=1, max_episode_steps=50,
    ).env
    goal = env.goals[0]
    state, _ = env.reset(rng_key)
    target = state.obs[:, goal.desired]
    step = jax.jit(env.step)
    seen = set()
    for i in range(20):
        key = jax.random.fold_in(rng_key, i)
        action = jax.random.uniform(key, (64, 2), jnp.float32, -1.0, 1.0)
        state, ts = step(state, action, key)
        np.testing.assert_array_equal(ts.obs[:, goal.desired], target)
        paid = jax.vmap(goal.reward)(ts.obs[:, goal.achieved], target)
        np.testing.assert_array_equal(paid, ts.reward)
        seen |= set(np.asarray(ts.reward).tolist())
    assert seen == {-1.0, 0.0}
