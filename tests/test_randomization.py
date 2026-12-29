"""Playground tasks whose physics differs from one training episode to the next."""

import copy

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from omegaconf import OmegaConf

from roxie.agents.utils import build_agent
from roxie.environment.functional import space_size
from roxie.environment.loader import (
    build_env,
    build_playground_env,
    network_columns,
    publish_env_shapes,
)
from roxie.utils.trainer import Trainer
from tests import harness

KEY = jax.random.PRNGKey(0)
RANGES = {"mass": (0.5, 1.5), "friction": (0.5, 1.5), "strength": (0.5, 1.5)}
WORLDS = 3


@pytest.fixture(scope="module", params=["jax", "batch"])
def walker(request):
    """`(training env, evaluation env, compiled step)` of a randomized walker."""
    bundle = build_playground_env(
        "WalkerWalk", impl=request.param, num_envs=WORLDS, test_episodes=2,
        randomize=RANGES, max_episode_steps=4,
        num_threads=2 if request.param == "batch" else None,
    )
    return *bundle, jax.jit(bundle.env.step)


def _assert_steps_like_a_model_scaled_by_hand(env, step, state):
    """Each world against C MuJoCo on a model given that world's factors."""
    nominal, factors = env.func_env.mj_model, state.env_state.info["physics"]
    actions = jax.random.uniform(
        KEY, (WORLDS, nominal.nu), jnp.float32, minval=-1.0, maxval=1.0)
    after, _ = step(state, actions, KEY)
    by_hand = []
    for world in range(WORLDS):
        *mass, friction, strength = np.asarray(factors[world], np.float64)
        model = copy.copy(nominal)
        model.body_mass[1:] *= mass
        model.body_inertia[1:] *= np.array(mass)[:, None]
        model.geom_friction[:] *= friction
        # Motors: a stronger one is one with a longer lever.
        model.actuator_gear[:] *= strength
        data = mujoco.MjData(model)
        mujoco.mj_setConst(model, data)
        for name in ("qpos", "qvel", "qacc_warmstart"):
            getattr(data, name)[:] = getattr(state.env_state.data, name)[world]
        data.ctrl[:] = actions[world]
        mujoco.mj_step(model, data, nstep=env.func_env.n_substeps)
        by_hand.append(data.qvel.copy())
    got = np.asarray(after.env_state.data.qvel)
    np.testing.assert_allclose(got, by_hand, atol=2e-2, rtol=2e-2)
    assert np.abs(got[0] - got[1]).max() > 0.1
    return after


def test_every_episode_steps_by_the_physics_it_drew(walker):
    env, _, step = walker
    state, pool = env.reset(KEY)[0], env.reset(jax.random.PRNGKey(1))[0]
    drawn = state.env_state.info["physics"]
    state = _assert_steps_like_a_model_scaled_by_hand(env, step, state)

    # Four steps truncate the first episodes; the next ones come from the pool.
    actions = jnp.zeros((WORLDS, env.func_env.mj_model.nu), jnp.float32)
    for _ in range(3):
        state, timestep = step(state, actions, KEY, pool)
    assert timestep.truncated.all()
    redrawn = np.asarray(state.env_state.info["physics"])
    assert not np.any(np.all(redrawn == drawn, axis=1))
    assert {tuple(x) for x in redrawn} <= {
        tuple(x) for x in np.asarray(pool.env_state.info["physics"])}
    _assert_steps_like_a_model_scaled_by_hand(env, step, state)


def test_new_physics_does_not_recompile(walker):
    env, _, _ = walker
    traces = []

    @jax.jit
    def step(state, actions, key, pool):
        traces.append(1)
        return env.step(state, actions, key, pool)

    actions = jnp.zeros((WORLDS, env.func_env.mj_model.nu), jnp.float32)
    for seed in range(3):
        state = env.reset(jax.random.PRNGKey(seed))[0]
        step(state, actions, KEY, state)
    assert len(traces) == 1


def test_the_critic_alone_sees_the_draw_and_evaluation_keeps_the_tasks(walker):
    env, test_env, _ = walker
    size = env.func_env.mj_model.nbody - 1 + 2
    seen = env.single_observation_space.shape[0] - size
    for driver in (env, test_env):
        assert network_columns(driver, {}) == ([[0, seen]], [[0, seen + size]])

    state = env.reset(KEY)[0]
    np.testing.assert_array_equal(
        state.obs[:, seen:], state.env_state.info["physics"])
    held_out = test_env.reset(KEY)[0]
    np.testing.assert_array_equal(held_out.obs[:, seen:], np.ones((2, size)))
    # The same starts a run without randomization is scored on.
    plain = build_playground_env("WalkerWalk", impl="jax", num_envs=2).env
    np.testing.assert_array_equal(held_out.obs[:, :seen], plain.reset(KEY)[0].obs)


@pytest.mark.parametrize("ranges, match", [
    ({"gravity": (1, 2)}, "cannot randomize"),
    ({"mass": (0, 1)}, "no range"),
    ({"mass": (2, 1)}, "no range"),
])
def test_ranges_that_mean_nothing_are_refused(ranges, match):
    with pytest.raises(ValueError, match=match):
        build_playground_env("CartpoleBalance", randomize=ranges)


def test_a_randomized_run_replays_on_the_tasks_own_physics(tmp_path):
    from roxie.utils.playback import load_policy, make_stepper

    agent_block = OmegaConf.load(harness.CONFIGS / "agent" / "sac.yaml")
    agent_block.memory_config.update(
        max_length=256, min_length=8, sample_batch_size=16)
    cfg = OmegaConf.create({
        "env": {
            "_target_": "roxie.environment.loader.build_playground_env",
            "env_name": "CartpoleBalance", "impl": "batch", "parallel_envs": 2,
            "randomize": {name: list(x) for name, x in RANGES.items()},
        },
        "agent": agent_block,
    })
    (tmp_path / ".hydra").mkdir()
    OmegaConf.save(cfg, tmp_path / ".hydra" / "config.yaml")

    env = build_env(cfg.env, num_envs=2).env
    publish_env_shapes(cfg.env, *network_columns(env, cfg.env), 1)
    agent = build_agent(
        cfg.agent, env_obs_size=space_size(env.single_observation_space),
        env_action_size=1, action_low=-jnp.ones(1, jnp.float32),
        action_high=jnp.ones(1, jnp.float32),
    )
    trainer = Trainer(output_dir=str(tmp_path))
    trainer.steps = 100
    trainer._save(agent, epochs=1, episodes=0, gradient_steps=0)
    trainer._checkpoint_manager.close()

    play = load_policy(str(tmp_path / "checkpoints" / "100"), verbose=False)
    reset, step = make_stepper(play.cfg, play.func_env, verbose=False)
    state = reset(KEY)
    action, *_ = play.agent.select_action(
        play.observe(state)[None], KEY, evaluate=True)
    state = step(state, action[0])
    np.testing.assert_array_equal(play.observe(state)[-4:], np.ones(4))
    assert np.isfinite(play.observe(state)).all()
