"""A student of any agent trains on a frozen teacher's labels.

The teacher sees columns the student does not, and is a checkpoint written and
read back as a real run's is.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from flax import nnx
from hydra.utils import instantiate
from omegaconf import OmegaConf

from roxie.agents.teacher import load_teacher
from roxie.environment import functional
from roxie.environment.multitask import MultiTaskEnv
from roxie.environment.vector import JaxVectorEnv
from roxie.losses.actor_losses import dagger_loss_fn
from roxie.models.actors import StochasticActor
from roxie.utils.rollout import build_rollout
from tests import harness
from tests.harness import ACT, AGENTS, ENVS, OBS

PRIVILEGED = 2 * OBS
LOW, HIGH = -jnp.ones(ACT, jnp.float32), jnp.ones(ACT, jnp.float32)


class _PrivilegedEnv(functional.FuncEnv):
    """A random walk whose teacher also sees the state's squares.

    A function of what the student sees, so that a stored observation is enough
    to work out the label that belongs to it.
    """

    observation_space = functional.unbounded_box(OBS)
    action_space = functional.box(-1.0, 1.0, shape=(ACT,))

    def initial(self, rng, params=None):
        return jax.random.normal(rng, (OBS,), jnp.float32)

    def transition(self, state, action, rng, params=None):
        return 0.9 * state + 0.3 * jax.random.normal(rng, state.shape, jnp.float32)

    def observation(self, state, rng, params=None):
        return state

    def teacher_observation(self, state, rng, params=None):
        return jnp.concatenate([state, jnp.square(state)])

    def reward(self, state, action, next_state, rng, params=None):
        return -jnp.sum(jnp.square(action))

    def terminal(self, state, rng, params=None):
        return jnp.bool_(False)


@pytest.fixture(scope="module")
def teacher_run(tmp_path_factory):
    """The directory of a run that trained an agent on the privileged state."""
    run = tmp_path_factory.mktemp("teacher")
    agent = harness.build("ppo", obs_size=PRIVILEGED)
    # Its shipped init acts near zero, which would make a dull target.
    head = agent.state.actor.output_layer.kernel
    head[...] = jax.random.normal(jax.random.PRNGKey(5), head.shape, head.dtype)
    agent.state.obs_stats = agent.state.obs_stats.replace(
        count=jnp.full((1,), 10.0, jnp.float32),
        sum=jnp.full((1, PRIVILEGED), 1.0, jnp.float32),
        sumsq=jnp.full((1, PRIVILEGED), 12.0, jnp.float32),
    )
    _save_run(run, agent)
    return run, agent


def _save_run(run, agent):
    # As a run saves it: its sizes interpolated, not written out.
    config = OmegaConf.load(harness.CONFIGS / "agent" / "ppo.yaml")
    config.actor_config.features = [16, 16]
    (run / ".hydra").mkdir()
    OmegaConf.save({"env": {}, "agent": config}, run / ".hydra" / "config.yaml")
    with ocp.CheckpointManager(run / "checkpoints") as manager:
        manager.save(7, args=ocp.args.StandardSave(agent.checkpoint_payload()))


def _student(name, teacher_run, schedule, **hyperparams):
    """`(agent, rollout, rstate)`, warmed up and with one chunk collected."""
    agent = harness.build(name, **hyperparams)
    agent.set_teacher(load_teacher(teacher_run[0], LOW, HIGH), schedule)
    env = JaxVectorEnv(_PrivilegedEnv(), ENVS, max_episode_steps=5)
    rollout, rstate = build_rollout(env, None, ENVS, jax.random.PRNGKey(0))
    if name != "ppo":
        rstate, _ = rollout.warmup(agent, rstate, harness.WARMUP_ITERS)
    return agent, rollout, _collect(agent, rollout, rstate)


def _collect(agent, rollout, rstate):
    agent.state, noise, rstate, _ = rollout.collect(
        agent.state, getattr(agent, "noise_module", None), rstate,
        agent.freeze_acting_norm(), agent=agent, n_steps=4,
    )
    if noise is not None:
        agent.noise_module = noise
    return rstate


def test_a_restored_teacher_acts_as_its_run_evaluated(teacher_run):
    run, agent = teacher_run
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, PRIVILEGED), jnp.float32)
    np.testing.assert_allclose(
        load_teacher(run, LOW, HIGH)(obs),
        agent.eval_action(obs, agent.state.actor, agent.state.obs_stats),
        rtol=1e-6,
    )


def test_a_teacher_may_have_read_other_columns_than_its_critic(tmp_path):
    agent = harness.build("ppo", obs_size=PRIVILEGED, actor_columns=[[2, OBS]])
    _save_run(tmp_path, agent)
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, PRIVILEGED), jnp.float32)
    np.testing.assert_allclose(
        load_teacher(tmp_path, LOW, HIGH)(obs),
        agent.eval_action(obs, agent.state.actor, agent.state.obs_stats),
        atol=1e-6,
    )


def test_a_teacher_that_does_not_fit_is_refused(teacher_run):
    with pytest.raises(ValueError, match="action_high"):
        load_teacher(teacher_run[0], LOW, 2.0 * HIGH)
    with pytest.raises(ValueError, match="teacher_observation"):
        load_teacher(teacher_run[0], LOW, HIGH)(jnp.zeros((1, OBS), jnp.float32))


@pytest.mark.parametrize("name", AGENTS)
def test_every_agent_learns_from_its_teacher_alone(name, teacher_run):
    """By default the actor closes in on the teacher and nothing else."""
    shipped = OmegaConf.load(harness.CONFIGS / "teacher" / "dagger.yaml")
    agent, rollout, rstate = _student(
        name, teacher_run, instantiate(shipped.rl_weight),
        learning_steps=20, actor_learning_rate=3e-3, target_kl=-1.0,
    )
    frozen = harness.snapshot(agent.state.teacher)
    losses = []
    for i in range(8):
        _, actor_loss, _ = agent.learn(jax.random.PRNGKey(i))
        drained = agent.pop_diagnostics()
        losses.append(drained[f"{name}/imitation_loss"])
        # The whole actor loss, so the agent's own objective is really gone.
        assert float(actor_loss) == pytest.approx(losses[-1], rel=1e-4)
        rstate = _collect(agent, rollout, rstate)
    assert losses[-1] < 0.7 * losses[0], losses
    assert not harness.moved(frozen, agent.state.teacher)


@pytest.mark.parametrize("name", ("ddpg", "d4pg", "ppo"))
def test_a_stored_label_answers_the_observation_beside_it(name, teacher_run):
    """Through warmup, acting and auto-resets, in all three replay layouts."""
    agent, _, _ = _student(name, teacher_run, optax.constant_schedule(0.0))
    stored = agent.state.buffer_state.experience
    # flashbax leaves the slots nothing was added to uninitialized.
    steps = 4 if name == "ppo" else harness.WARMUP_ITERS + 4
    obs = stored.observation[:, :steps]
    np.testing.assert_allclose(
        stored.teacher_action[:, :steps],
        agent.state.teacher(jnp.concatenate([obs, jnp.square(obs)], axis=-1)),
        atol=1e-5,
    )


@pytest.mark.parametrize("name", AGENTS)
def test_at_full_weight_the_teacher_changes_nothing(name, teacher_run):
    """Weight 1 is the agent's own update, whatever the labels say."""
    key = jax.random.PRNGKey(9)
    taught, _, _ = _student(name, teacher_run, optax.constant_schedule(1.0))
    alone = harness.build(name)
    env = JaxVectorEnv(_PrivilegedEnv(), ENVS, max_episode_steps=5)
    rollout, rstate = build_rollout(env, None, ENVS, jax.random.PRNGKey(0))
    if name != "ppo":
        rstate, _ = rollout.warmup(alone, rstate, harness.WARMUP_ITERS)
    _collect(alone, rollout, rstate)
    taught.learn(key)
    alone.learn(key)
    for a, b in zip(harness.snapshot(taught.state.actor),
                    harness.snapshot(alone.state.actor)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


def test_the_weight_follows_env_steps_past_int32(teacher_run):
    agent, _, _ = _student(
        "sac", teacher_run, optax.linear_schedule(0.1, 0.9, 1_000_000_000),
    )
    for steps, weight in ((-1, 0.1), (500_000_000, 0.5), (3_000_000_000, 0.9)):
        agent._last_update_boundary = steps
        agent.learn(jax.random.PRNGKey(0))
        assert float(agent.state.rl_weight) == pytest.approx(weight)


def test_a_students_checkpoint_leaves_its_teacher_out(teacher_run):
    agent, _, _ = _student("sac", teacher_run, optax.constant_schedule(0.0))
    teacher = agent.state.teacher
    payload = agent.checkpoint_payload()
    assert not jax.tree.leaves(payload["trainstate_state"].get("teacher"))
    assert agent.state.teacher is teacher


def test_an_unsquashed_student_past_the_bounds_is_pulled_back():
    actor = StochasticActor(
        OBS, [8], ACT, rngs=nnx.Rngs(0), squash=False, state_dependent_std=False,
    )
    actor.output_layer.bias[...] = jnp.full((ACT,), 3.0, jnp.float32)
    grads = nnx.grad(dagger_loss_fn)(
        actor, jnp.zeros((4, OBS), jnp.float32), jnp.ones((4, ACT), jnp.float32),
    )
    assert np.all(np.asarray(grads.output_layer.bias[...]) > 0.0)


def test_a_multitask_teacher_sees_its_own_widths():
    env = MultiTaskEnv({
        "a": JaxVectorEnv(_PrivilegedEnv(), 2), "b": JaxVectorEnv(_PrivilegedEnv(), 1),
    })
    state, _ = env.reset(jax.random.PRNGKey(0))
    seen = env.teacher_observation(state, jax.random.PRNGKey(1))
    assert state.obs.shape == (3, OBS + 2)
    assert seen.shape == (3, PRIVILEGED + 2)
    np.testing.assert_array_equal(seen[:, PRIVILEGED:], [[1, 0], [1, 0], [0, 1]])
