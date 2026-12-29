# Environments

There are exactly two ways to attach an environment to roxie, both shaped like [Gymnasium's `functional_jax_env`](https://gymnasium.farama.org/main/_modules/gymnasium/envs/functional_jax_env/). Nothing downstream — trainer, rollout, agents — knows which backend it is driving.

*Back to the [README](../README.md).*

## The two ways in

Write a [`FuncEnv`](../roxie/environment/functional.py) — anything functional and JAX-traceable, one env at a time, with the state passed explicitly — and [`JaxVectorEnv`](../roxie/environment/vector.py) batches it. `mujoco_playground` is the one family roxie ships, wrapped in this shape; an env from another repo attaches the same way.

## Writing a `FuncEnv`

Stateless: state goes in, state comes out, nothing accumulates on `self`. That is what lets the driver `vmap` the env across a thousand worlds, `jit` a whole step, and `scan` an entire warmup rollout into one dispatch.

```python
class MyEnv(FuncEnv):
    observation_space = functional.unbounded_box(24)
    action_space = functional.box(-1.0, 1.0, shape=(6,))

    def initial(self, rng, params=None) -> State: ...
    def transition(self, state, action, rng, params=None) -> State: ...
    def observation(self, state, rng, params=None) -> Array: ...
    def reward(self, state, action, next_state, rng, params=None) -> Array: ...
    def terminal(self, state, rng, params=None) -> Array: ...
    def truncal(self, state, rng, params=None) -> Array:      # optional
    def teacher_observation(self, state, rng, params=None) -> Array:  # optional
    def transition_info(self, state, action, next_state, params=None) -> dict:
```

**`terminal` is failure only.** An episode that ends without the outcome being bad — a time limit, a reference trajectory running out — is a *truncation*, and every value-based agent treats the two differently: a termination zeroes the Bellman bootstrap, a truncation keeps it. Put the env's own non-failure cutoff in `truncal` and let the driver combine them ([exact rule](backends.md#truncation-is-not-termination)).

**`params` is for values that change between calls but must stay traced.** Being an argument rather than a closure constant, refreshing it does not recompile. An env that wants to *adapt* its own `params` while training runs implements three optional hooks:

```python
    def init_params(self) -> params                                # once, at startup
    def observe_params(self, params, info, terminated) -> params   # per step, inside the jit
    def epoch_refresh(self, params) -> (params, invalidated)       # per epoch, on the host
```

The driver only carries the value: it takes one from `init_params`, passes it to every call, threads it through `observe_params` inside the jitted step, and refreshes it at the epoch boundary — then rebuilds the auto-reset pool from the refreshed value. `observe_params` is handed the batched `transition_info` dict and `terminated` (failure only, done *minus* truncation). `epoch_refresh` is the one call outside a trace, so it may mutate the env; if that leaves in-progress episodes referring to something that no longer exists, it returns `invalidated=True` and the driver resets the live envs. All three default to no-ops. A batched pool ([below](#bringing-an-already-batched-env)) has no `params` to thread and instead owns its state outright, exposing a single `epoch_refresh()`.

**`teacher_observation` is what a teacher sees**, for a run that [learns from one](training.md#from-a-teacher). It must return the `observation` of the env the teacher trained in, so a student env is usually the teacher's env with the old `observation` renamed and a narrower one in its place. It takes the same arguments and defaults to `observation`. Actions must mean the same in both envs.

**The actor and the critic can read different parts of the observation.** Name the parts of the flat vector, in order, and say who reads which:

```python
observation_parts = {"noisy": 29, "clean": 29, "physics": 4}   # widths, adding up to observation_space
actor_reads = ("noisy",)
critic_reads = ("clean", "physics")
```

An env that sets none of these has one part, `state`, which both read. The vector stays whole in the replay and the normalizer, and each network takes its own columns out of it, so a part both read is stored once. `env.actor_reads` and `env.critic_reads` override the env's choice for a run, e.g. `'+env.critic_reads=[noisy]'` to see what the clean readings are worth to the critic.

**Per-step metrics ride in `transition_info` under `"metrics"`.** The trainer means them over an epoch and logs them as `train/<key>`.

### Adapting a monolithic-step env

Playground tasks compute physics, observation, reward and termination in a single `step` call, so the accessors cannot recompute them independently without paying for the physics twice. [`PlaygroundFuncEnv`](../roxie/environment/loader.py) splits `FuncEnv`'s methods into the two that *make physics happen* (`initial`, `transition`), which call the wrapped env's `reset` and `step`, and the accessors that *answer questions about a state* by reading the field off an `mjx_env.State`. The robot tasks return a dict, whose entries become the observation's [parts](#writing-a-funcenv): the actor reads `state`, and the critic `privileged_state` alone, as in playground's own configs, since it repeats `state`.

### Physics that changes between episodes

Any Playground task can draw new physics for every training episode, on every backend:

```bash
uv run python roxie/train.py --config-name release/bench_sac 'env.randomize={mass: [0.8, 1.2], friction: [0.7, 1.3], strength: [0.8, 1.2]}'
```

| `env.randomize` | A factor of | Drawn |
|---|---|---|
| `mass` | a body's mass and inertia | one per body |
| `friction` | the friction of every contact | one per world |
| `strength` | the force of every actuator, and its limits | one per world |

Factors are uniform in the range given, and whatever is left out stays as the task has it. They are data in the env state ([`PhysicsRandomization`](../roxie/environment/randomization.py)), so nothing recompiles.

- **Only the critic sees them**, as a [part](#writing-a-funcenv) called `physics`, so the policy has to do well with all of them. `+env.critic_reads=[state]` takes them from the critic too.
- **Evaluation and playback keep the task's own physics**, from the same starts as a run without `randomize`, so scores compare.
- **An epoch reuses its draws.** New episodes come from the auto-reset pool, which holds one start per training world, physics included, and is rebuilt every epoch.
- **MJX and Warp keep the constants MuJoCo derives from mass** (`body_invweight0` and the like) at the nominal model's, as Playground's own randomizers do. `impl: batch` recomputes them.

Playground's own randomizers are not used: they exist for some robots only, and give each world one draw for the whole run.

## Bringing an already-batched env

```python
reset(key, params=None, num_envs=None)          -> (VecState, Timestep)
step(state, action, key, reset_pool, params)    -> (VecState, Timestep)
teacher_observation(state, key, params=None)    -> Array   # only to learn from a teacher
```

`Timestep` is Gymnasium's `(obs, reward, terminated, truncated, info)` and unpacks as such. It holds the **pre-auto-reset** values — the true next observation, which is what the replay buffer must store — while the returned `VecState.obs` is the **post-auto-reset** observation the next action is selected from. Conflating the two stores the reset observation as the terminal transition's `next_obs`.

The state is threaded through the call rather than kept on the driver, which is the one substantive difference from Gymnasium's `FunctionalJaxVectorEnv` and the reason roxie does not use it. Upstream is unusable here for three independent reasons:

1. `step` branches on `if jnp.any(self.prev_done):` — a device-to-host sync every step.
2. It resets with `self.state.at[to_reset].set(...)`, which assumes the state is a single array. Roxie's states are pytrees (`mjx.Data`); `.at[]` does not exist on a pytree.
3. Keeping the state on `self` makes a `lax.scan` warmup impossible.

Auto-reset is a gather from a pre-built pool rather than Gymnasium's `AutoresetMode.NEXT_STEP` ([why](backends.md#auto-reset)).

## Builders

A builder turns the `env:` block into an `EnvBundle` of two ready-to-drive vector envs — one for training, one for evaluation. **The env yaml is the builder call**, exactly as an agent yaml is a constructor call: `env._target_` names the builder and every other key is one of its keywords, so the core loops never name a task:

```python
def build_my_env(
    task: str,                      # whatever this builder's yaml declares
    *,
    mode: str = "train",            # injected: "train" | "play"
    num_envs: int = 1,              # injected: env.parallel_envs
    test_episodes: int = 1,         # injected: trainer.test_episodes
    max_episode_steps: int | None = None,
) -> EnvBundle:
```

The three injected arguments are supplied by [`loader.build_env`](../roxie/environment/loader.py), not by the yaml, and override any same-named key in it. `num_envs`/`test_episodes` are trainer quantities — the same env definition is driven at `env.parallel_envs` worlds for training and at `trainer.test_episodes` for evaluation, and injecting them stops the eval pool from drifting out of step with the eval loop. `mode` lets a builder apply playback-specific tweaks.

Everything else under `env:` is a keyword argument, so a stale key fails at launch. The exceptions are `loader.TRAINER_ENV_KEYS` — `parallel_envs`, `test_episodes`, `viewer`, `player`, `actor_reads` and `critic_reads`, and the `actor_columns`/`critic_columns`/`obs_size`/`critic_obs_size`/`action_size`/`obs_action_size`/`pixel_shape` that `publish_env_shapes` writes back into the block for the agent yaml to interpolate — which roxie consumes itself and strips before instantiating. Which hardware the physics runs on is `runtime.device`, applied long before a builder exists ([backends.md](backends.md#where-the-run-runs)). [`tests/test_env_configs.py`](../tests/test_env_configs.py) pins a config against its builder's signature in both directions.

The shipped builder is `build_playground_env` in [`roxie/environment/loader.py`](../roxie/environment/loader.py), with a config-group file in [`roxie/configs/env/`](../roxie/configs/env/) — a complete `env:` block an experiment pulls in and overrides:

```yaml
defaults:
  - /agent: sac
  - /env: playground
  - _self_

env:
  env_name: CheetahRun
  impl: warp
```

Observations must be flat arrays. The 16 registered tasks whose observation is a dictionary, such as `Go1JoystickFlatTerrain` and `LeapCubeReorient`, do not load.

## Several tasks at once

[`roxie/environment/multitask.py`](../roxie/environment/multitask.py) trains one policy on several tasks by composing their envs into one batch. Each task is an ordinary env block, built by its own builder, with its own physics, observation and reward. Nothing is shared between tasks or detected about them; they only have to agree on an action space. `build_multitask_env` is the builder and [`roxie/configs/env/multitask.yaml`](../roxie/configs/env/multitask.yaml) its group file:

```yaml
env:
  task_defaults:                     # what every task shares; the group file
    impl: warp                       # sets the builder, build_playground_env
  tasks:
    stand: {env_name: HumanoidStand}
    run: {env_name: HumanoidRun}
  weights: {stand: 1, run: 3}        # each task's share of `parallel_envs`
```

The rollout, the agents and the replay see one env:

- **Worlds.** Each task gets a fixed, contiguous block of worlds, in one-hot order, sized by `weights` at launch. A world never changes task: its physics belongs to its task's env, and moving it would mean recompiling.
- **Observations.** Each task's own, every [part](#writing-a-funcenv) zero-padded to the widest task's, then the task's one-hot, a part called `task` that both networks read. The padding is the observation mask: the agent keeps its statistics per task, so a column a task does not fill only ever accumulates zeros and normalizes to exactly zero ([agents.md](agents.md#observation-normalization)).
- **Rewards and done flags.** Each task's own, untouched.
- **Eval.** Every task gets `trainer.test_episodes` worlds of its own, whatever the weights.

`MultiTaskEnv` steps the task envs side by side inside the trace, threading each task's own `params` through its own hooks. Every task must run on the same backend: tasks that load different `impl`s are refused.

The weights fix what the worlds *collect*. What the learner *trains on* is the replay's to steer, through a curriculum ([training.md](training.md#several-tasks)).

## Goals

An env whose policy pursues a goal declares it as a [`GoalSpec`](../roxie/environment/functional.py), set as `goal` on the `FuncEnv` or on the playground env it wraps:

```python
goal = GoalSpec(
    achieved=(4, 5),   # observation columns: the goal this state satisfies
    desired=(6, 7),    # observation columns: the goal being pursued
    reward=lambda achieved, desired: ...,   # the env's own reward, for the state a step lands on
)
```

[Hindsight replay](training.md#hindsight-replay) rewrites the `desired` columns and the reward, and nothing else. So no other column may depend on the goal (a finger-to-target vector does), the reward may depend on nothing but the two goals, and reaching the goal must not end the episode. Goals also need to vary between episodes: observation normalization scales the `desired` columns by the spread of the goals the env sets, and clips a hindsight goal far outside it.

In a multi-task env each task declares its own goal, with its own columns, size and reward, or none.

[`examples/hindsight/reacher.py`](../examples/hindsight/reacher.py) turns playground's reacher into such an env.

## Spaces

Envs declare `gymnasium.spaces.Box` observation and action spaces; drivers expose them as `single_observation_space` / `single_action_space`. `train.py` derives `env_obs_size`, `env_action_size`, `action_low` and `action_high` from them — the four arguments it injects into every agent constructor ([configuration.md](configuration.md)). For a MuJoCo env the action bounds come from `mj_model.actuator_ctrlrange`.

## Tests

[`tests/test_env_protocol.py`](../tests/test_env_protocol.py) pins the interface against a toy `FuncEnv`: the termination/truncation three-way split, the pre-versus-post-auto-reset observation, that `params` stays traced, and that a whole step is jittable and scannable.
