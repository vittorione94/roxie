# Running trainings

Launching a run, resuming one, and watching a checkpoint.

*Back to the [README](../README.md).*

## Train

Every run is a self-contained experiment YAML under [`experiments/`](../experiments/). The folder is part of the config name:

```bash
uv run python roxie/train.py --config-name release/bench_sac                          # HumanoidWalk
uv run python roxie/train.py --config-name release/bench_sac release.task=HumanoidRun  # or HumanoidStand
```

Move a run between devices by switching its `backend` group; the physics and the learner move together and nothing else changes:

```bash
uv run python roxie/train.py --config-name release/bench_sac release/backend@backend=warp_gpu  # GPU
uv run python roxie/train.py --config-name release/bench_sac release/backend@backend=mjx_cpu
```

The group lives in a subdirectory of the search path, so it needs the full `<dir>/backend@backend=` form; a bare `backend=` is rejected by Hydra's struct check.

Any key can be overridden from the command line:

```bash
uv run python roxie/train.py --config-name release/bench_sac \
    env.parallel_envs=400 trainer.save_steps=100_000
```

The env is a config group like the agent — [`roxie/configs/env/`](../roxie/configs/env/) holds one complete `env:` block per builder ([configuration.md](configuration.md)), pulled into a launchable's `defaults:` as `- /env: playground`. The benchmark launchables do **not** use it: their env block comes from the `backend` group. Change their task with `release.task=` and anything else with a key override (`env.impl=warp`, or `+env.max_episode_steps=500` for a key the block does not set).

`device=cpu` (or `device=gpu`) is a special override, parsed out of `sys.argv` before JAX is imported and hidden from Hydra, forcing the JAX platform for the whole process regardless of the config (and suppressing the banner's device checks, since it *is* the deliberate override). The configs express the same thing durably as `runtime.device` — see [Where the run runs](backends.md#where-the-run-runs) and [Ordering gotchas](backends.md#ordering-gotchas-env-vars-vs-jaxconfig).

Each run writes to its Hydra output dir: resolved config under `.hydra/`, epoch metrics to console + CSV, checkpoints under `checkpoints/`, and optionally Weights & Biases (`logging.wandb.enabled: true`).

## Several tasks

A multi-task launchable names its tasks in an env block ([environments.md](environments.md#several-tasks-at-once)). 

[`experiments/release/bench/multitask.yaml`](../experiments/release/bench/multitask.yaml) swapped in for a bench launchable's single task trains one policy for mujoco_playground's humanoid stand, walk and run, on Warp:

```bash
uv run --group cuda python roxie/train.py --config-name release/bench_sac \
    release/bench@bench=multitask '~release/backend@backend'
uv run --group cuda python roxie/train.py --config-name release/bench_sac \
    release/bench@bench=multitask '~release/backend@backend' curriculum=learning_progress
```

The env block's `weights` fix each task's share of the worlds for the run. A **curriculum** steers what the learner samples from them instead: it sets the replay's task weights before the first learning pass, then at every epoch boundary reads each task's training score and sets them for the passes that follow. [`roxie/configs/curriculum/`](../roxie/configs/curriculum/) holds `learning_progress`, which favours the tasks whose score is moving, and `weighted`, which pins fixed weights. A curriculum needs a multi-task env and an off-policy agent; `train.py` refuses anything else at launch.

Each task logs under its own name:

| Key | What |
|---|---|
| `train/task/<name>/score` | mean return of the task's episodes that finished this epoch; absent when none did |
| `train/task/<name>/reward` | mean per-step reward over the task's worlds |
| `train/task/<name>/weight` | the replay weight the curriculum chose for the next epoch |
| `test/task/<name>/score` | the task's eval return, over its own eval worlds |

A resume restarts the curriculum's averages. It has to keep the run's tasks, in the same order and at the same observation widths, or it is refused: equal-width tasks in another order would each get another task's one-hot. Splitting the worlds differently between them is allowed, but leaves a saved replay out, since its rows would belong to other tasks; warmup refills it.

`play.py` loads every task of a multi-task run and starts on `--task-id`, or on the first without it; the up and down arrows switch to the previous or next task under the same policy, reopening the window on that task's model. `scripts/render_gif.py` renders the one task `--task-id` names. Either way the world runs that task's own env, and the policy gets its observation padded to the trained width with the task's one-hot appended; the checkpoint records each task's width, so a replay env that disagrees is refused rather than misread:

```bash
uv run python roxie/play.py --checkpoint-path outputs/<run>/checkpoints/500000
```

A replay always runs its physics in C MuJoCo, whatever the run trained on. A run keeps `mujoco_playground`'s task code for its reset, observations and reward, with only the physics calls leaving for C.

## From a teacher

Any learning agent can be the student of a finished run, whatever agent trained that one:

```bash
uv run python roxie/train.py --config-name <launchable> +teacher=dagger teacher.checkpoint=outputs/<teacher run>
```

This is DAgger: the student's own policy acts, the frozen teacher labels every state it visits, and the student's actor minimizes `w * L_RL + (1 - w) * L_DAgger`, where `L_DAgger` is the mean squared error to the teacher's action in the actor's `[-1, 1]` units. The critic trains as it always does. A launchable in a subdirectory lists `- /teacher: dagger` in its `defaults:` instead of taking `+teacher=dagger`.

`teacher.rl_weight` is `w` as a schedule over env steps. The default, a constant 0, replaces the agent's actor loss, so the student only imitates. Raising it lets the student learn from the reward too, which it needs to do better than its teacher, or when it cannot see enough to copy it. A common choice is to imitate first and hand over to the reward gradually, as [PRISM](https://arxiv.org/abs/2609.38172) does:

```yaml
teacher:
  rl_weight:
    init_value: 0.1
    end_value: 0.9
    transition_steps: 50_000_000  # env steps, summed over all envs
```

Equal `init_value` and `end_value` give a fixed mix.

- **What each side sees.** The student gets the env's `observation` and the teacher its `teacher_observation` ([environments.md](environments.md#writing-a-funcenv)). The teacher's action bounds must be the env's. A mismatch in either is refused.
- **`train/<agent>/imitation_loss`** is the distance left to the teacher. `train/loss/actor` is the blend.
- **PPO's gradient grows as its policy's std shrinks**, and the imitation gradient does not, so with a small `init_std` even a low `w` can drown imitation out. If `imitation_loss` stops falling, raise `init_std` or lower `w`.
- **Set `agent.hyperparams.target_kl: null` on PPO**, or its early stop reads imitation as a policy moving too fast. Imitation does not train the std, so choose `init_std` and `entropy_coef` for how much the student should explore.
- **Not together with [hindsight replay](#hindsight-replay)**, which rewrites the goal a stored label was given for. Asking for both is refused.
- **A student's checkpoint does not hold its teacher.** Playing it needs only the checkpoint; resuming it needs the teacher's run too.

## Hindsight replay

[Hindsight Experience Replay](https://arxiv.org/abs/1707.01495) teaches from failed episodes by replaying them as if a goal they did reach had been the one intended. It needs an env that declares its [goals](environments.md#goals) and an off-policy agent; `train.py` refuses anything else at launch.

```bash
uv run python roxie/train.py --config-name hindsight/reacher_ddpg
uv run python roxie/train.py --config-name hindsight/reacher_ddpg '~hindsight'   # without it
```

[`roxie/configs/hindsight/her.yaml`](../roxie/configs/hindsight/her.yaml) has two knobs. `goals_per_transition` is the paper's `k`: of every `k + 1` transitions drawn, `k` get a hindsight goal on average. `strategy` picks it: `future` from what the episode achieved from that step on, `final` from its last step.

The paper stores a copy of each transition per goal. Here the replay keeps one, and [`HindsightGoals`](../roxie/utils/hindsight.py) relabels at draw time. It builds on the multi-task replay: a row is one world's stream and holds one task, so the row gives the goal's columns and reward, and the slots after a step are its future. Task weights and curricula work unchanged, and tasks without a goal are replayed as collected.

## Resume

```bash
uv run python roxie/train.py --config-name release/bench_td3 resume=outputs/<run>
```

`resume=` takes the run directory, its `checkpoints/` dir, or one `<N>` step dir; given a directory it picks the **highest** step. Like `device=`, it is parsed out of `sys.argv` before Hydra and is not a config key (a run that wants it recorded can set `resume.path` in its yaml).

The agent is built from the **config**, and only its numbers come from the checkpoint — so a resume may legitimately raise `trainer.steps` or retune a knob, unlike `play.py`, which rebuilds the agent from the checkpoint's own hyperparameters. What comes back: the networks and their targets, the optimizer moments, the observation-normalization statistics, each agent's own extra state (`Agent._checkpoint_modules`), and the trainer's progress. `trainer.steps` is a **total**, so the resumed leg runs until the whole budget is spent and the logged x-axis continues the same curve.

The replay buffer is the one thing not saved by default — it dominates a checkpoint's size and its host RAM while writing. Without it a resumed off-policy run replays its warmup to refill the buffer before learning again; with `trainer.save_buffer: true` the checkpoint carries it and the resume is exact:

```bash
uv run python roxie/train.py --config-name release/bench_td3 trainer.save_buffer=true
```

Resume into a *different* run dir than the dead leg: the CSV backend opens `log.csv` with `"w"` on its first row, so resuming in place truncates the curve the first leg wrote.

## Play

```bash
uv run python roxie/play.py --checkpoint-path outputs/<run>/checkpoints/500000
```

Playback drives a single world into an interactive window, always with C MuJoCo on the CPU, even for a Warp-trained checkpoint — see [Determinism](backends.md#determinism-and-reproducibility). Trailing `key=value` args override the saved run config.

The window is `mujoco.viewer.launch_passive`, so the camera, picking, pushing and panels are MuJoCo's own `simulate`. The camera follows the root body until `esc` frees it; `play.py` prints the keyboard and mouse controls it adds when it starts. On macOS it re-executes itself under mujoco's `mjpython`, which the passive viewer needs.

`--vision`, for a run whose policy reads pixels, opens a second window showing the image at the front of each observation — colour and depth side by side, before the agent's observation normalization — and has the viewer draw every camera, with a frustum for any camera that declares a `resolution`. [`examples/vision/humanoid_rgbd.py`](../examples/vision/humanoid_rgbd.py) declares its camera's, out to `depth_scale`, the range the depth channel covers.

Both entry points restore the checkpoint through `roxie.utils.playback`, which reads the run's saved Hydra config and rewrites it onto the C physics above. C and the engine a run trained on are not numerically identical, so a replay's score can differ a little from the run's own eval. A run with a `vision` group or `env.vision: true` is the exception: its policy reads images only warp's CUDA renderer draws, so it replays on warp and the GPU where it trained (`uv run --group cuda`).

### Rendering without a display

The viewer needs a screen. To get frames instead — for a README, or over ssh:

```bash
uv run python scripts/render_gif.py \
    --checkpoint-path outputs/<run>/checkpoints/500000 \
    --output images/humanoid-walk.gif --seconds 6 --skip 1
```

It rolls the policy, keeps `(qpos, qvel)` per step, and replays them through an offscreen MuJoCo renderer on EGL. `--camera` picks one of the model's own cameras; left empty it tracks the root body, which `--distance`, `--azimuth` and `--elevation` then frame. `--episodes` rolls several and renders the best-scoring one, which is only worth raising for a task whose reset randomizes — most of the dm_control humanoid tasks start from a fixed pose, so with a deterministic actor every episode retraces the first.
