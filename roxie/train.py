"""Main training entry point for Roxie RL algorithms."""

import os
import sys

# Extract CLI runtime flags before importing JAX.
_device = None
_resume = None
for _arg in list(sys.argv[1:]):
    _bare = _arg.lstrip("+")
    if _bare.startswith("device="):
        _device = _bare.split("=", 1)[1]
        sys.argv.remove(_arg)
    elif _bare.startswith("resume="):
        _resume = _bare.split("=", 1)[1]
        sys.argv.remove(_arg)
if _device:
    os.environ["JAX_PLATFORMS"] = _device


import hydra
import jax
import jax.numpy as jnp
from flax import nnx
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, OmegaConf

from roxie.agents.hyperparams import OffPolicyHyperparams
from roxie.agents.teacher import load_teacher
from roxie.agents.utils import build_agent
from roxie.environment.functional import space_size
from roxie.environment.loader import (
    build_env,
    log_loaded_backend,
    network_columns,
    publish_env_shapes,
    requested_impl,
    resolve_placement,
)
from roxie.utils import hydra_searchpath, logger, precision, system
from roxie.utils.checkpoint import checkpoint_steps, find_checkpoint
from roxie.utils.trainer import Trainer, check_resumed_tasks

hydra_searchpath.register()
sys.path.insert(0, str(hydra_searchpath.REPO_ROOT))


@hydra.main(version_base=None, config_path="configs", config_name="release/bench_td3")
def main(cfg: DictConfig) -> None:
    """Parses environment/agent configuration and runs the training pipeline."""
    print("Agent:", cfg.agent._target_)

    runtime_cfg = cfg.get("runtime") or {}
    # Before `pin_cpu_cores`, so the watcher does not compete for the run's cores.
    system.start_memory_guard(runtime_cfg.get("memory_reserve_gb", None))

    # Reads through a multi-task block, whose backend sits in `task_defaults`.
    impl = requested_impl(cfg.env)
    if impl == "warp":
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")

    device, platform = resolve_placement(cfg)
    if platform and not _device:
        jax.config.update("jax_platforms", str(platform))

    pinned = system.pin_cpu_cores(runtime_cfg.get("cpu_cores", None), _device or platform)
    if pinned:
        print(f"CPU affinity: {pinned} cores ({sorted(os.sched_getaffinity(0))})")

    # Vision keeps autotuning: the encoder ran 72x slower without it (RTX 5080,
    # 2026-11-01), and on warp, where vision renders, it did not hang.
    if not cfg.get("vision"):
        os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

    matmul_dtype = str(runtime_cfg.get("matmul_dtype", "") or "").lower()
    if matmul_dtype in ("bf16", "bfloat16"):
        os.environ["ROXIE_MATMUL_DTYPE"] = "bfloat16"
        if str(device) == "cpu":
            os.environ["XLA_FLAGS"] = (
                os.environ.get("XLA_FLAGS", "") + " " + precision.ONEDNN_BF16_FLAGS
            ).strip()
        print("Matmul dtype: bfloat16 (params/accumulation stay float32)")
    elif matmul_dtype not in ("", "float32", "f32"):
        raise ValueError(f"runtime.matmul_dtype={matmul_dtype!r} is invalid.")

    matmul_precision = runtime_cfg.get("matmul_precision", None)
    if matmul_precision:
        jax.config.update("jax_default_matmul_precision", matmul_precision)
        print(f"Matmul precision: {matmul_precision}")

    print("JAX devices:", jax.devices())
    print("JAX platform:", jax.default_backend())

    env, test_env = build_env(
        cfg.env,
        mode="train",
        num_envs=int(cfg.env.parallel_envs),
        test_episodes=int(cfg.trainer.test_episodes),
    )
    log_loaded_backend(
        env,
        requested_impl=impl,
        device=None if _device else device,
    )

    obs_space, act_space = env.single_observation_space, env.single_action_space
    publish_env_shapes(
        cfg.env, *network_columns(env, cfg.env), space_size(act_space),
        pixel_shape=getattr(env, "pixel_shape", None),
    )

    output_dir = HydraConfig.get().runtime.output_dir

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    backends = logger.default_backends(output_dir)
    wandb_cfg = (cfg.get("logging") or {}).get("wandb") if "logging" in cfg else None
    if wandb_cfg and wandb_cfg.get("enabled", False):
        backends.append(
            logger.WandbBackend(
                project=wandb_cfg.get("project"),
                entity=wandb_cfg.get("entity"),
                name=wandb_cfg.get("name"),
                group=wandb_cfg.get("group"),
                job_type=wandb_cfg.get("job_type"),
                tags=wandb_cfg.get("tags"),
                mode=wandb_cfg.get("mode", "online"),
                relogin=wandb_cfg.get("relogin", True),
                config=cfg_dict,
                dir=output_dir,
            )
        )
    logger.initialize(path=output_dir, backends=backends)

    action_low = jnp.asarray(act_space.low, dtype=jnp.float32)
    action_high = jnp.asarray(act_space.high, dtype=jnp.float32)

    agent_kwargs = dict(
        env_obs_size=space_size(obs_space),
        env_action_size=space_size(act_space),
        action_low=action_low,
        action_high=action_high,
    )
    if "noise" in cfg:
        agent_kwargs["noise_config"] = cfg.noise
    task_counts = getattr(env, "task_counts", None)
    if task_counts is not None:
        agent_kwargs["env_task_counts"] = tuple(task_counts)

    if cfg.get("hindsight", None):
        hyperparams_cls = get_class(cfg.agent._target_).hyperparams_cls
        if not issubclass(hyperparams_cls or object, OffPolicyHyperparams):
            raise ValueError("hindsight relabels a replay: use an off-policy agent.")
        agent_kwargs["hindsight"] = instantiate(cfg.hindsight, _partial_=True)(env)

    agent = build_agent(cfg.agent, **agent_kwargs)
    if cfg.get("teacher", None):
        teacher = load_teacher(
            cfg.teacher.checkpoint, action_low, action_high,
            pixel_shape=getattr(env, "pixel_shape", None),
        )
        agent.set_teacher(teacher, instantiate(cfg.teacher.rl_weight))

    curriculum = None
    if cfg.get("curriculum", None):
        if task_counts is None or not isinstance(agent.hp, OffPolicyHyperparams):
            raise ValueError(
                "a curriculum weights a multi-task env's replay by task, so "
                "it needs a multi-task env and an off-policy agent."
            )
        curriculum = instantiate(cfg.curriculum)

    resume_cfg = cfg.get("resume") or {}
    if isinstance(resume_cfg, str):
        resume_cfg = {"path": resume_cfg}
    resume_path = _resume or resume_cfg.get("path", None)
    resume_metadata = None
    if resume_path:
        checkpoint = find_checkpoint(resume_path)
        resume_metadata = agent.restore(checkpoint)
        check_resumed_tasks(checkpoint, env, resume_metadata)
        if not resume_metadata.get("steps"):
            resume_metadata["steps"] = checkpoint_steps(checkpoint) or 0
        print(
            f"Resuming from {checkpoint} at {int(resume_metadata['steps']):,} "
            f"env steps (target {int(cfg.trainer.steps):,}).",
            flush=True,
        )

    resumed_steps = int((resume_metadata or {}).get("steps") or 0)
    training_rngs = nnx.Rngs(envs=cfg.env.seed + resumed_steps, agent=3)

    trainer = Trainer(
        output_dir=output_dir,
        steps=int(cfg.trainer.steps),
        epoch_steps=int(cfg.trainer.epoch_steps),
        save_steps=int(cfg.trainer.save_steps),
        show_progress=cfg.trainer.show_progress,
        replace_checkpoint=cfg.trainer.replace_checkpoint,
        save_buffer=bool(cfg.trainer.get("save_buffer", False)),
        resume=resume_metadata,
        curriculum=curriculum,
    )
    test_environment = test_env if test_env is not None else env
    try:
        trainer.run(
            agent, env, test_environment, cfg.env.parallel_envs, training_rngs,
        )
    finally:
        logger.close()


if __name__ == "__main__":
    main()