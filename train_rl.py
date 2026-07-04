import argparse
import time
import os
import jax
import jax.numpy as jnp
import flax
from generals_env.rl_trainer import GeneralsPPOTrainer
from generals_env.distributed import make_topology_plan
from generals_env.checkpointing import CheckpointManager

def save_params(params, path):
    """
    Serializes Flax model parameters to a file.
    """
    bytes_data = flax.serialization.to_bytes(params)
    with open(path, "wb") as f:
        f.write(bytes_data)
    print(f"Saved parameters to {path}")

def main():
    parser = argparse.ArgumentParser(description="JAX-native EfficientZero trainer for Generals.io")
    parser.add_argument("--height", type=int, default=18, help="Grid height")
    parser.add_argument("--width", type=int, default=18, help="Grid width")
    parser.add_argument("--mountains", type=int, default=28, help="Number of mountains")
    parser.add_argument("--cities", type=int, default=12, help="Number of neutral cities")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--steps_per_rollout", type=int, default=128, help="EfficientZero trajectory length")
    parser.add_argument("--steps", type=int, default=1000, help="Total training steps")
    parser.add_argument("--learning_rate", type=float, default=2.5e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=256, help="SGD batch size")
    parser.add_argument("--ent_coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--save_interval", type=int, default=100, help="Interval (steps) to save parameters")
    parser.add_argument("--save_path", type=str, default="checkpoints/generals_ppo.params", help="Path to save weights")
    parser.add_argument("--reward_shaping_coef", type=float, default=1e-5, help="Weight for defensive reward shaping")
    parser.add_argument("--offensive_shaping_coef", type=float, default=5e-5, help="Weight for offensive reward shaping")
    parser.add_argument("--devices", type=int, default=0, help="Accelerators to use (0 = all local devices)")
    parser.add_argument("--attention", choices=("axial", "global", "none"), default="axial", help="Policy spatial mixer")
    parser.add_argument("--trunk", choices=("residual", "separable", "legacy"), default="residual", help="Convolutional policy trunk")
    parser.add_argument("--features", type=int, default=48, help="Policy trunk channel count")
    parser.add_argument("--ppo_epochs", type=int, default=3, help="Optimization passes over each trajectory (legacy flag name)")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32", help="Neural-network compute precision")
    parser.add_argument("--num_simulations", "--num_particles", dest="num_simulations", type=int, default=32, help="Latent PUCT simulations per decision")
    parser.add_argument("--depth", type=int, default=4, help="Latent model search depth")
    parser.add_argument("--num_candidates", type=int, default=16, help="Full-action candidates retained per search root")
    parser.add_argument("--num_chance_codes", type=int, default=8, help="Discrete stochastic outcome codes")
    parser.add_argument("--search_mode", choices=("standard", "hybrid"), default="standard", help="Vectorized sampled or action/chance beam search")
    parser.add_argument("--beam_width", type=int, default=4, help="Retained paths per hybrid rollout")
    parser.add_argument("--action_branches", type=int, default=2, help="Policy actions expanded per hybrid beam state")
    parser.add_argument("--chance_branches", type=int, default=2, help="Chance outcomes expanded per hybrid action")
    parser.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=False, help="Initialize a multi-host JAX job (Cloud TPU auto-detection by default)")
    parser.add_argument("--coordinator_address", type=str, default=None, help="Manual JAX coordinator host:port")
    parser.add_argument("--num_processes", type=int, default=None, help="Manual distributed process count")
    parser.add_argument("--process_id", type=int, default=None, help="Manual zero-based distributed process id")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/train_state", help="Directory for full resumable checkpoints")
    parser.add_argument("--checkpoint_keep", type=int, default=3, help="Number of full checkpoints to retain")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume the latest compatible full checkpoint")
    
    args = parser.parse_args()

    manual_distributed = (
        args.coordinator_address, args.num_processes, args.process_id
    )
    if any(value is not None for value in manual_distributed):
        if not all(value is not None for value in manual_distributed):
            parser.error(
                "--coordinator_address, --num_processes, and --process_id "
                "must be supplied together"
            )
        args.distributed = True
    if args.distributed:
        distributed_kwargs = {}
        if args.coordinator_address is not None:
            distributed_kwargs = {
                "coordinator_address": args.coordinator_address,
                "num_processes": args.num_processes,
                "process_id": args.process_id,
            }
        jax.distributed.initialize(**distributed_kwargs)

    process_count = jax.process_count()
    process_index = jax.process_index()
    is_coordinator = process_index == 0
    available_devices = jax.local_devices()
    try:
        topology = make_topology_plan(
            args.num_envs, process_count, process_index,
            len(available_devices), args.devices,
        )
    except ValueError as exc:
        parser.error(str(exc))
    devices = available_devices[:topology.local_device_count]
    
    # Ensure directory exists
    save_dir = os.path.dirname(args.save_path)
    if save_dir and is_coordinator:
        os.makedirs(save_dir, exist_ok=True)
        
    if is_coordinator:
        print("=" * 60)
        print("INITIALIZING JAX-NATIVE GENERALS.IO TRAINER")
        print("=" * 60)
        print(f"Grid Size: {args.height}x{args.width}")
        print(f"Global Parallel Envs: {args.num_envs}")
        print(f"Rollout Length: {args.steps_per_rollout}")
        print(f"Total Steps: {args.steps}")
        print(
            f"Topology: {topology.process_count} process(es), "
            f"{topology.local_device_count} local / "
            f"{topology.global_device_count} global device(s)"
        )
        print("-" * 60)

    # Initialize trainer
    trainer = GeneralsPPOTrainer(
        height=args.height,
        width=args.width,
        num_mountains=args.mountains,
        num_cities=args.cities,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        num_envs=topology.envs_per_device,
        steps_per_rollout=args.steps_per_rollout,
        batch_size=args.batch_size,
        reward_shaping_coef=args.reward_shaping_coef,
        offensive_shaping_coef=args.offensive_shaping_coef,
        axis_name="devices" if topology.use_pmap else None,
        attention=args.attention,
        trunk=args.trunk,
        features=args.features,
        ppo_epochs=args.ppo_epochs,
        precision=args.precision,
        num_particles=args.num_simulations,
        depth=args.depth,
        num_candidates=args.num_candidates,
        num_chance_codes=args.num_chance_codes,
        search_mode=args.search_mode,
        beam_width=args.beam_width,
        action_branches=args.action_branches,
        chance_branches=args.chance_branches,
    )

    # Initialize RNG keys
    rng_key = jax.random.fold_in(
        jax.random.PRNGKey(42), topology.process_index
    )
    init_key, env_key, loop_key = jax.random.split(rng_key, 3)

    # 1. Initialize TrainState
    if is_coordinator:
        print("Initializing neural network parameters...")
    # Parameters must start identically on every process; environment and loop
    # randomness remain process-specific.
    train_state = trainer.init_train_state(jax.random.PRNGKey(0))

    # 2. Initialize Vectorized Environments
    if is_coordinator:
        print("Initializing environment states...")
    vmap_reset = jax.vmap(trainer.env.reset)
    reset_keys = jax.random.split(env_key, topology.local_num_envs)
    
    from generals_env.belief_tracker import BeliefTracker, BeliefState
    tracker = BeliefTracker(args.height, args.width)
    init_b = tracker.init_belief()
    
    # Initialize carry states and belief stack
    carry_states = jnp.zeros((topology.local_num_envs, 2, args.height, args.width, args.features))
    beliefs = BeliefState(
        enemy_general_prob=jnp.broadcast_to(init_b.enemy_general_prob, (topology.local_num_envs, 2, args.height, args.width)),
        neutral_city_prob=jnp.broadcast_to(init_b.neutral_city_prob, (topology.local_num_envs, 2, args.height, args.width)),
        enemy_troop_estimate=jnp.broadcast_to(init_b.enemy_troop_estimate, (topology.local_num_envs, 2, args.height, args.width))
    )
    
    if topology.use_pmap:
        train_state = jax.device_put_replicated(train_state, devices)
        reset_keys = reset_keys.reshape(
            topology.local_device_count, topology.envs_per_device, 2
        )
        reset_map = (
            jax.pmap(vmap_reset)
            if topology.process_count > 1
            else jax.pmap(vmap_reset, devices=devices)
        )
        env_states, env_obses = reset_map(reset_keys)
        
        # Reshape for devices
        carry_states = carry_states.reshape(topology.local_device_count, topology.envs_per_device, 2, args.height, args.width, args.features)
        beliefs = BeliefState(
            enemy_general_prob=beliefs.enemy_general_prob.reshape(topology.local_device_count, topology.envs_per_device, 2, args.height, args.width),
            neutral_city_prob=beliefs.neutral_city_prob.reshape(topology.local_device_count, topology.envs_per_device, 2, args.height, args.width),
            enemy_troop_estimate=beliefs.enemy_troop_estimate.reshape(topology.local_device_count, topology.envs_per_device, 2, args.height, args.width)
        )
    else:
        env_states, env_obses = vmap_reset(reset_keys)

    checkpoint_config = {
        "height": args.height,
        "width": args.width,
        "features": args.features,
        "attention": args.attention,
        "precision": args.precision,
        "num_chance_codes": args.num_chance_codes,
        "num_candidates": args.num_candidates,
        "depth": args.depth,
        "search_mode": args.search_mode,
        "steps_per_rollout": args.steps_per_rollout,
        "global_num_envs": args.num_envs,
        "process_count": topology.process_count,
        "local_device_count": topology.local_device_count,
    }
    checkpoint_root = args.checkpoint_dir
    if topology.process_count > 1:
        checkpoint_root = os.path.join(
            checkpoint_root, f"process_{topology.process_index:04d}"
        )
    checkpoint_manager = CheckpointManager(
        checkpoint_root, keep=args.checkpoint_keep
    )
    outer_step = 0
    runtime_template = {
        "env_states": env_states,
        "env_obses": env_obses,
        "carry_states": carry_states,
        "beliefs": beliefs,
        "loop_key": loop_key,
    }
    if args.resume:
        restored = checkpoint_manager.restore_latest(
            train_state, runtime_template, checkpoint_config
        )
        if restored is not None:
            train_state = restored["train_state"]
            runtime = restored["runtime_state"]
            env_states = runtime["env_states"]
            env_obses = runtime["env_obses"]
            carry_states = runtime["carry_states"]
            beliefs = runtime["beliefs"]
            loop_key = runtime["loop_key"]
            outer_step = restored["step"]
            if is_coordinator:
                print(f"Resumed full checkpoint at step {outer_step}")
    
    # Warmup / Compile train_step
    if is_coordinator:
        print("Compiling train_step to XLA JIT (this takes a few seconds)...")
    t_start = time.time()
    
    # We define a JIT compiled train_step function
    if topology.use_pmap:
        pmap_kwargs = dict(
            axis_name="devices", donate_argnums=(0, 1, 2, 3, 4)
        )
        if topology.process_count == 1:
            pmap_kwargs["devices"] = devices
        jitted_train_step = jax.pmap(trainer.train_step, **pmap_kwargs)
    else:
        jitted_train_step = jax.jit(trainer.train_step, donate_argnums=(0, 1, 2, 3, 4))
    
    # Execute a single training step to force XLA compilation
    step_key, loop_key = jax.random.split(loop_key)
    if topology.use_pmap:
        step_key = jax.random.split(step_key, topology.local_device_count)
    # Compile without consuming experience or applying a hidden optimizer step.
    jitted_train_step = jitted_train_step.lower(
        train_state, env_states, env_obses, carry_states, beliefs, step_key
    ).compile()
    t_compile = time.time() - t_start
    if is_coordinator:
        print(f"JIT Compilation completed in: {t_compile:.4f} seconds.")
        print("-" * 60)

    # 3. Main training loop
    if is_coordinator:
        print("Starting training rollouts...")
    t_loop_start = time.time()
    
    from generals_env.league import LeagueManager
    league = LeagueManager() if is_coordinator else None
    
    log_start = time.time()
    log_step = 0
    for step in range(outer_step + 1, args.steps + 1):
        step_key, loop_key = jax.random.split(loop_key)
        if topology.use_pmap:
            step_key = jax.random.split(step_key, topology.local_device_count)
        train_state, env_states, env_obses, carry_states, beliefs, loss, mean_reward, metrics = jitted_train_step(
            train_state, env_states, env_obses, carry_states, beliefs, step_key
        )

        # Log status
        if is_coordinator and (step == 1 or step % 10 == 0):
            jax.block_until_ready((loss, mean_reward, metrics))
            elapsed = time.time() - log_start
            completed = step - log_step
            sps = completed * args.num_envs * args.steps_per_rollout / elapsed
            shown_loss = loss[0] if topology.use_pmap else loss
            shown_reward = mean_reward[0] if topology.use_pmap else mean_reward
            shown_metrics = jax.tree_util.tree_map(
                lambda value: value[0] if topology.use_pmap else value,
                metrics,
            )
            metric_dict = {
                name: round(float(value), 6)
                for name, value in shown_metrics._asdict().items()
            }
            print(
                f"Step {step:4d}/{args.steps} | "
                f"Loss: {float(shown_loss):8.4f} | "
                f"Mean Reward: {float(shown_reward):7.4f} | "
                f"Env SPS: {sps:6.1f}"
            )
            league.log_training_step(
                step, shown_loss, shown_loss, shown_loss,
                shown_reward, shown_reward, shown_reward,
                metrics={"MainAgent": metric_dict},
            )
            log_start, log_step = time.time(), step
            
        # Save checkpoints
        if is_coordinator and step % args.save_interval == 0:
            params = jax.tree_util.tree_map(lambda x: x[0], train_state.params) if topology.use_pmap else train_state.params
            save_params(params, args.save_path)
        if step % args.save_interval == 0:
            checkpoint_manager.save(
                step,
                train_state,
                {
                    "env_states": env_states,
                    "env_obses": env_obses,
                    "carry_states": carry_states,
                    "beliefs": beliefs,
                    "loop_key": loop_key,
                },
                checkpoint_config,
            )
            
    jax.block_until_ready(train_state)
    t_total = time.time() - t_loop_start
    if is_coordinator:
        print("=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"Total training time: {t_total:.2f} seconds.")
        print(f"Average environment SPS: {(args.steps * args.num_envs * args.steps_per_rollout) / t_total:.1f}")
    
    # Save final parameters
    if is_coordinator:
        params = jax.tree_util.tree_map(lambda x: x[0], train_state.params) if topology.use_pmap else train_state.params
        save_params(params, args.save_path)
    checkpoint_manager.save(
        args.steps,
        train_state,
        {
            "env_states": env_states,
            "env_obses": env_obses,
            "carry_states": carry_states,
            "beliefs": beliefs,
            "loop_key": loop_key,
        },
        checkpoint_config,
    )

if __name__ == "__main__":
    main()
