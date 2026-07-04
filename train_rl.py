import argparse
import time
import os
import jax
import jax.numpy as jnp
import flax
from generals_env.rl_trainer import GeneralsPPOTrainer

def save_params(params, path):
    """
    Serializes Flax model parameters to a file.
    """
    bytes_data = flax.serialization.to_bytes(params)
    with open(path, "wb") as f:
        f.write(bytes_data)
    print(f"Saved parameters to {path}")

def main():
    parser = argparse.ArgumentParser(description="JAX-native Reinforcement Learning Trainer for Generals.io")
    parser.add_argument("--height", type=int, default=18, help="Grid height")
    parser.add_argument("--width", type=int, default=18, help="Grid width")
    parser.add_argument("--mountains", type=int, default=28, help="Number of mountains")
    parser.add_argument("--cities", type=int, default=12, help="Number of neutral cities")
    parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel environments")
    parser.add_argument("--steps_per_rollout", type=int, default=128, help="PPO rollout step length")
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
    parser.add_argument("--ppo_epochs", type=int, default=3, help="Optimization passes over each rollout")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32", help="Neural-network compute precision")
    parser.add_argument("--num_particles", type=int, default=32, help="Number of particles in POMCP search")
    parser.add_argument("--depth", type=int, default=4, help="Rollout depth of POMCP search")
    
    args = parser.parse_args()
    
    # Ensure directory exists
    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
    print("=" * 60)
    print("INITIALIZING JAX-NATIVE GENERALS.IO TRAINER")
    print("=" * 60)
    print(f"Grid Size: {args.height}x{args.width}")
    print(f"Parallel Envs: {args.num_envs}")
    print(f"Rollout Length: {args.steps_per_rollout}")
    print(f"Total Steps: {args.steps}")
    available_devices = jax.local_devices()
    num_devices = len(available_devices) if args.devices == 0 else args.devices
    if not 1 <= num_devices <= len(available_devices):
        parser.error(f"--devices must be between 1 and {len(available_devices)}")
    devices = available_devices[:num_devices]
    if args.num_envs % num_devices:
        parser.error("--num_envs must be divisible by the number of devices")
    envs_per_device = args.num_envs // num_devices
    print(f"Devices ({num_devices}): {', '.join(map(str, devices))}")
    print("-" * 60)

    # Initialize trainer
    trainer = GeneralsPPOTrainer(
        height=args.height,
        width=args.width,
        num_mountains=args.mountains,
        num_cities=args.cities,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        num_envs=envs_per_device,
        steps_per_rollout=args.steps_per_rollout,
        batch_size=args.batch_size,
        reward_shaping_coef=args.reward_shaping_coef,
        offensive_shaping_coef=args.offensive_shaping_coef,
        axis_name="devices" if num_devices > 1 else None,
        attention=args.attention,
        trunk=args.trunk,
        features=args.features,
        ppo_epochs=args.ppo_epochs,
        precision=args.precision,
        num_particles=args.num_particles,
        depth=args.depth,
    )

    # Initialize RNG keys
    rng_key = jax.random.PRNGKey(42)
    init_key, env_key, loop_key = jax.random.split(rng_key, 3)

    # 1. Initialize TrainState
    print("Initializing neural network parameters...")
    train_state = trainer.init_train_state(init_key)

    # 2. Initialize Vectorized Environments
    print("Initializing environment states...")
    vmap_reset = jax.vmap(trainer.env.reset)
    reset_keys = jax.random.split(env_key, args.num_envs)
    
    from generals_env.belief_tracker import BeliefTracker, BeliefState
    tracker = BeliefTracker(args.height, args.width)
    init_b = tracker.init_belief()
    
    # Initialize carry states and belief stack
    carry_states = jnp.zeros((args.num_envs, 2, args.height, args.width, args.features))
    beliefs = BeliefState(
        enemy_general_prob=jnp.broadcast_to(init_b.enemy_general_prob, (args.num_envs, 2, args.height, args.width)),
        neutral_city_prob=jnp.broadcast_to(init_b.neutral_city_prob, (args.num_envs, 2, args.height, args.width)),
        enemy_troop_estimate=jnp.broadcast_to(init_b.enemy_troop_estimate, (args.num_envs, 2, args.height, args.width))
    )
    
    if num_devices > 1:
        train_state = jax.device_put_replicated(train_state, devices)
        reset_keys = reset_keys.reshape(num_devices, envs_per_device, 2)
        env_states, env_obses = jax.pmap(vmap_reset, devices=devices)(reset_keys)
        
        # Reshape for devices
        carry_states = carry_states.reshape(num_devices, envs_per_device, 2, args.height, args.width, args.features)
        beliefs = BeliefState(
            enemy_general_prob=beliefs.enemy_general_prob.reshape(num_devices, envs_per_device, 2, args.height, args.width),
            neutral_city_prob=beliefs.neutral_city_prob.reshape(num_devices, envs_per_device, 2, args.height, args.width),
            enemy_troop_estimate=beliefs.enemy_troop_estimate.reshape(num_devices, envs_per_device, 2, args.height, args.width)
        )
    else:
        env_states, env_obses = vmap_reset(reset_keys)
    
    # Warmup / Compile train_step
    print("Compiling train_step to XLA JIT (this takes a few seconds)...")
    t_start = time.time()
    
    # We define a JIT compiled train_step function
    if num_devices > 1:
        jitted_train_step = jax.pmap(
            trainer.train_step,
            axis_name="devices",
            devices=devices,
            donate_argnums=(0, 1, 2, 3, 4),
        )
    else:
        jitted_train_step = jax.jit(trainer.train_step, donate_argnums=(0, 1, 2, 3, 4))
    
    # Execute a single training step to force XLA compilation
    step_key, loop_key = jax.random.split(loop_key)
    if num_devices > 1:
        step_key = jax.random.split(step_key, num_devices)
    train_state, env_states, env_obses, carry_states, beliefs, loss, mean_reward = jitted_train_step(
        train_state, env_states, env_obses, carry_states, beliefs, step_key
    )
    # Block until compilation and execution completes to measure time accurately
    jax.block_until_ready((train_state, env_states, env_obses, loss, mean_reward))
    t_compile = time.time() - t_start
    print(f"JIT Compilation completed in: {t_compile:.4f} seconds.")
    print("-" * 60)

    # 3. Main training loop
    print("Starting training rollouts...")
    t_loop_start = time.time()
    
    from generals_env.league import LeagueManager
    league = LeagueManager()
    
    log_start = time.time()
    log_step = 0
    for step in range(1, args.steps + 1):
        step_key, loop_key = jax.random.split(loop_key)
        if num_devices > 1:
            step_key = jax.random.split(step_key, num_devices)
        train_state, env_states, env_obses, carry_states, beliefs, loss, mean_reward = jitted_train_step(
            train_state, env_states, env_obses, carry_states, beliefs, step_key
        )

        # Log status
        if step == 1 or step % 10 == 0:
            jax.block_until_ready((loss, mean_reward))
            elapsed = time.time() - log_start
            completed = step - log_step
            sps = completed * args.num_envs * args.steps_per_rollout / elapsed
            shown_loss = loss[0] if num_devices > 1 else loss
            shown_reward = mean_reward[0] if num_devices > 1 else mean_reward
            print(
                f"Step {step:4d}/{args.steps} | "
                f"Loss: {float(shown_loss):8.4f} | "
                f"Mean Reward: {float(shown_reward):7.4f} | "
                f"SPS: {sps:6.1f}"
            )
            league.log_training_step(step, shown_loss, shown_loss, shown_loss, shown_reward, shown_reward, shown_reward)
            log_start, log_step = time.time(), step
            
        # Save checkpoints
        if step % args.save_interval == 0:
            params = jax.tree_util.tree_map(lambda x: x[0], train_state.params) if num_devices > 1 else train_state.params
            save_params(params, args.save_path)
            
    jax.block_until_ready(train_state)
    t_total = time.time() - t_loop_start
    print("=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Total training time: {t_total:.2f} seconds.")
    print(f"Average SPS: {(args.steps * args.num_envs * args.steps_per_rollout) / t_total:.1f}")
    
    # Save final parameters
    params = jax.tree_util.tree_map(lambda x: x[0], train_state.params) if num_devices > 1 else train_state.params
    save_params(params, args.save_path)

if __name__ == "__main__":
    main()
