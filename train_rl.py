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
    print(f"Device: {jax.devices()[0]}")
    print("-" * 60)

    # Initialize trainer
    trainer = GeneralsPPOTrainer(
        height=args.height,
        width=args.width,
        num_mountains=args.mountains,
        num_cities=args.cities,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        num_envs=args.num_envs,
        steps_per_rollout=args.steps_per_rollout,
        batch_size=args.batch_size,
        reward_shaping_coef=args.reward_shaping_coef,
        offensive_shaping_coef=args.offensive_shaping_coef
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
    env_states, env_obses = vmap_reset(reset_keys)
    
    # Warmup / Compile train_step
    print("Compiling train_step to XLA JIT (this takes a few seconds)...")
    t_start = time.time()
    
    # We define a JIT compiled train_step function
    jitted_train_step = jax.jit(trainer.train_step)
    
    # Execute a single training step to force XLA compilation
    step_key, loop_key = jax.random.split(loop_key)
    train_state, env_states, env_obses, loss, mean_reward = jitted_train_step(
        train_state, env_states, env_obses, step_key
    )
    # Block until compilation and execution completes to measure time accurately
    jax.block_until_ready((train_state, env_states, env_obses, loss, mean_reward))
    t_compile = time.time() - t_start
    print(f"JIT Compilation completed in: {t_compile:.4f} seconds.")
    print("-" * 60)

    # 3. Main training loop
    print("Starting training rollouts...")
    t_loop_start = time.time()
    
    for step in range(1, args.steps + 1):
        t_step_start = time.time()
        
        step_key, loop_key = jax.random.split(loop_key)
        train_state, env_states, env_obses, loss, mean_reward = jitted_train_step(
            train_state, env_states, env_obses, step_key
        )
        # Block to ensure accurate time measurement per step
        jax.block_until_ready((train_state, env_states, env_obses, loss, mean_reward))
        
        t_step = time.time() - t_step_start
        sps = (args.num_envs * args.steps_per_rollout) / t_step
        
        # Log status
        if step == 1 or step % 10 == 0:
            print(
                f"Step {step:4d}/{args.steps} | "
                f"Loss: {float(loss):8.4f} | "
                f"Mean Reward: {float(mean_reward):7.4f} | "
                f"Time/Step: {t_step:.3f}s | "
                f"SPS: {sps:6.1f}"
            )
            
        # Save checkpoints
        if step % args.save_interval == 0:
            save_params(train_state.params, args.save_path)
            
    t_total = time.time() - t_loop_start
    print("=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Total training time: {t_total:.2f} seconds.")
    print(f"Average SPS: {(args.steps * args.num_envs * args.steps_per_rollout) / t_total:.1f}")
    
    # Save final parameters
    save_params(train_state.params, args.save_path)

if __name__ == "__main__":
    main()
