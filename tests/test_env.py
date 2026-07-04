import time
import argparse
import numpy as np
import jax
import jax.numpy as jnp

from generals_env.env import JaxGeneralsEnv
from generals_env.bots import HeuristicBot
from generals_env.renderer import GeneralsRenderer

def run_visual_match(height, width, num_mountains, num_cities):
    print("Starting visual verification match (Bot vs Bot)...")
    env = JaxGeneralsEnv(height=height, width=width, num_mountains=num_mountains, num_cities=num_cities)
    renderer = GeneralsRenderer(height=height, width=width, cell_size=40)
    
    bot0 = HeuristicBot(player_idx=0)
    bot1 = HeuristicBot(player_idx=1)
    
    key = jax.random.PRNGKey(np.random.randint(0, 100000))
    state, obs = env.reset(key)
    
    # Store numpy formatted observations for the bots
    last_obs = {
        0: {"observation": np.array(obs[0]["observation"]), "action_mask": np.array(obs[0]["action_mask"])},
        1: {"observation": np.array(obs[1]["observation"]), "action_mask": np.array(obs[1]["action_mask"])}
    }
    
    done = False
    
    # Run the game loop
    try:
        while not done:
            # Render spectator view
            renderer.render(state, mode="human", perspective=None)
            
            # Bots calculate actions
            act0 = bot0.act(last_obs[0])
            act1 = bot1.act(last_obs[1])
            
            combined_actions = jnp.stack([
                jnp.array(act0, dtype=jnp.int32),
                jnp.array(act1, dtype=jnp.int32)
            ], axis=0)
            
            # Step environment
            state, jax_obs, rewards, dones, info = env.step(state, combined_actions)
            
            # Update cache
            last_obs = {
                0: {"observation": np.array(jax_obs[0]["observation"]), "action_mask": np.array(jax_obs[0]["action_mask"])},
                1: {"observation": np.array(jax_obs[1]["observation"]), "action_mask": np.array(jax_obs[1]["action_mask"])}
            }
            
            done = bool(dones.any())
            
            print(f"Turn {int(state.turn):3d} | Troops: P0={int(jnp.sum(state.grid_troops * (state.grid_owners == 0))):3d}, P1={int(jnp.sum(state.grid_troops * (state.grid_owners == 1))):3d} | Winner: {int(state.winner)}")
            time.sleep(0.1)
            
        # Draw final state
        renderer.render(state, mode="human", perspective=None)
        print(f"\nGame Over! Winner: Player {int(state.winner)} (0=Blue, 1=Red, -2=Draw)")
        time.sleep(2.0)
        
    except KeyboardInterrupt:
        print("\nMatch interrupted by user.")
    finally:
        renderer.close()

def run_performance_benchmark(height, width, num_mountains, num_cities, num_steps=500, batch_size=128):
    print("=" * 60)
    print("RUNNING JAX PERFORMANCE BENCHMARK")
    print("=" * 60)
    print(f"Board size: {height}x{width}")
    print(f"Mountains: {num_mountains}, Cities: {num_cities}")
    print(f"Batch size (parallel envs): {batch_size}")
    print(f"Steps per env: {num_steps}")
    print("-" * 60)

    env = JaxGeneralsEnv(height=height, width=width, num_mountains=num_mountains, num_cities=num_cities)
    
    # 1. JIT Compilation benchmark
    print("Compiling env.reset and env.step with XLA...")
    
    # Define JIT compilable step and reset functions
    @jax.jit
    def jitted_reset(key):
        return env.reset(key)
        
    @jax.jit
    def jitted_step(state, actions):
        return env.step(state, actions)
        
    # Run once to compile
    key = jax.random.PRNGKey(42)
    t_start = time.time()
    state, obs = jitted_reset(key)
    # Generate dummy actions
    dummy_actions = jnp.zeros((2, 4), dtype=jnp.int32)
    state, obs, rewards, dones, info = jitted_step(state, dummy_actions)
    # Block until completed to measure accurate time
    jax.block_until_ready((state, obs, rewards, dones))
    t_compile = time.time() - t_start
    print(f"First-time compilation completed in: {t_compile:.4f} seconds.")
    print("-" * 60)
    
    # 2. Single environment execution speed
    print(f"Running sequential execution benchmark ({num_steps} steps)...")
    key = jax.random.PRNGKey(101)
    state, obs = jitted_reset(key)
    
    t_start = time.time()
    for _ in range(num_steps):
        # We can just pass dummy actions for speed benchmark
        state, obs, rewards, dones, info = jitted_step(state, dummy_actions)
    jax.block_until_ready((state, obs, rewards, dones))
    t_seq = time.time() - t_start
    sps_seq = num_steps / t_seq
    print(f"Completed {num_steps} steps in: {t_seq:.4f} seconds.")
    print(f"Sequential Steps Per Second (SPS): {sps_seq:.2f}")
    print("-" * 60)
    
    # 3. Vectorized environments speed (vmap)
    print(f"Running vectorized execution benchmark (vmap) with {batch_size} environments...")
    
    # Define vmap interfaces
    vmap_reset = jax.vmap(jitted_reset)
    vmap_step = jax.vmap(jitted_step, in_axes=(0, 0))
    
    keys = jax.random.split(jax.random.PRNGKey(2023), batch_size)
    
    # Warmup / Compile vmap functions
    print("Compiling vectorized (vmap) functions...")
    t_start = time.time()
    states, obses = vmap_reset(keys)
    vmap_dummy_actions = jnp.zeros((batch_size, 2, 4), dtype=jnp.int32)
    states, obses, rewards, dones, infos = vmap_step(states, vmap_dummy_actions)
    jax.block_until_ready((states, obses, rewards, dones))
    t_vmap_compile = time.time() - t_start
    print(f"Vectorized compilation completed in: {t_vmap_compile:.4f} seconds.")
    
    # Benchmark vmap execution
    print(f"Executing parallel rollout ({num_steps} steps)...")
    t_start = time.time()
    for _ in range(num_steps):
        states, obses, rewards, dones, infos = vmap_step(states, vmap_dummy_actions)
    jax.block_until_ready((states, obses, rewards, dones))
    t_vmap = time.time() - t_start
    
    total_steps = num_steps * batch_size
    sps_vmap = total_steps / t_vmap
    print(f"Completed {total_steps} total environment steps in: {t_vmap:.4f} seconds.")
    print(f"Parallel Steps Per Second (SPS): {sps_vmap:.2f}")
    print("=" * 60)

def main():
    parser = argparse.ArgumentParser(description="Test and benchmark JAX Generals.io Environment")
    parser.add_argument("--render", action="store_true", help="Run visual bot match with pygame")
    parser.add_argument("--benchmark", action="store_true", help="Run speed benchmark")
    parser.add_argument("--width", type=int, default=15, help="Grid width")
    parser.add_argument("--height", type=int, default=15, help="Grid height")
    parser.add_argument("--mountains", type=int, default=20, help="Number of mountains")
    parser.add_argument("--cities", type=int, default=8, help="Number of neutral cities")
    parser.add_argument("--steps", type=int, default=500, help="Number of benchmark steps")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for vectorized envs")
    
    args = parser.parse_args()
    
    if args.render:
        run_visual_match(args.height, args.width, args.mountains, args.cities)
    elif args.benchmark:
        run_performance_benchmark(args.height, args.width, args.mountains, args.cities, args.steps, args.batch_size)
    else:
        # Default to running benchmark if no flag given
        run_performance_benchmark(args.height, args.width, args.mountains, args.cities, args.steps, args.batch_size)

if __name__ == "__main__":
    main()
