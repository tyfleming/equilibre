import argparse
import time
import os
import jax
import jax.numpy as jnp
import flax
import numpy as np
from typing import Tuple
from generals_env.rl_trainer import GeneralsPPOTrainer, TrainState, decode_flat_action
from generals_env.league import LeagueManager
from generals_env.env import State
from generals_env.belief_tracker import BeliefState, BeliefTracker

def save_params(params, path):
    bytes_data = flax.serialization.to_bytes(params)
    with open(path, "wb") as f:
        f.write(bytes_data)

def load_params(template_params, path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            bytes_data = f.read()
        return flax.serialization.from_bytes(template_params, bytes_data)
    return template_params

from functools import partial

@partial(jax.jit, static_argnums=(0, 1, 5))
def _jitted_match(env, net, p0_params, p1_params, key, max_steps=500):
    reset_key, loop_key = jax.random.split(key)
    state, obs = env.reset(reset_key)
    
    carry0 = jnp.zeros((env.height, env.width, net.features))
    carry1 = jnp.zeros((env.height, env.width, net.features))
    
    def step_fn(carry, _):
        state, obs, c0, c1, key = carry
        
        obs0 = obs[0]["observation"]
        obs1 = obs[1]["observation"]
        mask0 = obs[0]["action_mask"]
        mask1 = obs[1]["action_mask"]
        
        next_carry0, (logits0, _) = net.apply(p0_params, c0, obs0)
        next_carry1, (logits1, _) = net.apply(p1_params, c1, obs1)
        
        masked0 = jnp.where(mask0.reshape(-1), logits0, -1e9)
        masked1 = jnp.where(mask1.reshape(-1), logits1, -1e9)
        
        k0, k1, next_key = jax.random.split(key, 3)
        act0 = jax.random.categorical(k0, masked0)
        act1 = jax.random.categorical(k1, masked1)
        
        env_actions = jnp.stack([
            decode_flat_action(act0, env.height, env.width),
            decode_flat_action(act1, env.height, env.width)
        ], axis=0)
        
        state_next, obs_next, _, dones_next, _ = env.step(state, env_actions)
        
        # If the game was already done, retain the terminal state and obs
        is_done = state.dones.any()
        state_next = jax.tree_util.tree_map(
            lambda x, y: jnp.where(is_done, x, y),
            state,
            state_next
        )
        obs_next = jax.tree_util.tree_map(
            lambda x, y: jnp.where(is_done, x, y),
            obs,
            obs_next
        )
        next_carry0 = jnp.where(is_done, c0, next_carry0)
        next_carry1 = jnp.where(is_done, c1, next_carry1)
        
        return (state_next, obs_next, next_carry0, next_carry1, next_key), None

    (final_state, _, _, _, _), _ = jax.lax.scan(
        step_fn,
        (state, obs, carry0, carry1, loop_key),
        None,
        length=max_steps
    )
    return final_state


@partial(jax.jit, static_argnums=(0, 1, 4))
def _jitted_matches(env, net, p0_params, p1_params, max_steps, keys):
    """Evaluate a batch of independent matchups in one accelerator call."""
    return jax.vmap(
        lambda p0, p1, key: _jitted_match(env, net, p0, p1, key, max_steps)
    )(p0_params, p1_params, keys)


def run_evaluation_matches(trainer, p0_params, p1_params, max_steps, keys):
    final_states = _jitted_matches(
        trainer.env, trainer.net, p0_params, p1_params, max_steps, keys
    )
    winners = np.asarray(final_states.winner)
    turns = np.asarray(final_states.turn)
    p0_troops = np.asarray(jnp.sum(
        final_states.grid_troops * (final_states.grid_owners == 0),
        axis=(-2, -1),
    ))
    p1_troops = np.asarray(jnp.sum(
        final_states.grid_troops * (final_states.grid_owners == 1),
        axis=(-2, -1),
    ))
    return list(zip(winners, turns, p0_troops, p1_troops))

def run_evaluation_match(trainer, p0_params, p1_params, max_steps, key) -> Tuple[int, int, int, int]:
    """
    Simulates a single evaluation match in JAX.
    Returns: (winner, turns, p0_troops, p1_troops)
    """
    final_state = _jitted_match(trainer.env, trainer.net, p0_params, p1_params, key, max_steps)
    
    winner = int(final_state.winner)
    turns = int(final_state.turn)
    p0_troops = int(jnp.sum(final_state.grid_troops * (final_state.grid_owners == 0)))
    p1_troops = int(jnp.sum(final_state.grid_troops * (final_state.grid_owners == 1)))
    return winner, turns, p0_troops, p1_troops

def main():
    parser = argparse.ArgumentParser(description="AlphaStar-style League Trainer for Generals.io")
    parser.add_argument("--height", type=int, default=18, help="Grid height")
    parser.add_argument("--width", type=int, default=18, help="Grid width")
    parser.add_argument("--steps", type=int, default=100, help="Total training steps")
    parser.add_argument("--save_interval", type=int, default=20, help="Interval to save checkpoints")
    parser.add_argument("--eval_interval", type=int, default=10, help="Interval to run evaluation duels")
    parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--steps_per_rollout", type=int, default=32, help="PPO rollout step length")
    parser.add_argument("--batch_size", type=int, default=64, help="SGD batch size")
    parser.add_argument("--mountains", type=int, default=28, help="Number of mountains")
    parser.add_argument("--cities", type=int, default=12, help="Number of neutral cities")
    parser.add_argument("--reward_shaping_coef", type=float, default=1e-5, help="Weight for defensive reward shaping")
    parser.add_argument("--offensive_shaping_coef", type=float, default=5e-5, help="Weight for offensive reward shaping")
    parser.add_argument("--log_interval", type=int, default=5, help="Steps between host metric writes")
    parser.add_argument("--attention", choices=("axial", "global", "none"), default="axial", help="Policy spatial mixer")
    parser.add_argument("--trunk", choices=("residual", "separable", "legacy"), default="residual", help="Convolutional policy trunk")
    parser.add_argument("--features", type=int, default=48, help="Policy trunk channel count")
    parser.add_argument("--ppo_epochs", type=int, default=3, help="Optimization passes over each rollout")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32", help="Neural-network compute precision")
    parser.add_argument("--num_particles", type=int, default=32, help="Number of particles in POMCP search")
    parser.add_argument("--depth", type=int, default=4, help="Rollout depth of POMCP search")
    parser.add_argument("--eval_steps", type=int, default=500, help="Max steps for evaluation matches")
    
    args = parser.parse_args()
    
    os.makedirs("checkpoints", exist_ok=True)
    league = LeagueManager("league_stats.json")
    
    print("=" * 60)
    print("STARTING ALPHASTAR LEAGUE TRAINING PIPELINE")
    print("=" * 60)
    print(f"Board size: {args.height}x{args.width}")
    print(f"Active Agents: MainAgent, MainExploiter, LeagueExploiter")
    print("-" * 60)

    # Initialize trainers (MainAgent, MainExploiter, LeagueExploiter)
    trainer = GeneralsPPOTrainer(
        height=args.height,
        width=args.width,
        num_mountains=args.mountains,
        num_cities=args.cities,
        num_envs=args.num_envs,
        steps_per_rollout=args.steps_per_rollout,
        batch_size=args.batch_size,
        reward_shaping_coef=args.reward_shaping_coef,
        offensive_shaping_coef=args.offensive_shaping_coef,
        attention=args.attention,
        trunk=args.trunk,
        features=args.features,
        ppo_epochs=args.ppo_epochs,
        precision=args.precision,
        num_particles=args.num_particles,
        depth=args.depth,
    )
    
    # Initialize rng keys
    rng_key = jax.random.PRNGKey(42)
    init_key, env_key, loop_key = jax.random.split(rng_key, 3)
    
    # Initialize parameters for the three active agents
    print("Initializing parameters...")
    k0, k1, k2, init_key = jax.random.split(init_key, 4)
    main_state = trainer.init_train_state(k0)
    exploiter_state = trainer.init_train_state(k1)
    league_state = trainer.init_train_state(k2)
    
    # Vectorized environments for active agents
    vmap_reset = jax.vmap(trainer.env.reset)
    reset_keys = jax.random.split(env_key, args.num_envs)
    
    main_env_states, main_env_obses = vmap_reset(reset_keys)
    exp_env_states, exp_env_obses = vmap_reset(reset_keys)
    lea_env_states, lea_env_obses = vmap_reset(reset_keys)
    
    stack_tree = lambda *trees: jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *trees
    )
    tree_index = lambda tree, index: jax.tree_util.tree_map(
        lambda x: x[index], tree
    )
    population_state = stack_tree(main_state, exploiter_state, league_state)
    population_env_states = stack_tree(
        main_env_states, exp_env_states, lea_env_states
    )
    population_env_obses = stack_tree(
        main_env_obses, exp_env_obses, lea_env_obses
    )
    # Initialize stacked carry states and beliefs for all 3 agents
    tracker = BeliefTracker(args.height, args.width)
    init_b = tracker.init_belief()
    population_carry_states = jnp.zeros((3, args.num_envs, 2, args.height, args.width, args.features))
    
    single_beliefs = BeliefState(
        enemy_general_prob=jnp.broadcast_to(init_b.enemy_general_prob, (args.num_envs, 2, args.height, args.width)),
        neutral_city_prob=jnp.broadcast_to(init_b.neutral_city_prob, (args.num_envs, 2, args.height, args.width)),
        enemy_troop_estimate=jnp.broadcast_to(init_b.enemy_troop_estimate, (args.num_envs, 2, args.height, args.width))
    )
    population_beliefs = BeliefState(
        enemy_general_prob=jnp.stack([single_beliefs.enemy_general_prob] * 3, axis=0),
        neutral_city_prob=jnp.stack([single_beliefs.neutral_city_prob] * 3, axis=0),
        enemy_troop_estimate=jnp.stack([single_beliefs.enemy_troop_estimate] * 3, axis=0)
    )

    # Vectorize the complete MuZero update across all three league agents.
    population_train_step = jax.jit(
        jax.vmap(trainer.train_step), donate_argnums=(0, 1, 2, 3, 4)
    )
    
    # Define past checkpoints pool
    checkpoint_pool = []
    
    print("Compiling training steps (first rollout compilation)...")
    step_key, loop_key = jax.random.split(loop_key)
    population_keys = jax.random.split(step_key, 3)
    # Run once to compile
    population_state, population_env_states, population_env_obses, population_carry_states, population_beliefs, _, _ = population_train_step(
        population_state,
        population_env_states,
        population_env_obses,
        population_carry_states,
        population_beliefs,
        population_keys,
    )
    jax.block_until_ready(population_state)
    print("Compilation complete!")
    print("-" * 60)

    # Start loop
    for step in range(1, args.steps + 1):
        step_key, loop_key = jax.random.split(loop_key)
        population_keys = jax.random.split(step_key, 3)
        population_state, population_env_states, population_env_obses, population_carry_states, population_beliefs, losses, rewards = population_train_step(
            population_state,
            population_env_states,
            population_env_obses,
            population_carry_states,
            population_beliefs,
            population_keys,
        )
        loss_m, loss_e, loss_l = losses
        rew_m, rew_e, rew_l = rewards

        # Converting metrics to Python synchronizes the accelerator. Keep that
        # and the JSON write off the hot path between logging intervals.
        if step == 1 or step % args.log_interval == 0:
            jax.block_until_ready((loss_m, loss_e, loss_l, rew_m, rew_e, rew_l))
            league.log_training_step(step, loss_m, loss_e, loss_l, rew_m, rew_e, rew_l)
            print(
                f"Step {step:3d}/{args.steps} | "
                f"Main Loss: {float(loss_m):6.3f} | "
                f"Exp Loss: {float(loss_e):6.3f} | "
                f"League Loss: {float(loss_l):6.3f}"
            )
            
        # 4. Periodically run ELO evaluation duels
        if step % args.eval_interval == 0:
            main_state = tree_index(population_state, 0)
            exploiter_state = tree_index(population_state, 1)
            league_state = tree_index(population_state, 2)
            print(f"\n--- Running League ELO Evaluation Duels (Step {step}) ---")
            eval_key, loop_key = jax.random.split(loop_key)

            opponent_names = ["MainExploiter", "LeagueExploiter"]
            opponent_params = [exploiter_state.params, league_state.params]
            if checkpoint_pool:
                ckpt_name = checkpoint_pool[np.random.choice(len(checkpoint_pool))]
                ckpt_path = f"checkpoints/{ckpt_name}.params"
                ckpt_params = load_params(main_state.params, ckpt_path)
                opponent_names.append(ckpt_name)
                opponent_params.append(ckpt_params)

            batched_p0 = jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(
                    x, (len(opponent_params), *x.shape)
                ),
                main_state.params,
            )
            batched_p1 = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs), *opponent_params
            )
            match_results = run_evaluation_matches(
                trainer,
                batched_p0,
                batched_p1,
                args.eval_steps,
                jax.random.split(eval_key, len(opponent_params)),
            )
            for opponent_name, result in zip(opponent_names, match_results):
                w, t, p0_t, p1_t = map(int, result)
                score0 = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                league.update_elos("MainAgent", opponent_name, score0, step=step)
                league.log_match(
                    "MainAgent", opponent_name, w, t, p0_t, p1_t
                )
                print(
                    f"  MainAgent vs {opponent_name}: Winner P{w} in {t} turns. "
                    f"ELOs: MainAgent={league.get_elo('MainAgent')}, "
                    f"{opponent_name}={league.get_elo(opponent_name)}"
                )
            print("-" * 60)

        # 5. Save Checkpoints & Add to Pool
        if step % args.save_interval == 0:
            main_state = tree_index(population_state, 0)
            exploiter_state = tree_index(population_state, 1)
            league_state = tree_index(population_state, 2)
            ckpt_name = f"MainAgent_v{step}"
            ckpt_path = f"checkpoints/{ckpt_name}.params"
            save_params(main_state.params, ckpt_path)
            
            # Save ELO init standing in JSON
            league.register_checkpoint(ckpt_name, elo_init=league.get_elo("MainAgent"))
            checkpoint_pool.append(ckpt_name)
            
            # Save current active model params
            save_params(main_state.params, "checkpoints/MainAgent.params")
            save_params(exploiter_state.params, "checkpoints/MainExploiter.params")
            save_params(league_state.params, "checkpoints/LeagueExploiter.params")
            print(f"Saved active agent checkpoints and registered '{ckpt_name}'.")

    # Save final parameters
    main_state = tree_index(population_state, 0)
    save_params(main_state.params, "checkpoints/MainAgent.params")
    print("\nAlphaStar League Training Completed successfully!")

if __name__ == "__main__":
    main()
