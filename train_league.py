import argparse
import time
import os
import glob
import random
import jax
import jax.numpy as jnp
import flax
import numpy as np
from typing import Tuple
from generals_env.rl_trainer import GeneralsPPOTrainer, TrainState, decode_flat_action
from generals_env.league import LeagueManager
from generals_env.env import State
from generals_env.belief_tracker import BeliefState, BeliefTracker
from generals_env.rl_network import hierarchical_log_probs
from generals_env.checkpointing import CheckpointManager


def _nested_tuple(value):
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value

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

@partial(jax.jit, static_argnums=(0, 1, 2))
def _eval_step_fn(env, net, option_space, state, obs, c0, c1, p0_params, p1_params, key):
    obs0 = obs[0]["observation"]
    obs1 = obs[1]["observation"]
    mask0 = obs[0]["action_mask"]
    mask1 = obs[1]["action_mask"]

    nc0, (logits0, _) = net.apply(p0_params, c0, obs0)
    nc1, (logits1, _) = net.apply(p1_params, c1, obs1)

    k0, k1, next_key = jax.random.split(key, 3)
    del option_space
    composite0 = jax.random.categorical(
        k0, hierarchical_log_probs(logits0, mask0)
    )
    composite1 = jax.random.categorical(
        k1, hierarchical_log_probs(logits1, mask1)
    )
    native_action_count = env.height * env.width * 8
    act0 = composite0 % native_action_count
    act1 = composite1 % native_action_count

    env_actions = jnp.stack([
        decode_flat_action(act0, env.height, env.width),
        decode_flat_action(act1, env.height, env.width)
    ], axis=0)

    state_next, obs_next, _, _, _ = env.step(state, env_actions)
    return state_next, obs_next, nc0, nc1, next_key

def run_evaluation_match_python(trainer, p0_params, p1_params, max_steps, key) -> Tuple[int, int, int, int]:
    """
    Simulates a single evaluation match in JAX step-by-step to guarantee zero dummy turns.
    """
    reset_key, loop_key = jax.random.split(key)
    state, obs = trainer.env.reset(reset_key)

    c0 = jnp.zeros((trainer.env.height, trainer.env.width, trainer.features))
    c1 = jnp.zeros((trainer.env.height, trainer.env.width, trainer.features))
    
    step_count = 0
    # Loop on host but execute compiled step functions to avoid memory buildup and compilation leaks
    while not state.dones.any() and step_count < max_steps:
        state, obs, c0, c1, loop_key = _eval_step_fn(
            trainer.env, trainer.net, trainer.option_space,
            state, obs, c0, c1, p0_params, p1_params, loop_key
        )
        step_count += 1

    state.winner.block_until_ready()
    winner = int(state.winner)
    turns = int(state.turn)
    p0_troops = int(jnp.sum(state.grid_troops * (state.grid_owners == 0)))
    p1_troops = int(jnp.sum(state.grid_troops * (state.grid_owners == 1)))
    return winner, turns, p0_troops, p1_troops

def main():
    parser = argparse.ArgumentParser(description="AlphaStar-style League Trainer for Generals.io")
    parser.add_argument("--height", type=int, default=18, help="Grid height")
    parser.add_argument("--width", type=int, default=18, help="Grid width")
    parser.add_argument("--steps", type=int, default=100, help="Total training steps")
    parser.add_argument("--save_interval", type=int, default=20, help="Interval to save checkpoints")
    parser.add_argument("--eval_interval", type=int, default=10, help="Interval to run evaluation duels")
    parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--steps_per_rollout", type=int, default=32, help="EfficientZero trajectory length")
    parser.add_argument("--batch_size", type=int, default=64, help="SGD batch size")
    parser.add_argument("--mountains", type=int, default=28, help="Number of mountains")
    parser.add_argument("--cities", type=int, default=12, help="Number of neutral cities")
    parser.add_argument("--reward_shaping_coef", type=float, default=1e-5, help="Weight for defensive reward shaping")
    parser.add_argument("--offensive_shaping_coef", type=float, default=5e-5, help="Weight for offensive reward shaping")
    parser.add_argument("--log_interval", type=int, default=5, help="Steps between host metric writes")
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
    parser.add_argument("--eval_steps", type=int, default=500, help="Max steps for evaluation matches")
    parser.add_argument("--seed", type=int, default=42, help="League RNG seed")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Resume active policy parameters when checkpoints exist")
    parser.add_argument("--retire_threshold", type=float, default=0.7, help="Exploiter win rate required for retirement")
    parser.add_argument("--retire_min_games", type=int, default=8, help="Evaluated games required before strength retirement")
    parser.add_argument("--max_exploiter_steps", type=int, default=500, help="Force exploiter retirement after this many steps (0 disables)")
    parser.add_argument("--historical_eval_count", type=int, default=4, help="Historical policies sampled per evaluation (-1 means all)")
    parser.add_argument("--training_history_count", type=int, default=16, help="Historical policies considered per training PFSP draw (-1 means all)")
    parser.add_argument("--main_self_play_prob", type=float, default=0.2, help="Probability that Main trains against its current self")
    parser.add_argument("--main_exploiter_prob", type=float, default=0.2, help="Probability that Main trains against an active exploiter")
    parser.add_argument(
        "--league_agent_mode",
        choices=("host_sequential", "sequential", "vectorized"),
        default="host_sequential",
        help=(
            "Reuse one compiled learner from the host for minimum compiler "
            "RAM, use lax.map sequential execution, or vectorize all learners"
        ),
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/league_state", help="Directory for full resumable league checkpoints")
    parser.add_argument("--checkpoint_keep", type=int, default=3, help="Number of full league checkpoints to retain")
    
    args = parser.parse_args()
    if not 0.0 <= args.main_self_play_prob <= 1.0:
        parser.error("--main_self_play_prob must be in [0, 1]")
    if not 0.0 <= args.main_exploiter_prob <= 1.0:
        parser.error("--main_exploiter_prob must be in [0, 1]")
    if args.main_self_play_prob + args.main_exploiter_prob > 1.0:
        parser.error("Main self-play and exploiter probabilities cannot exceed 1")
    
    os.makedirs("checkpoints", exist_ok=True)
    league = LeagueManager("league_stats.json")
    league.register_agent("MainAgent", "main")
    league.register_agent("MainExploiter", "main_exploiter", parent="MainAgent")
    league.register_agent("LeagueExploiter", "league_exploiter", parent="MainAgent")
    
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
        num_particles=args.num_simulations,
        depth=args.depth,
        num_candidates=args.num_candidates,
        num_chance_codes=args.num_chance_codes,
        search_mode=args.search_mode,
        beam_width=args.beam_width,
        action_branches=args.action_branches,
        chance_branches=args.chance_branches,
        learner_player_only=True,
    )
    
    # Initialize rng keys
    rng_key = jax.random.PRNGKey(args.seed)
    league_rng = random.Random(args.seed)
    init_key, env_key, loop_key = jax.random.split(rng_key, 3)
    
    # Initialize parameters for the three active agents
    print("Initializing parameters...")
    k0, k1, k2, init_key = jax.random.split(init_key, 4)
    main_state = trainer.init_train_state(k0)
    if args.resume and os.path.exists("checkpoints/MainAgent.params"):
        main_state = main_state._replace(
            params=load_params(main_state.params, "checkpoints/MainAgent.params")
        )

    def branch_from_main(key, checkpoint_path):
        state = trainer.init_train_state(key)
        params = main_state.params
        if args.resume and os.path.exists(checkpoint_path):
            params = load_params(state.params, checkpoint_path)
        return TrainState(
            params=params,
            opt_state=trainer.tx.init(params),
            step=0,
        )

    exploiter_state = branch_from_main(
        k1, "checkpoints/MainExploiter.params"
    )
    league_state = branch_from_main(
        k2, "checkpoints/LeagueExploiter.params"
    )
    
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
    tree_set = lambda tree, index, value: jax.tree_util.tree_map(
        lambda array, item: array.at[index].set(item), tree, value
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
        "num_envs": args.num_envs,
        "league_agent_mode": args.league_agent_mode,
        "training_history_count": args.training_history_count,
        "main_self_play_prob": args.main_self_play_prob,
        "main_exploiter_prob": args.main_exploiter_prob,
    }
    checkpoint_manager = CheckpointManager(
        args.checkpoint_dir, keep=args.checkpoint_keep
    )
    outer_step = 0

    def train_population_device(
        states, env_states, env_obses, carry_states, beliefs, keys,
        opponent_params,
    ):
        inputs = (
            states, env_states, env_obses, carry_states, beliefs, keys,
            opponent_params,
        )
        if args.league_agent_mode == "vectorized":
            return jax.vmap(trainer.train_step)(*inputs)
        # Each learner still vectorizes environments, simulations, actions and
        # chance branches. Serializing only the three population members cuts
        # their live rollout/search activation memory by roughly three.
        return jax.lax.map(
            lambda learner_inputs: trainer.train_step(*learner_inputs), inputs
        )

    population_train_step = jax.jit(
        train_population_device, donate_argnums=(0, 1, 2, 3, 4)
    )
    
    # Define past checkpoints pool
    checkpoint_pool = []
    historical_params = {}
    checkpoint_patterns = [
        "checkpoints/MainAgent_v*.params",
        "checkpoints/MainExploiter_v*.params",
        "checkpoints/LeagueExploiter_v*.params",
    ]
    checkpoint_paths = sorted({
        path for pattern in checkpoint_patterns for path in glob.glob(pattern)
    })
    for checkpoint_path in checkpoint_paths:
        checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        try:
            historical_params[checkpoint_name] = load_params(
                main_state.params, checkpoint_path
            )
            checkpoint_pool.append(checkpoint_name)
            league.register_checkpoint(
                checkpoint_name,
                elo_init=league.get_elo(checkpoint_name.split("_v")[0]),
                parent=checkpoint_name.split("_v")[0],
            )
        except Exception as exc:
            print(f"Skipping incompatible checkpoint {checkpoint_path}: {exc}")
    if not checkpoint_pool:
        checkpoint_name = "MainAgent_v0"
        checkpoint_path = f"checkpoints/{checkpoint_name}.params"
        frozen_params = jax.device_get(main_state.params)
        save_params(frozen_params, checkpoint_path)
        historical_params[checkpoint_name] = frozen_params
        checkpoint_pool.append(checkpoint_name)
        league.register_checkpoint(
            checkpoint_name, elo_init=league.get_elo("MainAgent")
        )

    runtime_template = {
        "env_states": population_env_states,
        "env_obses": population_env_obses,
        "carry_states": population_carry_states,
        "beliefs": population_beliefs,
        "loop_key": loop_key,
    }
    if args.resume:
        restored = checkpoint_manager.restore_latest(
            population_state, runtime_template, checkpoint_config
        )
        if restored is not None:
            population_state = restored["train_state"]
            runtime = restored["runtime_state"]
            population_env_states = runtime["env_states"]
            population_env_obses = runtime["env_obses"]
            population_carry_states = runtime["carry_states"]
            population_beliefs = runtime["beliefs"]
            loop_key = runtime["loop_key"]
            random_state = restored["host_state"].get("league_rng_state")
            if random_state is not None:
                league_rng.setstate(_nested_tuple(random_state))
            outer_step = restored["step"]
            print(f"Resumed full league checkpoint at step {outer_step}")
    
    print("Compiling training steps (first rollout compilation)...")
    step_key, loop_key = jax.random.split(loop_key)
    population_keys = jax.random.split(step_key, 3)
    initial_opponents = stack_tree(
        main_state.params, main_state.params, main_state.params
    )
    # Compile without consuming a rollout or applying a hidden optimizer step.
    if args.league_agent_mode == "host_sequential":
        population_train_step = jax.jit(trainer.train_step).lower(
            tree_index(population_state, 0),
            tree_index(population_env_states, 0),
            tree_index(population_env_obses, 0),
            tree_index(population_carry_states, 0),
            tree_index(population_beliefs, 0),
            population_keys[0],
            tree_index(initial_opponents, 0),
        ).compile()
    else:
        population_train_step = population_train_step.lower(
            population_state,
            population_env_states,
            population_env_obses,
            population_carry_states,
            population_beliefs,
            population_keys,
            initial_opponents,
        ).compile()
    print("Compilation complete!")
    print("-" * 60)

    def retire_and_reset(index, name, state, reason, step):
        nonlocal population_state, population_env_states
        nonlocal population_env_obses, population_carry_states
        nonlocal population_beliefs, loop_key

        generation = league.stats["agents"][name]["generation"]
        snapshot_name = f"{name}_v{generation}_{step}"
        snapshot_path = f"checkpoints/{snapshot_name}.params"
        frozen_params = jax.device_get(state.params)
        save_params(frozen_params, snapshot_path)
        historical_params[snapshot_name] = frozen_params
        checkpoint_pool.append(snapshot_name)
        league.retire_agent(name, snapshot_name, step, reason)

        current_main = tree_index(population_state, 0)
        reset_state = TrainState(
            params=current_main.params,
            opt_state=trainer.tx.init(current_main.params),
            step=0,
        )
        population_state = tree_set(population_state, index, reset_state)

        reset_key, loop_key = jax.random.split(loop_key)
        reset_env_states, reset_env_obses = vmap_reset(
            jax.random.split(reset_key, args.num_envs)
        )
        population_env_states = tree_set(
            population_env_states, index, reset_env_states
        )
        population_env_obses = tree_set(
            population_env_obses, index, reset_env_obses
        )
        population_carry_states = population_carry_states.at[index].set(0)
        population_beliefs = tree_set(
            population_beliefs, index, single_beliefs
        )
        print(
            f"  Retired {name} as {snapshot_name}; reset from MainAgent "
            f"({reason})."
        )

    # Start loop
    for step in range(outer_step + 1, args.steps + 1):
        main_state = tree_index(population_state, 0)
        exploiter_state = tree_index(population_state, 1)
        league_state = tree_index(population_state, 2)
        active_params = {
            "MainAgent": main_state.params,
            "MainExploiter": exploiter_state.params,
            "LeagueExploiter": league_state.params,
        }
        all_params = {**active_params, **historical_params}

        training_history = list(checkpoint_pool)
        if (
            args.training_history_count >= 0
            and len(training_history) > args.training_history_count
        ):
            training_history = league_rng.sample(
                training_history, args.training_history_count
            )
        opponent_draw = league_rng.random()
        if opponent_draw < args.main_self_play_prob:
            main_opponent = "MainAgent"
        elif opponent_draw < (
            args.main_self_play_prob + args.main_exploiter_prob
        ):
            main_opponent = league.sample_pfsp(
                "MainAgent", ["MainExploiter", "LeagueExploiter"], league_rng
            )
        else:
            main_opponent = league.sample_pfsp(
                "MainAgent",
                training_history or ["MainAgent"],
                league_rng,
            )
        exploiter_opponent = "MainAgent"
        league_candidates = [
            "MainAgent", "MainExploiter", *training_history
        ]
        league_opponent = league.sample_pfsp(
            "LeagueExploiter", league_candidates, league_rng
        )
        opponent_names_for_training = [
            main_opponent, exploiter_opponent, league_opponent
        ]
        population_opponent_params = stack_tree(*[
            all_params[name] for name in opponent_names_for_training
        ])

        # Learner seats and opponents can change between rollouts. The trainer
        # resets both recurrent streams before collecting the next trajectory.
        step_key, loop_key = jax.random.split(loop_key)
        population_keys = jax.random.split(step_key, 3)
        if args.league_agent_mode == "host_sequential":
            learner_outputs = []
            for learner_index in range(3):
                learner_outputs.append(population_train_step(
                    tree_index(population_state, learner_index),
                    tree_index(population_env_states, learner_index),
                    tree_index(population_env_obses, learner_index),
                    tree_index(population_carry_states, learner_index),
                    tree_index(population_beliefs, learner_index),
                    population_keys[learner_index],
                    tree_index(population_opponent_params, learner_index),
                ))
            (
                population_state,
                population_env_states,
                population_env_obses,
                population_carry_states,
                population_beliefs,
                losses,
                rewards,
                training_metrics,
            ) = tuple(stack_tree(*items) for items in zip(*learner_outputs))
        else:
            population_state, population_env_states, population_env_obses, population_carry_states, population_beliefs, losses, rewards, training_metrics = population_train_step(
                population_state,
                population_env_states,
                population_env_obses,
                population_carry_states,
                population_beliefs,
                population_keys,
                population_opponent_params,
            )
        loss_m, loss_e, loss_l = losses
        rew_m, rew_e, rew_l = rewards

        # Converting metrics to Python synchronizes the accelerator. Keep that
        # and the JSON write off the hot path between logging intervals.
        if step == 1 or step % args.log_interval == 0:
            jax.block_until_ready((
                loss_m, loss_e, loss_l, rew_m, rew_e, rew_l,
                training_metrics,
            ))
            metric_names = (
                "MainAgent", "MainExploiter", "LeagueExploiter"
            )
            metric_payload = {}
            for metric_index, metric_name in enumerate(metric_names):
                selected_metrics = tree_index(training_metrics, metric_index)
                metric_payload[metric_name] = {
                    name: round(float(value), 6)
                    for name, value in selected_metrics._asdict().items()
                }
            generations = {
                name: int(league.stats["agents"][name]["generation"])
                for name in metric_names
            }
            league.log_training_step(
                step, loss_m, loss_e, loss_l, rew_m, rew_e, rew_l,
                metrics=metric_payload,
                opponents={
                    "MainAgent": main_opponent,
                    "MainExploiter": exploiter_opponent,
                    "LeagueExploiter": league_opponent,
                },
                generations=generations,
            )
            print(
                f"Step {step:3d}/{args.steps} | "
                f"Main Loss: {float(loss_m):6.3f} | "
                f"Exp Loss: {float(loss_e):6.3f} | "
                f"League Loss: {float(loss_l):6.3f}"
            )
            print(
                "  Training opponents: "
                f"Main->{main_opponent}, MainExploiter->{exploiter_opponent}, "
                f"LeagueExploiter->{league_opponent}"
            )
            
        # 4. Periodically run ELO evaluation duels
        if step % args.eval_interval == 0:
            main_state = tree_index(population_state, 0)
            exploiter_state = tree_index(population_state, 1)
            league_state = tree_index(population_state, 2)
            print(f"\n--- Running League ELO Evaluation Duels (Step {step}) ---")
            eval_key, loop_key = jax.random.split(loop_key)
            active_names = [
                "MainAgent", "MainExploiter", "LeagueExploiter"
            ]
            evaluation_params = {
                "MainAgent": main_state.params,
                "MainExploiter": exploiter_state.params,
                "LeagueExploiter": league_state.params,
                **historical_params,
            }
            schedule = league.build_evaluation_schedule(
                active_names,
                checkpoint_pool,
                league_rng,
                max_historical=args.historical_eval_count,
            )
            eval_keys = iter(jax.random.split(eval_key, len(schedule)))
            for left_name, right_name in schedule:
                left_params = evaluation_params[left_name]
                right_params = evaluation_params[right_name]
                paired_key = next(eval_keys)
                first = run_evaluation_match_python(
                    trainer, left_params, right_params,
                    args.eval_steps, paired_key
                )
                second = run_evaluation_match_python(
                    trainer, right_params, left_params,
                    args.eval_steps, paired_key
                )
                w, t, p0_t, p1_t = map(int, first)
                left_score_first = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
                w2, t2, right_t, left_t = map(int, second)
                right_score_second = (
                    1.0 if w2 == 0 else (0.0 if w2 == 1 else 0.5)
                )
                left_score = 0.5 * (
                    left_score_first + (1.0 - right_score_second)
                )
                league.update_elos(
                    left_name, right_name, left_score, step=step
                )
                league.log_match(
                    left_name, right_name, w, t, p0_t, p1_t
                )
                league.log_match(
                    right_name, left_name, w2, t2, right_t, left_t
                )
                print(
                    f"  {left_name} vs {right_name}: two-seat score "
                    f"{left_score:.2f}"
                )

            retire_main_exp, main_exp_reason = league.retirement_decision(
                "MainExploiter", ["MainAgent"], args.retire_threshold,
                args.retire_min_games, step, args.max_exploiter_steps
            )
            if retire_main_exp:
                retire_and_reset(
                    1, "MainExploiter", exploiter_state,
                    main_exp_reason, step
                )

            retire_league_exp, league_exp_reason = league.retirement_decision(
                "LeagueExploiter", checkpoint_pool,
                args.retire_threshold, args.retire_min_games,
                step, args.max_exploiter_steps
            )
            if retire_league_exp:
                retire_and_reset(
                    2, "LeagueExploiter", league_state,
                    league_exp_reason, step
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
            league.register_checkpoint(
                ckpt_name,
                elo_init=league.get_elo("MainAgent"),
                parent="MainAgent",
                role="main",
                step=step,
            )
            if ckpt_name not in checkpoint_pool:
                checkpoint_pool.append(ckpt_name)
            historical_params[ckpt_name] = jax.device_get(main_state.params)
            
            # Save current active model params
            save_params(main_state.params, "checkpoints/MainAgent.params")
            save_params(exploiter_state.params, "checkpoints/MainExploiter.params")
            save_params(league_state.params, "checkpoints/LeagueExploiter.params")
            print(f"Saved active agent checkpoints and registered '{ckpt_name}'.")
            checkpoint_manager.save(
                step,
                population_state,
                {
                    "env_states": population_env_states,
                    "env_obses": population_env_obses,
                    "carry_states": population_carry_states,
                    "beliefs": population_beliefs,
                    "loop_key": loop_key,
                },
                checkpoint_config,
                host_state={"league_rng_state": league_rng.getstate()},
                extra_files={"league_stats.json": "league_stats.json"},
            )

    # Save final parameters
    main_state = tree_index(population_state, 0)
    exploiter_state = tree_index(population_state, 1)
    league_state = tree_index(population_state, 2)
    save_params(main_state.params, "checkpoints/MainAgent.params")
    save_params(exploiter_state.params, "checkpoints/MainExploiter.params")
    save_params(league_state.params, "checkpoints/LeagueExploiter.params")
    checkpoint_manager.save(
        args.steps,
        population_state,
        {
            "env_states": population_env_states,
            "env_obses": population_env_obses,
            "carry_states": population_carry_states,
            "beliefs": population_beliefs,
            "loop_key": loop_key,
        },
        checkpoint_config,
        host_state={"league_rng_state": league_rng.getstate()},
        extra_files={"league_stats.json": "league_stats.json"},
    )
    print("\nAlphaStar League Training Completed successfully!")

if __name__ == "__main__":
    main()
