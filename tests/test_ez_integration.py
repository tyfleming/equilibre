import jax
import jax.numpy as jnp
from generals_env.rl_trainer import GeneralsPPOTrainer, TrainState
from generals_env.belief_tracker import BeliefTracker, BeliefState

def test_ez_train_step_integration():
    print("\n--- Running BSV-EZ Train Step Integration Smoke Test ---")
    height, width = 5, 5
    
    # Initialize trainer with tiny configs for super fast JIT verification
    trainer = GeneralsPPOTrainer(
        height=height,
        width=width,
        num_mountains=2,
        num_cities=1,
        num_envs=2,
        steps_per_rollout=8,
        batch_size=16,
        ppo_epochs=1,
        features=16
    )
    
    # Initialize key and state
    key = jax.random.PRNGKey(42)
    k_init, k_env, k_train = jax.random.split(key, 3)
    
    train_state = trainer.init_train_state(k_init)
    
    # Initialize environment states and observations
    vmap_reset = jax.vmap(trainer.env.reset)
    reset_keys = jax.random.split(k_env, 2)
    env_states, env_obses = vmap_reset(reset_keys)
    
    # Initialize carry states and belief tracker stacks
    tracker = BeliefTracker(height, width)
    init_b = tracker.init_belief()
    
    carry_states = jnp.zeros((2, 2, height, width, 16))
    
    single_beliefs = BeliefState(
        enemy_general_prob=jnp.broadcast_to(init_b.enemy_general_prob, (2, 2, height, width)),
        neutral_city_prob=jnp.broadcast_to(init_b.neutral_city_prob, (2, 2, height, width)),
        enemy_troop_estimate=jnp.broadcast_to(init_b.enemy_troop_estimate, (2, 2, height, width))
    )
    
    # Compile training step
    jitted_train_step = jax.jit(trainer.train_step, donate_argnums=(0, 1, 2, 3, 4))
    
    print("Compiling BSV-EZ train_step to XLA JIT...")
    new_train_state, next_env_states, next_env_obses, next_carry_states, next_beliefs, loss, mean_reward, metrics = jitted_train_step(
        train_state, env_states, env_obses, carry_states, single_beliefs, k_train
    )
    
    jax.block_until_ready((new_train_state, loss))
    print(f"JIT Compile & Step Complete! Loss = {float(loss):.4f}, Mean Reward = {float(mean_reward):.4f}")
    assert jnp.isfinite(loss), "BSV-EZ training loss is not finite!"
    assert all(jnp.isfinite(value) for value in jax.tree_util.tree_leaves(metrics))
    
    print("✓ BSV-EZ Train Step Integration Smoke Test Passed Successfully!")

if __name__ == "__main__":
    test_ez_train_step_integration()
