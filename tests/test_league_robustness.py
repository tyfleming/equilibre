import jax
import jax.numpy as jnp
import flax
import os
from generals_env.league import LeagueManager
from generals_env.rl_trainer import GeneralsPPOTrainer
from train_league import save_params, load_params

def test_league_robustness():
    print("\n--- Running League ELO & Checkpoint Restoring Verification ---")
    
    # -------------------------------------------------------------
    # Test 1: Draw ELO Updates (Winner = -2)
    # -------------------------------------------------------------
    league = LeagueManager()
    league.stats["elos"]["MainAgent"] = 1000.0
    league.stats["elos"]["MainExploiter"] = 1000.0
    league.update_elos("MainAgent", "MainExploiter", 0.5, step=10) # 0.5 represents a draw
    
    elo_main = league.get_elo("MainAgent")
    elo_exp = league.get_elo("MainExploiter")
    print(f"ELO after Draw: MainAgent={elo_main}, MainExploiter={elo_exp}")
    
    # Since it's a draw and initial ELOs are equal, ELOs should remain equal
    assert elo_main == elo_exp, "ELO mismatch after a draw starting from equal ratings!"
    print("✓ League Draw ELO updates validated successfully!")
    
    # -------------------------------------------------------------
    # Test 2: Checkpoint Parameter Saving & Restoring Consistency
    # -------------------------------------------------------------
    height, width = 6, 6
    trainer = GeneralsPPOTrainer(height=height, width=width, features=16)
    
    key = jax.random.PRNGKey(42)
    train_state = trainer.init_train_state(key)
    
    # Run a test forward pass
    dummy_obs = jnp.zeros((5, height, width))
    dummy_carry = jnp.zeros((height, width, 16))
    
    carry1, (logits1, val1) = trainer.net.apply(train_state.params, dummy_carry, dummy_obs)
    
    # Save parameters to a temporary file
    os.makedirs("checkpoints_test", exist_ok=True)
    temp_path = "checkpoints_test/test_save.params"
    save_params(train_state.params, temp_path)
    
    # Create a new, fresh trainer instance and load params
    trainer2 = GeneralsPPOTrainer(height=height, width=width, features=16)
    train_state2 = trainer2.init_train_state(jax.random.PRNGKey(101)) # initialized with different key/params
    
    # Load saved params
    restored_params = load_params(train_state2.params, temp_path)
    
    # Run forward pass with restored params
    carry2, (logits2, val2) = trainer2.net.apply(restored_params, dummy_carry, dummy_obs)
    
    # Assert exact array equality
    assert jnp.allclose(carry1, carry2, atol=1e-6), "Hidden state mismatch after param restoration!"
    logits_equal = jax.tree_util.tree_all(jax.tree_util.tree_map(
        lambda left, right: jnp.allclose(left, right, atol=1e-6),
        logits1,
        logits2,
    ))
    assert logits_equal, "Action logits mismatch after param restoration!"
    assert jnp.allclose(val1, val2, atol=1e-6), "State value mismatch after param restoration!"
    
    # Clean up temp file
    if os.path.exists(temp_path):
        os.remove(temp_path)
    if os.path.exists("checkpoints_test"):
        os.rmdir("checkpoints_test")
        
    print("✓ Checkpoint parameter saving & loading consistency verified successfully!")

if __name__ == "__main__":
    test_league_robustness()
