from typing import NamedTuple, Tuple, Dict, Any
import jax
import jax.numpy as jnp
from jax import lax

class State(NamedTuple):
    grid_troops: jnp.ndarray  # (H, W) int32
    grid_owners: jnp.ndarray  # (H, W) int8 (-1: neutral, 0: Player 0, 1: Player 1)
    grid_types: jnp.ndarray   # (H, W) int8 (0: normal, 1: mountain, 2: city, 3: General 0, 4: General 1)
    turn: jnp.ndarray         # int32
    dones: jnp.ndarray        # (2,) bool (dones[0]: Player 0 done, dones[1]: Player 1 done)
    winner: jnp.ndarray       # int8 (-1: none, 0: Player 0, 1: Player 1)
    key: jnp.ndarray          # jax.random.PRNGKey

class JaxGeneralsEnv:
    def __init__(self, height: int = 18, width: int = 18, num_mountains: int = 28, num_cities: int = 12):
        self.height = height
        self.width = width
        self.num_mountains = num_mountains
        self.num_cities = num_cities
        self.grid_size = height * width
        self.win_bonus = 20.0

    def reset(self, key: jnp.ndarray) -> Tuple[State, Dict[int, jnp.ndarray]]:
        key_gen0, key_gen1, key_mountains, key_cities, key_next = jax.random.split(key, 5)
        
        # 1. Choose starting General positions in opposite quadrants to avoid overlap
        # Player 0 in top-left quadrant
        q0_h, q0_w = self.height // 2, self.width // 2
        g0_flat_idx = jax.random.randint(key_gen0, (), 0, q0_h * q0_w)
        g0_r = g0_flat_idx // q0_w
        g0_c = g0_flat_idx % q0_w
        
        # Player 1 in bottom-right quadrant
        g1_flat_idx = jax.random.randint(key_gen1, (), 0, (self.height - q0_h) * (self.width - q0_w))
        g1_r = q0_h + (g1_flat_idx // (self.width - q0_w))
        g1_c = q0_w + (g1_flat_idx % (self.width - q0_w))
        
        g0_idx = g0_r * self.width + g0_c
        g1_idx = g1_r * self.width + g1_c
        
        # 2. Place mountains and cities randomly on the remaining cells
        # Create a boolean mask of available cells (excluding generals)
        available = jnp.ones(self.grid_size, dtype=bool)
        available = available.at[g0_idx].set(False)
        available = available.at[g1_idx].set(False)
        
        # We can use jax.random.choice to select indices
        flat_indices = jnp.arange(self.grid_size)
        probs = jnp.where(available, 1.0, 0.0)
        probs = probs / jnp.sum(probs)
        
        # Sample mountains and cities
        sampled_indices = jax.random.choice(
            key_mountains, 
            flat_indices, 
            shape=(self.num_mountains + self.num_cities,), 
            replace=False, 
            p=probs
        )
        
        mountain_indices = sampled_indices[:self.num_mountains]
        city_indices = sampled_indices[self.num_mountains:]
        
        # Initialize grid structures
        grid_troops = jnp.zeros((self.height, self.width), dtype=jnp.int32)
        grid_owners = jnp.full((self.height, self.width), -1, dtype=jnp.int8)
        grid_types = jnp.zeros((self.height, self.width), dtype=jnp.int8)
        
        # Place Generals (start with 1 troop)
        grid_troops = grid_troops.at[g0_r, g0_c].set(1)
        grid_owners = grid_owners.at[g0_r, g0_c].set(0)
        grid_types = grid_types.at[g0_r, g0_c].set(3)
        
        grid_troops = grid_troops.at[g1_r, g1_c].set(1)
        grid_owners = grid_owners.at[g1_r, g1_c].set(1)
        grid_types = grid_types.at[g1_r, g1_c].set(4)
        
        # Sample actual counts for mountains and cities dynamically at each reset
        key_m_count, key_c_count, key_cities_init = jax.random.split(key_cities, 3)
        active_mountains = jax.random.randint(key_m_count, (), 18, self.num_mountains + 1)
        active_cities = jax.random.randint(key_c_count, (), 8, self.num_cities + 1)
        
        m_active_mask = jnp.arange(self.num_mountains) < active_mountains
        c_active_mask = jnp.arange(self.num_cities) < active_cities
        
        # Place Mountains (impassable, type 1)
        m_r = mountain_indices // self.width
        m_c = mountain_indices % self.width
        m_types = jnp.where(m_active_mask, 1, grid_types[m_r, m_c])
        grid_types = grid_types.at[m_r, m_c].set(m_types)
        
        # Place Cities (neutral, type 2, initial defense 40-50 troops)
        c_r = city_indices // self.width
        c_c = city_indices % self.width
        c_types = jnp.where(c_active_mask, 2, grid_types[c_r, c_c])
        grid_types = grid_types.at[c_r, c_c].set(c_types)
        
        # Random initial defense for each city between 40 and 50
        city_defense = jax.random.randint(key_cities_init, (self.num_cities,), 40, 51)
        c_troops = jnp.where(c_active_mask, city_defense, grid_troops[c_r, c_c])
        grid_troops = grid_troops.at[c_r, c_c].set(c_troops)
        
        state = State(
            grid_troops=grid_troops,
            grid_owners=grid_owners,
            grid_types=grid_types,
            turn=jnp.array(0, dtype=jnp.int32),
            dones=jnp.zeros(2, dtype=bool),
            winner=jnp.array(-1, dtype=jnp.int8),
            key=key_next
        )
        
        return state, self._get_obs(state)

    def step(self, state: State, actions: jnp.ndarray) -> Tuple[State, Dict[int, jnp.ndarray], jnp.ndarray, jnp.ndarray, Dict[str, Any]]:
        """
        Runs one simultaneous game turn in JAX.
        actions: (2, 4) array. 
                 actions[p] = [from_r, from_c, direction, split]
                 direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
                 split: 0=MOVE ALL (except 1), 1=MOVE HALF
        """
        # If game is already done, return current state
        done_flag = state.dones.any()
        
        # Let's perform turn progression if not done
        new_state, step_rewards = lax.cond(
            done_flag,
            lambda s, a: (s, jnp.zeros(2, dtype=jnp.float32)),
            self._run_turn_execution,
            state,
            actions
        )
        
        obs = self._get_obs(new_state)
        
        dones = new_state.dones
        rewards = step_rewards
        
        info = {
            "winner": new_state.winner,
            "turn": new_state.turn
        }
        
        return new_state, obs, rewards, dones, info

    def _run_turn_execution(self, state: State, actions: jnp.ndarray) -> Tuple[State, jnp.ndarray]:
        # 1. Parse actions for Player 0 and Player 1
        a0 = actions[0]
        a1 = actions[1]
        
        # Source coords
        s0_r, s0_c = a0[0], a0[1]
        s1_r, s1_c = a1[0], a1[1]
        
        # Destination coords based on directions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        dr = jnp.array([-1, 1, 0, 0])
        dc = jnp.array([0, 0, -1, 1])
        
        d0_r = s0_r + dr[a0[2]]
        d0_c = s0_c + dc[a0[2]]
        d1_r = s1_r + dr[a1[2]]
        d1_c = s1_c + dc[a1[2]]
        
        # 2. Check Action Validity
        # Bounds check
        def in_bounds(r, c):
            return (r >= 0) & (r < self.height) & (c >= 0) & (c < self.width)
            
        bounds_0 = in_bounds(s0_r, s0_c) & in_bounds(d0_r, d0_c)
        bounds_1 = in_bounds(s1_r, s1_c) & in_bounds(d1_r, d1_c)
        
        # Clamp coordinates to prevent out-of-bounds index errors in JAX (lax will still run them)
        s0_r_cl = jnp.clip(s0_r, 0, self.height - 1)
        s0_c_cl = jnp.clip(s0_c, 0, self.width - 1)
        d0_r_cl = jnp.clip(d0_r, 0, self.height - 1)
        d0_c_cl = jnp.clip(d0_c, 0, self.width - 1)
        
        s1_r_cl = jnp.clip(s1_r, 0, self.height - 1)
        s1_c_cl = jnp.clip(s1_c, 0, self.width - 1)
        d1_r_cl = jnp.clip(d1_r, 0, self.height - 1)
        d1_c_cl = jnp.clip(d1_c, 0, self.width - 1)
        
        # Owner check
        own_0 = state.grid_owners[s0_r_cl, s0_c_cl] == 0
        own_1 = state.grid_owners[s1_r_cl, s1_c_cl] == 1
        
        # Troop check (> 1 required to move)
        troops_0_ok = state.grid_troops[s0_r_cl, s0_c_cl] > 1
        troops_1_ok = state.grid_troops[s1_r_cl, s1_c_cl] > 1
        
        # Destination not mountain check
        dest_not_mountain_0 = state.grid_types[d0_r_cl, d0_c_cl] != 1
        dest_not_mountain_1 = state.grid_types[d1_r_cl, d1_c_cl] != 1
        
        valid_0 = bounds_0 & own_0 & troops_0_ok & dest_not_mountain_0
        valid_1 = bounds_1 & own_1 & troops_1_ok & dest_not_mountain_1
        
        # 3. Calculate moving troop sizes
        t0_total = state.grid_troops[s0_r_cl, s0_c_cl]
        t1_total = state.grid_troops[s1_r_cl, s1_c_cl]
        
        t0_move = jnp.where(a0[3] == 0, t0_total - 1, t0_total // 2)
        t1_move = jnp.where(a1[3] == 0, t1_total - 1, t1_total // 2)
        
        t0_move = jnp.where(valid_0, t0_move, 0)
        t1_move = jnp.where(valid_1, t1_move, 0)
        
        # 4. Deduct moving forces from sources
        grid_troops = state.grid_troops
        grid_troops = grid_troops.at[s0_r_cl, s0_c_cl].subtract(t0_move)
        grid_troops = grid_troops.at[s1_r_cl, s1_c_cl].subtract(t1_move)
        
        # 5. Resolve Head-on Collisions
        # Occurs if player 0 is moving to player 1's source AND player 1 is moving to player 0's source
        head_on = valid_0 & valid_1 & (s0_r_cl == d1_r_cl) & (s0_c_cl == d1_c_cl) & (s1_r_cl == d0_r_cl) & (s1_c_cl == d0_c_cl)
        
        t0_surv = jnp.where(t0_move > t1_move, t0_move - t1_move, 0)
        t1_surv = jnp.where(t1_move > t0_move, t1_move - t0_move, 0)
        
        t0_resolved = jnp.where(head_on, t0_surv, t0_move)
        t1_resolved = jnp.where(head_on, t1_surv, t1_move)
        
        # 6. Apply destination resolution
        # Case A: Same Destination
        same_dest = valid_0 & valid_1 & (d0_r_cl == d1_r_cl) & (d0_c_cl == d1_c_cl)
        
        # We will compute board updates separately for case: same destination and different destinations.
        # Let's create helper variables for the destinations
        grid_owners = state.grid_owners
        grid_types = state.grid_types
        
        # Same destination cell coords
        sd_r, sd_c = d0_r_cl, d0_c_cl
        
        # Same Destination Resolution logic
        sd_owner = grid_owners[sd_r, sd_c]
        sd_troops = grid_troops[sd_r, sd_c]
        
        # If neutral/mountain: first players fight, survivor attacks neutral
        def resolve_neutral_sd():
            # Attacking armies fight
            p0_wins = t0_resolved > t1_resolved
            p1_wins = t1_resolved > t0_resolved
            surv_force = jnp.abs(t0_resolved - t1_resolved)
            
            # Successful capture if surviving force > neutral defense
            cap_ok = surv_force > sd_troops
            new_owner = jnp.where(cap_ok, jnp.where(p0_wins, 0, 1), -1)
            new_troops = jnp.where(cap_ok, surv_force - sd_troops, sd_troops - surv_force)
            return new_owner, new_troops
            
        # If owned by player 0: player 0 defends, player 1 attacks
        def resolve_p0_sd():
            def_force = sd_troops + t0_resolved
            att_force = t1_resolved
            p0_holds = def_force >= att_force
            new_owner = jnp.where(p0_holds, 0, 1)
            new_troops = jnp.where(p0_holds, def_force - att_force, att_force - def_force)
            return new_owner, new_troops
            
        # If owned by player 1: player 1 defends, player 0 attacks
        def resolve_p1_sd():
            def_force = sd_troops + t1_resolved
            att_force = t0_resolved
            p1_holds = def_force >= att_force
            new_owner = jnp.where(p1_holds, 1, 0)
            new_troops = jnp.where(p1_holds, def_force - att_force, att_force - def_force)
            return new_owner, new_troops
            
        sd_new_owner, sd_new_troops = select_sd_resolution(sd_owner, resolve_neutral_sd, resolve_p0_sd, resolve_p1_sd)
        
        # Different Destination Resolution logic
        # Resolve Player 0 separately
        d0_owner = grid_owners[d0_r_cl, d0_c_cl]
        d0_troops = grid_troops[d0_r_cl, d0_c_cl]
        
        p0_diff_new_owner = jnp.where(
            d0_owner == 0,
            0,
            jnp.where(t0_resolved > d0_troops, 0, d0_owner)
        )
        p0_diff_new_troops = jnp.where(
            d0_owner == 0,
            d0_troops + t0_resolved,
            jnp.where(t0_resolved > d0_troops, t0_resolved - d0_troops, d0_troops - t0_resolved)
        )
        
        # Resolve Player 1 separately
        d1_owner = grid_owners[d1_r_cl, d1_c_cl]
        d1_coords_troops = grid_troops[d1_r_cl, d1_c_cl]
        
        p1_diff_new_owner = jnp.where(
            d1_owner == 1,
            1,
            jnp.where(t1_resolved > d1_coords_troops, 1, d1_owner)
        )
        p1_diff_new_troops = jnp.where(
            d1_owner == 1,
            d1_coords_troops + t1_resolved,
            jnp.where(t1_resolved > d1_coords_troops, t1_resolved - d1_coords_troops, d1_coords_troops - t1_resolved)
        )
        
        # 7. Apply the updates back to grid_troops and grid_owners
        # If same_dest is true, we apply sd_new_owner and sd_new_troops to the single cell.
        # Otherwise, we apply diff updates to both destinations.
        grid_owners = jnp.where(
            same_dest,
            grid_owners.at[sd_r, sd_c].set(sd_new_owner),
            grid_owners.at[d0_r_cl, d0_c_cl].set(p0_diff_new_owner).at[d1_r_cl, d1_c_cl].set(p1_diff_new_owner)
        )
        
        grid_troops = jnp.where(
            same_dest,
            grid_troops.at[sd_r, sd_c].set(sd_new_troops),
            grid_troops.at[d0_r_cl, d0_c_cl].set(p0_diff_new_troops).at[d1_r_cl, d1_c_cl].set(p1_diff_new_troops)
        )
        
        # 8. Check for captured Generals
        # If General 0 (type 3) is captured by Player 1, Player 1 wins.
        # If General 1 (type 4) is captured by Player 0, Player 0 wins.
        g0_captured = (grid_types == 3) & (grid_owners == 1)
        g1_captured = (grid_types == 4) & (grid_owners == 0)
        
        g0_cap_any = g0_captured.any()
        g1_cap_any = g1_captured.any()
        
        # If both are captured on the same turn (rare collision), let's say it's a draw, or check troop sizes.
        # Let's say Player 0 wins if g1_cap_any, Player 1 if g0_cap_any.
        dones = state.dones
        winner = state.winner
        
        done_now = g0_cap_any | g1_cap_any
        dones = dones.at[0].set(done_now)
        dones = dones.at[1].set(done_now)
        
        winner = jnp.where(g1_cap_any & ~g0_cap_any, 0, winner)
        winner = jnp.where(g0_cap_any & ~g1_cap_any, 1, winner)
        winner = jnp.where(g0_cap_any & g1_cap_any, -2, winner) # -2 indicates draw
        
        # 9. If a general is captured, transfer all of the loser's tiles/troops to the winner
        # If Player 0 wins (winner == 0): all Player 1 tiles become Player 0 tiles
        # If Player 1 wins (winner == 1): all Player 0 tiles become Player 1 tiles
        grid_owners = jnp.where(
            winner == 0,
            jnp.where(grid_owners == 1, 0, grid_owners),
            grid_owners
        )
        grid_owners = jnp.where(
            winner == 1,
            jnp.where(grid_owners == 0, 1, grid_owners),
            grid_owners
        )
        
        # 10. Troop growth
        # Generals (types 3 and 4) and captured cities (type 2 AND owner >= 0) grow by +1 every turn.
        grow_turn = (grid_types == 3) | (grid_types == 4) | ((grid_types == 2) & (grid_owners >= 0))
        grid_troops = jnp.where(grow_turn & ~done_now, grid_troops + 1, grid_troops)
        
        # All owned tiles grow by +1 every 25 turns (a round)
        turn = state.turn + 1
        grow_round = (turn % 25 == 0) & (grid_owners >= 0)
        grid_troops = jnp.where(grow_round & ~done_now, grid_troops + 1, grid_troops)
        
        # 11. Rewards Calculation
        # Dense rewards based on tile count change
        old_tiles_0 = jnp.sum(state.grid_owners == 0)
        old_tiles_1 = jnp.sum(state.grid_owners == 1)
        new_tiles_0 = jnp.sum(grid_owners == 0)
        new_tiles_1 = jnp.sum(grid_owners == 1)
        
        r0 = 0.01 * (new_tiles_0 - old_tiles_0)
        r1 = 0.01 * (new_tiles_1 - old_tiles_1)
        
        # City Capture Reward: detect if a neutral city was captured
        captured_by_0 = (state.grid_types == 2) & (state.grid_owners == -1) & (grid_owners == 0)
        captured_by_1 = (state.grid_types == 2) & (state.grid_owners == -1) & (grid_owners == 1)
        r0 = r0 + 0.5 * jnp.sum(captured_by_0)
        r1 = r1 + 0.5 * jnp.sum(captured_by_1)
        
        # Reward for winning
        r0 = r0 + jnp.where(winner == 0, self.win_bonus, 0.0)
        r0 = r0 - jnp.where(winner == 1, self.win_bonus, 0.0)
        
        r1 = r1 + jnp.where(winner == 1, self.win_bonus, 0.0)
        r1 = r1 - jnp.where(winner == 0, self.win_bonus, 0.0)
        
        # Time penalty to encourage fast wins
        r0 = r0 - 0.001
        r1 = r1 - 0.001
        
        rewards = jnp.array([r0, r1], dtype=jnp.float32)
        
        new_state = State(
            grid_troops=grid_troops,
            grid_owners=grid_owners,
            grid_types=grid_types,
            turn=turn,
            dones=dones,
            winner=winner,
            key=state.key
        )
        
        return new_state, rewards

    def _get_obs(self, state: State) -> Dict[int, Dict[str, jnp.ndarray]]:
        # Compute Fog of War visibility masks for both players
        vis0 = self._get_visibility_mask(state.grid_owners, 0)
        vis1 = self._get_visibility_mask(state.grid_owners, 1)
        
        # Mask cell types to hide enemy general under Fog of War
        # Player 0: enemy general (type 4) is hidden unless visible
        types_obs0 = jnp.where(
            vis0 | (state.grid_types == 1) | (state.grid_types == 2) | (state.grid_types == 3),
            state.grid_types,
            0
        )
        
        # Player 1: enemy general (type 3) is hidden unless visible
        types_obs1 = jnp.where(
            vis1 | (state.grid_types == 1) | (state.grid_types == 2) | (state.grid_types == 4),
            state.grid_types,
            0
        )
        
        # Construct observations for Player 0
        obs0 = jnp.stack([
            jnp.where(state.grid_owners == 0, state.grid_troops, 0),                       # Own troops
            jnp.where((state.grid_owners == 1) & vis0, state.grid_troops, 0),               # Visible enemy troops
            jnp.where((state.grid_types == 2) & (state.grid_owners == -1) & vis0, state.grid_troops, 0), # Visible neutral city troops
            types_obs0,                                                                    # Masked cell types
            vis0.astype(jnp.int32)                                                         # Visibility mask
        ], axis=0)
        
        # Construct observations for Player 1
        obs1 = jnp.stack([
            jnp.where(state.grid_owners == 1, state.grid_troops, 0),                       # Own troops
            jnp.where((state.grid_owners == 0) & vis1, state.grid_troops, 0),               # Visible enemy troops
            jnp.where((state.grid_types == 2) & (state.grid_owners == -1) & vis1, state.grid_troops, 0), # Visible neutral city troops
            types_obs1,                                                                    # Masked cell types
            vis1.astype(jnp.int32)                                                         # Visibility mask
        ], axis=0)
        
        return {
            0: {
                "observation": obs0,
                "action_mask": self.get_action_mask(state, 0)
            },
            1: {
                "observation": obs1,
                "action_mask": self.get_action_mask(state, 1)
            }
        }

    def _get_visibility_mask(self, grid_owners: jnp.ndarray, player_idx: int) -> jnp.ndarray:
        owned = (grid_owners == player_idx)
        visible = owned
        
        # Shift in 4 directions to mark adjacent cells as visible
        # Shift down (cell below owned cell is visible)
        visible = visible | jnp.pad(owned[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        # Shift up (cell above owned cell is visible)
        visible = visible | jnp.pad(owned[1:, :], ((0, 1), (0, 0)), constant_values=False)
        # Shift right (cell to the right is visible)
        visible = visible | jnp.pad(owned[:, :-1], ((0, 0), (1, 0)), constant_values=False)
        # Shift left (cell to the left is visible)
        visible = visible | jnp.pad(owned[:, 1:], ((0, 0), (0, 1)), constant_values=False)
        
        return visible

    def get_action_mask(self, state: State, player_idx: int) -> jnp.ndarray:
        # Check source cell validity
        valid_start = (state.grid_owners == player_idx) & (state.grid_troops > 1)
        
        # Check neighbor in each direction: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        # Direction 0: UP (r - 1, c)
        dest_up_in_bounds = jnp.arange(self.height)[:, None] > 0
        dest_up_not_mountain = jnp.vstack([jnp.ones((1, self.width), dtype=bool), state.grid_types[:-1, :] != 1])
        valid_up = valid_start & dest_up_in_bounds & dest_up_not_mountain
        
        # Direction 1: DOWN (r + 1, c)
        dest_down_in_bounds = jnp.arange(self.height)[:, None] < self.height - 1
        dest_down_not_mountain = jnp.vstack([state.grid_types[1:, :] != 1, jnp.ones((1, self.width), dtype=bool)])
        valid_down = valid_start & dest_down_in_bounds & dest_down_not_mountain
        
        # Direction 2: LEFT (r, c - 1)
        dest_left_in_bounds = jnp.arange(self.width)[None, :] > 0
        dest_left_not_mountain = jnp.hstack([jnp.ones((self.height, 1), dtype=bool), state.grid_types[:, :-1] != 1])
        valid_left = valid_start & dest_left_in_bounds & dest_left_not_mountain
        
        # Direction 3: RIGHT (r, c + 1)
        dest_right_in_bounds = jnp.arange(self.width)[None, :] < self.width - 1
        dest_right_not_mountain = jnp.hstack([state.grid_types[:, 1:] != 1, jnp.ones((self.height, 1), dtype=bool)])
        valid_right = valid_start & dest_right_in_bounds & dest_right_not_mountain
        
        # Stack directions along new axis
        dir_mask = jnp.stack([valid_up, valid_down, valid_left, valid_right], axis=0) # (4, H, W)
        
        # Transpose to (H, W, 4)
        dir_mask = jnp.transpose(dir_mask, (1, 2, 0))
        
        # Repeat for the split choices (0: move all, 1: move half) to get shape (H, W, 4, 2)
        action_mask = jnp.repeat(dir_mask[:, :, :, None], 2, axis=3)
        return action_mask

# Helper function to resolve same destination using JAX conditional selections
def select_sd_resolution(sd_owner, resolve_neutral_sd, resolve_p0_sd, resolve_p1_sd):
    # Conditionally execute the appropriate resolution code based on the cell owner
    return lax.cond(
        sd_owner == 0,
        lambda _: resolve_p0_sd(),
        lambda _: lax.cond(
            sd_owner == 1,
            lambda __: resolve_p1_sd(),
            lambda __: resolve_neutral_sd(),
            None
        ),
        None
    )
