import numpy as np

class HeuristicBot:
    def __init__(self, player_idx: int):
        self.player_idx = player_idx

    def act(self, obs: dict) -> np.ndarray:
        """
        Choose an action based on the observation dict:
        obs["observation"] has shape (5, H, W)
          Channel 0: Own troops
          Channel 1: Visible enemy troops
          Channel 2: Visible neutral city troops
          Channel 3: Cell types (0: normal, 1: mountain, 2: city, 3: General 0, 4: General 1)
          Channel 4: Visibility mask
        obs["action_mask"] has shape (H, W, 4, 2)
        """
        observation = np.array(obs["observation"])
        action_mask = np.array(obs["action_mask"])
        
        c_own_troops = observation[0]
        c_enemy_troops = observation[1]
        c_city_troops = observation[2]
        c_types = observation[3]
        
        H, W = c_own_troops.shape
        
        # 1. Check if we see the enemy general
        enemy_general_type = 3 if self.player_idx == 1 else 4
        enemy_gen_coords = np.argwhere(c_types == enemy_general_type)
        
        # 2. Get all of our cells that have valid actions (action_mask is True for at least one direction/split)
        valid_cells = []
        for r in range(H):
            for c in range(W):
                if action_mask[r, c].any():
                    valid_cells.append((r, c))
                    
        if not valid_cells:
            # No valid actions available (should be impossible unless completely wiped out, but return default no-op)
            return np.array([0, 0, 0, 0], dtype=np.int32)
            
        # 3. Find our best source cells and directions
        best_cell = None
        best_dir = None
        best_score = -999999.0
        
        for r, c in valid_cells:
            troops = c_own_troops[r, c]
            
            # Look at the 4 directions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
            dr = [-1, 1, 0, 0]
            dc = [0, 0, -1, 1]
            
            for d in range(4):
                if not action_mask[r, c, d, 0]:
                    continue
                    
                tr, tc = r + dr[d], c + dc[d]
                
                # Compute a score for moving from (r,c) to (tr,tc)
                score = 0.0
                
                # Prefer moving large stacks
                score += troops * 0.1
                
                # Check destination
                is_neutral = (c_own_troops[tr, tc] == 0) & (c_enemy_troops[tr, tc] == 0) & (c_city_troops[tr, tc] == 0) & (c_types[tr, tc] != enemy_general_type)
                is_city = (c_types[tr, tc] == 2) & (c_own_troops[tr, tc] == 0)
                is_enemy = c_enemy_troops[tr, tc] > 0
                
                if is_neutral:
                    # Capturing neutral tiles is good, especially early on
                    score += 10.0
                elif is_city:
                    # If we can capture the city, it is highly prioritized
                    city_troops = c_city_troops[tr, tc]
                    if troops - 1 > city_troops:
                        score += 100.0 + (50 - city_troops)
                    else:
                        score -= 5.0 # Don't attack cities we can't capture
                elif is_enemy:
                    # If we can capture enemy tiles
                    enemy_troops = c_enemy_troops[tr, tc]
                    if troops - 1 > enemy_troops:
                        score += 30.0 + enemy_troops
                    else:
                        score -= 2.0
                
                # If we see enemy general, head towards it (independent of destination type)
                if enemy_gen_coords.size > 0:
                    eg_r, eg_c = enemy_gen_coords[0]
                    curr_dist = abs(r - eg_r) + abs(c - eg_c)
                    next_dist = abs(tr - eg_r) + abs(tc - eg_c)
                    if next_dist < curr_dist:
                        score += 50.0 # Prioritize moving towards enemy general
                
                # Add tiny random noise to break ties
                score += np.random.uniform(-0.1, 0.1)
                
                if score > best_score:
                    best_score = score
                    best_cell = (r, c)
                    best_dir = d
                    
        if best_cell is None:
            # Fallback to first valid move
            r, c = valid_cells[0]
            for d in range(4):
                if action_mask[r, c, d, 0]:
                    return np.array([r, c, d, 0], dtype=np.int32)
                    
        return np.array([best_cell[0], best_cell[1], best_dir, 0], dtype=np.int32)

