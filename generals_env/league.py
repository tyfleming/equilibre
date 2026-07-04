import json
import os
from typing import Dict, List, Any

class LeagueManager:
    def __init__(self, stats_path: str = "league_stats.json"):
        self.stats_path = stats_path
        self.stats = {
            "elos": {
                "MainAgent": 1000.0,
                "MainExploiter": 1000.0,
                "LeagueExploiter": 1000.0
            },
            "history": [
                {
                    "step": 0,
                    "elos": {
                        "MainAgent": 1000.0,
                        "MainExploiter": 1000.0,
                        "LeagueExploiter": 1000.0
                    }
                }
            ],
            "matches": []   # List of match logs
        }
        self.load_stats()

    def load_stats(self):
        if os.path.exists(self.stats_path):
            try:
                with open(self.stats_path, "r") as f:
                    self.stats = json.load(f)
            except Exception as e:
                print(f"Error loading stats file: {e}. Reinitializing.")
                self.save_stats()
        else:
            self.save_stats()

    def save_stats(self):
        # Ensure dir exists
        directory = os.path.dirname(self.stats_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.stats_path, "w") as f:
            json.dump(self.stats, f, indent=2)

    def get_elo(self, agent_name: str) -> float:
        return self.stats["elos"].get(agent_name, 1000.0)

    def register_checkpoint(self, checkpoint_name: str, elo_init: float = 1000.0):
        if checkpoint_name not in self.stats["elos"]:
            self.stats["elos"][checkpoint_name] = elo_init
            self.save_stats()

    def update_elos(self, p0_name: str, p1_name: str, score0: float, step: int = 0, K: float = 32.0):
        """
        score0: 1.0 if Player 0 wins, 0.5 for draw, 0.0 if Player 1 wins.
        """
        r0 = self.get_elo(p0_name)
        r1 = self.get_elo(p1_name)
        
        # Expected scores
        e0 = 1.0 / (1.0 + 10.0 ** ((r1 - r0) / 400.0))
        e1 = 1.0 / (1.0 + 10.0 ** ((r0 - r1) / 400.0))
        
        # Actual scores
        s0 = score0
        s1 = 1.0 - score0
        
        # New ELOS
        r0_new = r0 + K * (s0 - e0)
        r1_new = r1 + K * (s1 - e1)
        
        # Save ELOs
        self.stats["elos"][p0_name] = round(r0_new, 1)
        self.stats["elos"][p1_name] = round(r1_new, 1)
        
        # Record history snapshot with the actual training step
        self.stats["history"].append({
            "step": step,
            "elos": {name: val for name, val in self.stats["elos"].items()}
        })
        self.save_stats()

    def log_match(self, p0_name: str, p1_name: str, winner: int, turns: int, p0_troops: int, p1_troops: int):
        """
        winner: 0 for Player 0, 1 for Player 1, -2 for draw.
        """
        match_log = {
            "p0": p0_name,
            "p1": p1_name,
            "p0_elo": self.get_elo(p0_name),
            "p1_elo": self.get_elo(p1_name),
            "winner": winner,
            "turns": turns,
            "p0_troops": p0_troops,
            "p1_troops": p1_troops
        }
        self.stats["matches"].append(match_log)
        
        # Limit matches to last 100 to keep JSON size lightweight
        if len(self.stats["matches"]) > 100:
            self.stats["matches"] = self.stats["matches"][-100:]
            
        self.save_stats()

    def log_training_step(self, step: int, loss_m: float, loss_e: float, loss_l: float, rew_m: float, rew_e: float, rew_l: float):
        if "training_logs" not in self.stats:
            self.stats["training_logs"] = []
        self.stats["training_logs"].append({
            "step": step,
            "loss_m": round(float(loss_m), 4),
            "loss_e": round(float(loss_e), 4),
            "loss_l": round(float(loss_l), 4),
            "rew_m": round(float(rew_m), 4),
            "rew_e": round(float(rew_e), 4),
            "rew_l": round(float(rew_l), 4)
        })
        
        # Limit logs to last 1000 items
        if len(self.stats["training_logs"]) > 1000:
            self.stats["training_logs"] = self.stats["training_logs"][-1000:]
            
        self.save_stats()
