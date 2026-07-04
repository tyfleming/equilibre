import json
import os
import random
import copy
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
            "matches": [],  # List of match logs
            "payoffs": {},
            "agents": {},
            "snapshots": {},
            "lifecycle_events": [],
            "seat_results": {
                "games": 0, "player0_wins": 0, "player1_wins": 0,
                "draws": 0, "total_turns": 0,
            },
            "opponent_exposure": {},
        }
        self.load_stats()

    def load_stats(self):
        if os.path.exists(self.stats_path):
            try:
                with open(self.stats_path, "r") as f:
                    self.stats = json.load(f)
                self.stats.setdefault("payoffs", {})
                self.stats.setdefault("matches", [])
                self.stats.setdefault("history", [])
                self.stats.setdefault("training_logs", [])
                self.stats.setdefault("agents", {})
                self.stats.setdefault("snapshots", {})
                self.stats.setdefault("lifecycle_events", [])
                self.stats.setdefault("seat_results", {
                    "games": 0, "player0_wins": 0, "player1_wins": 0,
                    "draws": 0, "total_turns": 0,
                })
                self.stats.setdefault("opponent_exposure", {})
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

    def register_agent(
        self, name: str, role: str, step: int = 0, parent: str = None
    ):
        agent = self.stats.setdefault("agents", {}).setdefault(name, {})
        agent.setdefault("role", role)
        agent.setdefault("generation", 0)
        agent.setdefault("last_reset_step", step)
        agent.setdefault("parent", parent)
        if parent is not None and agent.get("parent") is None:
            agent["parent"] = parent
        agent["status"] = "active"
        self.stats.setdefault("elos", {}).setdefault(name, 1000.0)
        self.save_stats()

    def register_checkpoint(
        self,
        checkpoint_name: str,
        elo_init: float = 1000.0,
        parent: str = None,
        role: str = "historical",
        step: int = 0,
        generation: int = 0,
    ):
        if checkpoint_name not in self.stats["elos"]:
            self.stats["elos"][checkpoint_name] = elo_init
        snapshot = self.stats.setdefault("snapshots", {}).setdefault(
            checkpoint_name,
            {
                "parent": parent,
                "role": role,
                "step": step,
                "generation": generation,
            },
        )
        if parent is not None and snapshot.get("parent") is None:
            snapshot["parent"] = parent
        snapshot.setdefault("role", role)
        snapshot.setdefault("step", step)
        snapshot.setdefault("generation", generation)
        self.save_stats()

    def retire_agent(
        self, name: str, snapshot_name: str, step: int, reason: str
    ):
        if name not in self.stats.get("agents", {}):
            raise KeyError(f"Unknown active agent: {name}")
        agent = self.stats["agents"][name]
        old_generation = int(agent.get("generation", 0))
        generation_age = step - int(agent.get("last_reset_step", 0))
        retired_elo = self.get_elo(name)
        payoffs = self.stats.setdefault("payoffs", {})
        retired_payoffs = copy.deepcopy(payoffs.get(name, {}))
        self.register_checkpoint(
            snapshot_name,
            elo_init=retired_elo,
            parent=name,
            role=agent["role"],
            step=step,
            generation=old_generation,
        )
        agent["generation"] = old_generation + 1
        agent["last_reset_step"] = step
        payoffs[snapshot_name] = retired_payoffs
        for opponent, opponent_records in list(payoffs.items()):
            if opponent == name:
                continue
            if name in opponent_records:
                opponent_records[snapshot_name] = copy.deepcopy(
                    opponent_records[name]
                )
                del opponent_records[name]
        payoffs[name] = {}
        parent = agent.get("parent")
        if parent:
            self.stats["elos"][name] = self.get_elo(parent)
        self.stats.setdefault("lifecycle_events", []).append({
            "type": "retire_and_reset",
            "agent": name,
            "snapshot": snapshot_name,
            "step": step,
            "reason": reason,
            "generation": old_generation,
            "retired_elo": retired_elo,
            "age_steps": generation_age,
            "evaluated_games": sum(
                int(record.get("games", 0))
                for record in retired_payoffs.values()
            ),
        })
        self.save_stats()

    def retirement_decision(
        self,
        name: str,
        opponents: List[str],
        threshold: float,
        min_games: int,
        current_step: int,
        max_steps: int,
    ):
        """Return whether an exploiter should snapshot and reset."""
        if name not in self.stats.get("agents", {}):
            return False, "unregistered"
        records = [
            self.stats.get("payoffs", {}).get(name, {}).get(opponent)
            for opponent in opponents
        ]
        games = sum(int(record["games"]) for record in records if record)
        score = sum(float(record["score"]) for record in records if record)
        if games >= min_games and score / games >= threshold:
            return True, f"win_rate={score / games:.3f} over {games} games"
        age = current_step - int(
            self.stats["agents"][name].get("last_reset_step", 0)
        )
        if max_steps > 0 and age >= max_steps:
            return True, f"max_age={age}"
        return False, f"games={games},age={age}"

    def build_evaluation_schedule(
        self,
        active: List[str],
        historical: List[str],
        rng: random.Random,
        max_historical: int = 4,
    ):
        """Active round robin plus active-versus-history payoff coverage."""
        schedule = [
            (active[i], active[j])
            for i in range(len(active))
            for j in range(i + 1, len(active))
        ]
        history = list(dict.fromkeys(historical))
        if max_historical >= 0 and len(history) > max_historical:
            history = rng.sample(history, max_historical)
        schedule.extend(
            (agent, snapshot) for agent in active for snapshot in history
        )
        return schedule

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
        self.record_payoff(p0_name, p1_name, score0)
        
        # Record history snapshot with the actual training step
        self.stats["history"].append({
            "step": step,
            "elos": {name: val for name, val in self.stats["elos"].items()}
        })
        self.save_stats()

    def record_payoff(self, player: str, opponent: str, score: float):
        """Update directional empirical payoffs used by PFSP sampling."""
        payoffs = self.stats.setdefault("payoffs", {})
        for left, right, result in (
            (player, opponent, score),
            (opponent, player, 1.0 - score),
        ):
            matchup = payoffs.setdefault(left, {}).setdefault(
                right, {"games": 0, "score": 0.0}
            )
            matchup["games"] += 1
            matchup["score"] += float(result)

    def get_win_rate(self, player: str, opponent: str) -> float:
        matchup = self.stats.get("payoffs", {}).get(player, {}).get(opponent)
        if not matchup or matchup["games"] == 0:
            return 0.5
        return float(matchup["score"]) / int(matchup["games"])

    def sample_pfsp(
        self,
        player: str,
        candidates: List[str],
        rng: random.Random,
        exponent: float = 2.0,
    ) -> str:
        """Prioritized fictitious self-play: prefer opponents not yet beaten."""
        if not candidates:
            raise ValueError("PFSP requires at least one opponent")
        weights = [
            max(1e-3, 1.0 - self.get_win_rate(player, name)) ** exponent
            for name in candidates
        ]
        return rng.choices(candidates, weights=weights, k=1)[0]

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
        seats = self.stats.setdefault("seat_results", {
            "games": 0, "player0_wins": 0, "player1_wins": 0,
            "draws": 0, "total_turns": 0,
        })
        seats["games"] += 1
        seats["total_turns"] += int(turns)
        if winner == 0:
            seats["player0_wins"] += 1
        elif winner == 1:
            seats["player1_wins"] += 1
        else:
            seats["draws"] += 1
        
        # Limit matches to last 100 to keep JSON size lightweight
        if len(self.stats["matches"]) > 100:
            self.stats["matches"] = self.stats["matches"][-100:]
            
        self.save_stats()

    def log_training_step(
        self, step: int, loss_m: float, loss_e: float, loss_l: float,
        rew_m: float, rew_e: float, rew_l: float,
        metrics: Dict[str, Any] = None,
        opponents: Dict[str, str] = None,
        generations: Dict[str, int] = None,
    ):
        if "training_logs" not in self.stats:
            self.stats["training_logs"] = []
        entry = {
            "step": step,
            "loss_m": round(float(loss_m), 4),
            "loss_e": round(float(loss_e), 4),
            "loss_l": round(float(loss_l), 4),
            "rew_m": round(float(rew_m), 4),
            "rew_e": round(float(rew_e), 4),
            "rew_l": round(float(rew_l), 4),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        if opponents is not None:
            entry["opponents"] = opponents
            exposure = self.stats.setdefault("opponent_exposure", {})
            for learner, opponent in opponents.items():
                learner_counts = exposure.setdefault(learner, {})
                learner_counts[opponent] = learner_counts.get(opponent, 0) + 1
        if generations is not None:
            entry["generations"] = generations
        self.stats["training_logs"].append(entry)
        
        # Limit logs to last 1000 items
        if len(self.stats["training_logs"]) > 1000:
            self.stats["training_logs"] = self.stats["training_logs"][-1000:]
            
        self.save_stats()
