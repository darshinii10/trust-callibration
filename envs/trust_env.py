"""
Main Trust Calibration Environment.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional

from envs.signal_generator import SignalGenerator
from envs.trust_dynamics import TrustDynamics
from envs.aggregator import EvidenceAggregator
from envs.reward_engine import RewardEngine
from envs.scenario_bank import ScenarioBank
from envs.conflict_analyzer import ConflictAnalyzer
from envs.uncertainty import UncertaintyEstimator
from envs.explainer import DecisionExplainer


class TrustCalibrationEnv(gym.Env):
    """
    Trust Calibration Environment for Multi-Source Threat Decision-Making.
    
    Agent learns to calibrate trust across noisy, delayed, conflicting,
    and adversarial information sources to make operational decisions.
    """
    
    metadata = {"render_modes": ["human"]}
    
    # Action space: 8 trust calibration strategies
    ACTION_NAMES = [
        "Balanced",
        "Trust Detectors",
        "Trust Rules",
        "Suppress Unreliable",
        "Conservative",
        "Aggressive",
        "Defensive",
        "Evidence-Driven"
    ]
    
    # Decision space
    DECISIONS = ["IGNORE", "INVESTIGATE", "ESCALATE"]
    
    def __init__(self, difficulty: str = "medium", max_steps: int = 20, render_mode: Optional[str] = None):
        """
        Initialize environment.
        
        Args:
            difficulty: Difficulty level (easy, medium, hard)
            max_steps: Maximum steps per episode
            render_mode: Rendering mode
        """
        super().__init__()
        
        self.difficulty = difficulty
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Observation space: 27-dimensional continuous vector
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(27,), dtype=np.float32
        )
        
        # Action space: 8 discrete trust strategies
        self.action_space = spaces.Discrete(8)
        
        # Initialize subsystems
        self.scenario_bank = ScenarioBank()
        self.signal_generator = SignalGenerator()
        self.trust_dynamics = TrustDynamics()
        self.aggregator = EvidenceAggregator()
        self.conflict_analyzer = ConflictAnalyzer()
        self.uncertainty_estimator = UncertaintyEstimator()
        self.reward_engine = RewardEngine()
        self.explainer = DecisionExplainer()
        
        # Episode state
        self.current_step = 0
        self.current_scenario = None
        self.decision_history = []
        self.episode_rewards = []
        self.recent_errors = 0  # Track recent consecutive wrong decisions
        
        # Seeding
        self._np_random = np.random.RandomState()
        self._last_seed = None
    
    def seed(self, seed: Optional[int] = None):
        """Set random seed for reproducibility."""
        self._last_seed = seed
        self._np_random = np.random.RandomState(seed)
        self.scenario_bank.seed(seed)
        self.signal_generator.seed(seed)
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.
        
        Returns:
            observation: Initial observation vector
            info: Initial info dict
        """
        super().reset(seed=seed)
        
        if seed is not None:
            self.seed(seed)
        elif self._last_seed is not None:
            self.seed(self._last_seed)
        else:
            self.seed()
        
        # Sample new scenario
        self.current_scenario = self.scenario_bank.sample_scenario(self.difficulty)
        
        # Reset subsystems
        self.trust_dynamics.reset()
        self.decision_history = []
        self.episode_rewards = []
        self.current_step = 0
        self.recent_errors = 0
        
        # Generate initial signals
        signals = self.signal_generator.generate(
            scenario=self.current_scenario,
            step=self.current_step,
            trust_state=self.trust_dynamics.get_state()
        )
        
        # Compute initial observation
        observation = self._build_observation(signals)
        
        info = {
            "scenario_type": self.current_scenario["type"],
            "difficulty": self.difficulty,
            "true_class": self.current_scenario["true_class"],
            "step": self.current_step
        }
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one environment step.
        
        Args:
            action: Trust calibration strategy index (0-7)
        
        Returns:
            observation: Next observation vector
            reward: Step reward
            terminated: Episode termination flag
            truncated: Episode truncation flag
            info: Step information dict
        """
        self.current_step += 1
        
        # Generate signals for current step
        signals = self.signal_generator.generate(
            scenario=self.current_scenario,
            step=self.current_step,
            trust_state=self.trust_dynamics.get_state()
        )
        
        # Apply trust calibration strategy
        trust_update = self._apply_trust_strategy(action, signals)
        self.trust_dynamics.update(trust_update, signals)
        
        # Aggregate evidence
        trust_state = self.trust_dynamics.get_state()
        fused_result = self.aggregator.aggregate(signals, trust_state, action)
        
        # Make final decision
        final_decision = fused_result["decision"]
        
        # Analyze conflict and uncertainty
        conflict = self.conflict_analyzer.compute(signals, trust_state)
        uncertainty = self.uncertainty_estimator.compute(signals, fused_result, trust_state)
        
        # Track cascade risk (consecutive errors)
        decision_correct = (final_decision == self.current_scenario["true_class"])
        if not decision_correct:
            self.recent_errors += 1
        else:
            self.recent_errors = max(0, self.recent_errors - 1)
        
        # Compute reward
        reward_info = {
            "decision": final_decision,
            "true_class": self.current_scenario["true_class"],
            "fused_score": fused_result["fused_score"],
            "conflict": conflict,
            "uncertainty": uncertainty,
            "trust_state": trust_state,
            "action": action,
            "scenario_type": self.current_scenario["type"],
            "step": self.current_step,
            "cascade_risk": min(self.recent_errors * 0.1, 0.3)  # Bounded cascade penalty
        }
        
        reward, reward_breakdown = self.reward_engine.compute(reward_info, signals)
        
        # Apply small cascade penalty if errors accumulate
        if self.recent_errors >= 2:
            cascade_penalty = -reward_info["cascade_risk"]
            reward += cascade_penalty
            reward_breakdown["cascade_penalty"] = cascade_penalty
        
        self.episode_rewards.append(reward)
        
        # Update decision history
        self.decision_history.append(final_decision)
        
        # Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # Add episode bonus if terminated
        if terminated:
            episode_bonus = self.reward_engine.compute_episode_bonus(
                self.episode_rewards,
                self.decision_history,
                self.current_scenario
            )
            reward += episode_bonus
            reward_breakdown["episode_bonus"] = episode_bonus
        
        # Build next observation
        observation = self._build_observation(signals)
        
        # Generate explanation
        explanation = self.explainer.explain(
            signals=signals,
            trust_state=trust_state,
            fused_result=fused_result,
            action=action,
            action_name=self.ACTION_NAMES[action],
            conflict=conflict,
            uncertainty=uncertainty,
            final_decision=final_decision
        )
        
        # Compile info
        info = {
            "decision": final_decision,
            "true_class": self.current_scenario["true_class"],
            "decision_correct": decision_correct,
            "fused_score": fused_result["fused_score"],
            "conflict": conflict,
            "uncertainty": uncertainty,
            "action_name": self.ACTION_NAMES[action],
            "explanation": explanation,
            "reward_breakdown": reward_breakdown,
            "scenario_type": self.current_scenario["type"],
            "step": self.current_step,
            "false_escalation": (final_decision == "ESCALATE" and self.current_scenario["true_class"] != "ESCALATE"),
            "missed_threat": (final_decision == "IGNORE" and self.current_scenario["true_class"] == "ESCALATE"),
            "source_scores": signals["scores"],
            "source_confidences": signals["confidences"],
            "trust_weights": trust_state["weights"],
            "suppression_flags": trust_state["suppressed"],
            "ensemble_score": fused_result.get("ensemble_score", 0.0)
        }
        
        return observation, reward, terminated, truncated, info
    
    def _apply_trust_strategy(self, action: int, signals: Dict) -> Dict:
        """
        Apply trust calibration strategy based on action.
        
        Args:
            action: Trust strategy index
            signals: Current signals from sources
        
        Returns:
            trust_update: Dictionary with weight updates and suppression flags
        """
        sources = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
        
        if action == 0:  # Balanced
            weights = {s: 0.25 for s in sources}
            suppress = {s: False for s in sources}
        
        elif action == 1:  # Trust Detectors
            weights = {
                "anomaly_detector": 0.35,
                "network_monitor": 0.35,
                "rule_engine": 0.20,
                "unreliable_feed": 0.10
            }
            suppress = {s: False for s in sources}
        
        elif action == 2:  # Trust Rules
            weights = {
                "anomaly_detector": 0.15,
                "network_monitor": 0.15,
                "rule_engine": 0.60,
                "unreliable_feed": 0.10
            }
            suppress = {s: False for s in sources}
        
        elif action == 3:  # Suppress Unreliable
            weights = {
                "anomaly_detector": 0.35,
                "network_monitor": 0.30,
                "rule_engine": 0.35,
                "unreliable_feed": 0.00
            }
            suppress = {
                "anomaly_detector": False,
                "network_monitor": False,
                "rule_engine": False,
                "unreliable_feed": True
            }
        
        elif action == 4:  # Conservative
            weights = {
                "anomaly_detector": 0.20,
                "network_monitor": 0.25,
                "rule_engine": 0.45,
                "unreliable_feed": 0.10
            }
            suppress = {s: False for s in sources}
        
        elif action == 5:  # Aggressive
            weights = {
                "anomaly_detector": 0.40,
                "network_monitor": 0.30,
                "rule_engine": 0.20,
                "unreliable_feed": 0.10
            }
            suppress = {s: False for s in sources}
        
        elif action == 6:  # Defensive
            weights = {
                "anomaly_detector": 0.15,
                "network_monitor": 0.20,
                "rule_engine": 0.55,
                "unreliable_feed": 0.10
            }
            suppress = {s: False for s in sources}
        
        elif action == 7:  # Evidence-Driven
            confidences = signals["confidences"]
            total_conf = sum(confidences.values()) + 1e-8
            weights = {s: confidences[s] / total_conf for s in sources}
            suppress = {s: False for s in sources}
        
        else:
            raise ValueError(f"Invalid action: {action}")
        
        return {"weights": weights, "suppress": suppress}
    
    def _build_observation(self, signals: Dict) -> np.ndarray:
        """
        Build observation vector from current state.
        """
        sources = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
        trust_state = self.trust_dynamics.get_state()
        
        scores = [signals["scores"][s] for s in sources]
        confidences = [signals["confidences"][s] for s in sources]
        weights = [trust_state["weights"][s] for s in sources]
        suppressed = [1.0 if trust_state["suppressed"][s] else 0.0 for s in sources]
        reliability = [trust_state["reliability"][s] for s in sources]
        
        conflict = self.conflict_analyzer.compute(signals, trust_state)
        uncertainty = self.uncertainty_estimator.compute(signals, {"fused_score": np.mean(scores)}, trust_state)
        
        decision_emb = [0.0, 0.0, 0.0]
        if self.decision_history:
            last_dec = self.decision_history[-1]
            if last_dec in self.DECISIONS:
                decision_emb[self.DECISIONS.index(last_dec)] = 1.0
        
        difficulty_map = {"easy": 0.33, "medium": 0.66, "hard": 1.0}
        difficulty_val = difficulty_map[self.difficulty]
        step_norm = self.current_step / self.max_steps
        
        observation = np.array(
            scores + confidences + weights + suppressed + reliability +
            [conflict, uncertainty] + decision_emb + [difficulty_val, step_norm],
            dtype=np.float32
        )
        
        return observation
    
    def render(self):
        """Render environment state (optional)."""
        if self.render_mode == "human":
            print(f"\n=== Step {self.current_step} ===")
            print(f"Scenario: {self.current_scenario['type']}")
            print(f"True Class: {self.current_scenario['true_class']}")
            if self.decision_history:
                print(f"Last Decision: {self.decision_history[-1]}")
    
    def close(self):
        """Clean up resources."""
        pass