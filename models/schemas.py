"""
Pydantic schemas for API request/response validation.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class ResetRequest(BaseModel):
    """Request schema for environment reset."""
    difficulty: str = Field(default="medium", description="Difficulty level: easy, medium, hard")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class ResetResponse(BaseModel):
    """Response schema for environment reset."""
    observation: List[float] = Field(description="Initial observation vector")
    info: Dict[str, Any] = Field(description="Initial environment info")


class StepRequest(BaseModel):
    """Request schema for environment step."""
    action: int = Field(description="Action index (0-7)")


class StepResponse(BaseModel):
    """Response schema for environment step."""
    observation: List[float] = Field(description="Next observation vector")
    reward: float = Field(description="Step reward")
    terminated: bool = Field(description="Episode termination flag")
    truncated: bool = Field(description="Episode truncation flag")
    info: Dict[str, Any] = Field(description="Step information")


class StateResponse(BaseModel):
    """Response schema for current state."""
    source_scores: Dict[str, float] = Field(description="Current source threat scores")
    source_confidences: Dict[str, float] = Field(description="Source confidence levels")
    trust_weights: Dict[str, float] = Field(description="Current trust weights")
    suppression_flags: Dict[str, bool] = Field(description="Source suppression status")
    fused_score: float = Field(description="Aggregated threat score")
    final_decision: str = Field(description="Final operational decision")
    conflict: float = Field(description="Inter-source conflict measure")
    uncertainty: float = Field(description="Decision uncertainty measure")
    explanation: str = Field(description="Human-readable explanation")


class TasksResponse(BaseModel):
    """Response schema for available tasks."""
    scenario_types: List[str] = Field(description="Available scenario types")
    difficulty_levels: List[str] = Field(description="Available difficulty levels")
    action_strategies: List[Dict[str, str]] = Field(description="Available trust strategies")


class GraderRequest(BaseModel):
    """Request schema for grading a decision."""
    predicted_decision: str = Field(description="Agent's decision: IGNORE, INVESTIGATE, ESCALATE")
    true_class: str = Field(description="Ground truth class")
    scenario_type: str = Field(description="Scenario type for context")


class GraderResponse(BaseModel):
    """Response schema for grading result."""
    correct: bool = Field(description="Whether decision was correct")
    score: float = Field(description="Numerical score")
    feedback: str = Field(description="Grading feedback")


class InferRequest(BaseModel):
    """Request schema for model inference."""
    observation: List[float] = Field(description="Observation vector")
    model_path: str = Field(default="outputs/best_model.pth", description="Path to model checkpoint")
    deterministic: bool = Field(default=True, description="Use deterministic policy")


class InferResponse(BaseModel):
    """Response schema for model inference."""
    action: int = Field(description="Predicted action index")
    action_name: str = Field(description="Action strategy name")
    probabilities: List[float] = Field(description="Action probability distribution")