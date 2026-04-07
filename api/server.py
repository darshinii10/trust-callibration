"""
FastAPI server with endpoints for environment interaction and inference.
"""

from uuid import uuid4
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from models.schemas import (
    ResetRequest, ResetResponse,
    StepRequest, StepResponse,
    StateResponse, TasksResponse,
    GraderRequest, GraderResponse,
    InferRequest, InferResponse,
)
from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent

app = FastAPI(title="Trust Calibration API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Per-client session storage so a fresh client does NOT inherit old reset state.
# session_id -> {"env": TrustCalibrationEnv, "last_info": dict}
app.state.sessions = {}


def _get_session(request: Request):
    session_id = request.cookies.get("session_id")
    if not session_id:
        return None
    return app.state.sessions.get(session_id)


@app.get("/")
async def root():
    return {"message": "Trust Calibration API is running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "Trust Calibration API"}


@app.post("/reset", response_model=ResetResponse)
async def reset_environment(response: Response, request: Optional[ResetRequest] = None):
    try:
        difficulty = request.difficulty if request else "medium"
        seed = request.seed if request else None

        env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
        observation, info = env.reset(seed=seed)

        session_id = str(uuid4())
        app.state.sessions[session_id] = {
            "env": env,
            "last_info": info,
        }

        response.set_cookie("session_id", session_id)

        return ResetResponse(
            observation=observation.tolist() if hasattr(observation, "tolist") else observation,
            info=info,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step", response_model=StepResponse)
async def step_environment(request: StepRequest, http_request: Request):
    session = _get_session(http_request)
    if session is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")

    try:
        observation, reward, terminated, truncated, info = session["env"].step(request.action)
        session["last_info"] = info

        return StepResponse(
            observation=observation.tolist() if hasattr(observation, "tolist") else observation,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state", response_model=StateResponse)
async def get_state(http_request: Request):
    session = _get_session(http_request)
    if session is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")

    try:
        info = session["last_info"]

        return StateResponse(
            source_scores=info.get("source_scores", {}),
            source_confidences=info.get("source_confidences", {}),
            trust_weights=info.get("trust_weights", {}),
            suppression_flags=info.get("suppression_flags", {}),
            fused_score=float(info.get("fused_score", 0.0)),
            final_decision=info.get("decision", "UNKNOWN"),
            conflict=float(info.get("conflict", 0.0)),
            uncertainty=float(info.get("uncertainty", 0.0)),
            explanation=info.get("explanation", ""),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tasks", response_model=TasksResponse)
async def get_tasks():
    scenario_types = [
        "clean_consensus",
        "moderate_disagreement",
        "adversarial_feed",
        "delayed_evidence",
        "false_positive_cascade",
        "hidden_threat",
        "noisy_benign",
        "ambiguous_mixed",
    ]

    difficulty_levels = ["easy", "medium", "hard"]

    action_strategies = [
        {"id": "0", "name": "Balanced", "description": "Equal trust across all sources"},
        {"id": "1", "name": "Trust Detectors", "description": "Favor anomaly_detector and network_monitor"},
        {"id": "2", "name": "Trust Rules", "description": "Favor rule_engine"},
        {"id": "3", "name": "Suppress Unreliable", "description": "Zero out unreliable_feed"},
        {"id": "4", "name": "Conservative", "description": "Bias toward INVESTIGATE"},
        {"id": "5", "name": "Aggressive", "description": "Bias toward ESCALATE"},
        {"id": "6", "name": "Defensive", "description": "High threshold for escalation"},
        {"id": "7", "name": "Evidence-Driven", "description": "Weight by confidence"},
    ]

    return TasksResponse(
        scenario_types=scenario_types,
        difficulty_levels=difficulty_levels,
        action_strategies=action_strategies,
    )


@app.post("/grader", response_model=GraderResponse)
async def grade_decision(request: GraderRequest):
    try:
        correct = request.predicted_decision == request.true_class

        if correct:
            score = 1.0
            feedback = f"Correct! {request.predicted_decision} matches ground truth."
        elif request.predicted_decision == "INVESTIGATE":
            score = 0.6
            feedback = (
                f"Partially correct. INVESTIGATE is a cautious intermediate action, "
                f"but true class is {request.true_class}."
            )
        else:
            score = 0.0
            feedback = (
                f"Incorrect. Predicted {request.predicted_decision}, "
                f"but true class is {request.true_class}."
            )

        if request.scenario_type == "adversarial_feed":
            feedback += " (Adversarial scenario - unreliable feed was misleading)"
        elif request.scenario_type == "ambiguous_mixed":
            feedback += " (Ambiguous scenario - high uncertainty expected)"

        return GraderResponse(
            correct=correct,
            score=score,
            feedback=feedback,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/infer", response_model=InferResponse)
async def run_inference(request: InferRequest):
    try:
        model_path = Path(request.model_path)
        if not model_path.exists():
            raise HTTPException(status_code=404, detail=f"Model not found at {request.model_path}")

        observation = np.array(request.observation, dtype=np.float32)

        agent = PPOAgent(
            observation_dim=len(observation),
            action_dim=8,
            hidden_dim=128,
        )
        agent.load(str(model_path))
        agent.eval_mode()

        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
            action_logits, _ = agent.network(obs_tensor)
            action_probs = torch.softmax(action_logits, dim=-1)

            if request.deterministic:
                action = torch.argmax(action_probs, dim=-1).item()
            else:
                action_dist = torch.distributions.Categorical(action_probs)
                action = action_dist.sample().item()

            probabilities = action_probs.squeeze().tolist()

        action_names = TrustCalibrationEnv.ACTION_NAMES

        return InferResponse(
            action=int(action),
            action_name=action_names[action],
            probabilities=probabilities,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
