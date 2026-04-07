"""
Tests for FastAPI server.
"""

import pytest
from fastapi.testclient import TestClient
from api.server import app


client = TestClient(app)


def test_health_check():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_reset_endpoint():
    """Test environment reset endpoint."""
    response = client.post("/reset", json={
        "difficulty": "medium",
        "seed": 42
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "observation" in data
    assert "info" in data
    assert len(data["observation"]) == 27


def test_step_endpoint():
    """Test environment step endpoint."""
    # Reset first
    client.post("/reset", json={"difficulty": "medium", "seed": 42})
    
    # Step
    response = client.post("/step", json={"action": 0})
    
    assert response.status_code == 200
    data = response.json()
    assert "observation" in data
    assert "reward" in data
    assert "terminated" in data
    assert "truncated" in data
    assert "info" in data


def test_state_endpoint():
    """Test state retrieval endpoint."""
    # Reset first
    client.post("/reset", json={"difficulty": "medium", "seed": 42})
    client.post("/step", json={"action": 0})
    
    # Get state
    response = client.get("/state")
    
    assert response.status_code == 200
    data = response.json()
    assert "source_scores" in data
    assert "trust_weights" in data
    assert "final_decision" in data


def test_tasks_endpoint():
    """Test tasks endpoint."""
    response = client.get("/tasks")
    
    assert response.status_code == 200
    data = response.json()
    assert "scenario_types" in data
    assert "difficulty_levels" in data
    assert "action_strategies" in data
    assert len(data["action_strategies"]) == 8


def test_grader_endpoint():
    """Test grader endpoint."""
    response = client.post("/grader", json={
        "predicted_decision": "ESCALATE",
        "true_class": "ESCALATE",
        "scenario_type": "clean_consensus"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["correct"] == True
    assert data["score"] == 1.0
    
    # Test incorrect
    response = client.post("/grader", json={
        "predicted_decision": "IGNORE",
        "true_class": "ESCALATE",
        "scenario_type": "hidden_threat"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["correct"] == False
    assert data["score"] == 0.0


def test_step_without_reset():
    """Test that step fails without reset."""
    # Create new client to clear state
    new_client = TestClient(app)
    response = new_client.post("/step", json={"action": 0})
    
    assert response.status_code == 400