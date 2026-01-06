import os
import pytest
from fastapi.testclient import TestClient

from backend.app import app, MODEL_PATH

# Require PettingZoo and the trained model; otherwise skip this integration test
pytest.importorskip("pettingzoo.classic.connect_four_v3")

client = TestClient(app)

@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="Trained model file not found on server")
def test_get_action_blocks_vertical_three():
    # Scenario:
    # - Human ('player') has 3 in column 0
    # - AI ('agent') has 2 in column 1
    # It's AI's turn, so it should block by playing column 0
    moves = [
        {"by": "player", "column": 4},  # player_0
        {"by": "agent",  "column": 1},  # player_1
        {"by": "player", "column": 4},
        {"by": "agent",  "column": 1},
        {"by": "player", "column": 4},
    ]

    res = client.post("/api/get_action", json={"moves": moves})
    assert res.status_code == 200, res.text
    data = res.json()
    assert "action" in data
    # Expect AI to block the winning move by choosing the same column (0)
    assert data["action"] == 4
