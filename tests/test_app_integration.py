from fastapi.testclient import TestClient

from backend.app import app


client = TestClient(app)


def test_is_game_over_real_env_not_over():
    # Two opening moves, should not be terminal
    moves = [
        {"by": "player", "column": 3},
        {"by": "agent",  "column": 2},
    ]
    res = client.post("/api/is_game_over", json={"moves": moves})
    assert res.status_code == 200
    data = res.json()
    assert data["gameOver"] is False
    assert data["winner"] is None


def test_is_game_over_real_env_player_wins_vertical():
    # Player creates a vertical connect-4 in column 0
    # Sequence alternates: P0, A1, P0, A1, P0, A1, P0 -> player win
    moves = [
        {"by": "player", "column": 0},
        {"by": "agent",  "column": 1},
        {"by": "player", "column": 0},
        {"by": "agent",  "column": 1},
        {"by": "player", "column": 0},
        {"by": "agent",  "column": 1},
        {"by": "player", "column": 0},
    ]
    res = client.post("/api/is_game_over", json={"moves": moves})
    assert res.status_code == 200
    data = res.json()
    assert data["gameOver"] is True
    assert data["winner"] == "player"
