from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
import random
from pydantic import BaseModel
from typing import List, Literal, Optional
from pettingzoo.classic import connect_four_v3
try:
    from .wrappers import MCTSAgentWrapper
except Exception:  # no parent package when run as script
    from wrappers import MCTSAgentWrapper

app = FastAPI()

# Serve static files from the frontend build directory
BASE_DIR = os.path.dirname(__file__)
frontend_path = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend", "dist"))
if os.path.exists(frontend_path):
    # Mount static files with the correct path
    app.mount("/assets", StaticFiles(directory=os.path.join(frontend_path, "assets")), name="assets")
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(os.path.join(frontend_path, "index.html"))

    # Serve other static files like vite.svg, favicon, etc.
    @app.get("/{file_path:path}")
    async def serve_static_files(file_path: str):
        file_location = os.path.join(frontend_path, file_path)
        if os.path.exists(file_location) and os.path.isfile(file_location):
            return FileResponse(file_location)
        # If file doesn't exist, serve the main page (for SPA routing)
        return FileResponse(os.path.join(frontend_path, "index.html"))
else:
    @app.get("/")
    async def serve_frontend():
        return {"message": "Frontend not built yet. Run 'npm run build' in the frontend directory."}

class Move(BaseModel):
    by: Literal["player", "agent"]
    column: int

class GetActionRequest(BaseModel):
    moves: List[Move]

class ActionResponse(BaseModel):
    action: int

class IsGameOverResponse(BaseModel):
    gameOver: bool
    winner: Optional[Literal["player", "agent"]] = None

# Hardcoded agent config
MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_models_az", "alphazero_connect4_e3500.pth")
NUM_SIMS = 100

def build_env_from_moves(moves: List[Move]):
    """Create a fresh PettingZoo env and replay the annotated move history with validation.
    Returns the env positioned at the state after all moves.
    Raises HTTPException on invalid history.
    """
    env = connect_four_v3.env(render_mode=None)
    env.reset()

    for i, m in enumerate(moves):
        # Ensure correct turn order
        expected_by = "player" if env.agent_selection == "player_0" else "agent"
        if m.by != expected_by:
            raise HTTPException(status_code=400, detail=f"Move {i} turn mismatch: expected '{expected_by}', got '{m.by}'")

        # Ensure move is legal given current observation
        obs, reward, terminated, truncated, info = env.last()
        if terminated or truncated:
            raise HTTPException(status_code=400, detail=f"History ended before move {i}")
        action_mask = obs.get("action_mask")
        if action_mask is None:
            raise HTTPException(status_code=500, detail="Environment did not provide action_mask")
        if m.column < 0 or m.column >= len(action_mask) or not bool(action_mask[m.column]):
            raise HTTPException(status_code=400, detail=f"Move {i} is illegal in current state (column {m.column})")

        env.step(m.column)

    return env

def determine_winner_from_moves(moves: List[Move]) -> Optional[Literal["player", "agent"]]:
    """Return the winner ('player'|'agent') if the game is over after these moves; otherwise None.
    Uses PettingZoo's last() reward after the terminal step.
    """
    env = build_env_from_moves(moves)
    # Look at next agent's terminal view
    _obs2, reward2, terminated2, truncated2, _info2 = env.last()
    if not (terminated2 or truncated2):
        return None
    if reward2 == 0:
        return None  # draw treated as None per request

    # Infer winner from the sign of the next agent's reward and the last mover
    if not moves:
        return None
    last_by = moves[-1].by
    if reward2 < 0:
        return last_by
    else:
        return "agent" if last_by == "player" else "player"

@app.post("/api/get_action", response_model=ActionResponse)
async def get_action(req: GetActionRequest):
    # Rebuild game state from annotated moves
    env = build_env_from_moves(req.moves)

    # If already terminal after replay, no action to take
    _obs2, reward2, terminated2, truncated2, _info2 = env.last()
    if terminated2 or truncated2:
        raise HTTPException(status_code=400, detail="Game already over; no action to take")

    observation = _obs2
    current_agent = env.agent_selection  # 'player_0' or 'player_1'
    player_idx = 0 if current_agent == 'player_0' else 1
    assert player_idx == 1

    # Try to use MCTS wrapper; fallback to random if anything fails

    agent = None
    if os.path.exists(MODEL_PATH):
        agent = MCTSAgentWrapper.load(MODEL_PATH)
        try:
            agent.num_simulations = NUM_SIMS
        except Exception:
            pass
    else:
        raise HTTPException(status_code=500, detail="Agent model file not found on server")
    try:
        action = agent.choose_action(observation, env=env, player_idx=player_idx)
    except Exception as e:
        print(f"Agent action selection failed: {e}")
        raise HTTPException(status_code=500, detail="Agent failed to choose action")

    # Validate the chosen action against the mask; fallback to a legal action if needed
    am = observation['action_mask']
    if am[int(action)] != 1:
        print(f"Agent chose illegal action {action}")
        raise HTTPException(status_code=500, detail="Agent chose illegal action")
    return {"action": int(action)}

@app.post("/api/is_game_over", response_model=IsGameOverResponse)
async def is_game_over(req: GetActionRequest):
    # Build env once and check terminal
    env = build_env_from_moves(req.moves)
    _obs2, reward2, terminated2, truncated2, _info2 = env.last()
    if not (terminated2 or truncated2):
        return {"gameOver": False, "winner": None}

    winner = determine_winner_from_moves(req.moves)
    return {"gameOver": True, "winner": winner}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True, reload_dirs=[".", "../frontend"])
