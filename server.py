import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="Generals.io RL League Dashboard API")

# Enable CORS for local Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATS_FILE = os.path.join(BASE_DIR, "league_stats.json")
STATIC_DIR = os.path.join(BASE_DIR, "dashboard", "dist")

@app.get("/api/stats")
async def get_stats():
    if not os.path.exists(STATS_FILE):
        return {
            "elos": {"MainAgent": 1000.0, "MainExploiter": 1000.0, "LeagueExploiter": 1000.0},
            "history": [],
            "matches": []
        }
    try:
        with open(STATS_FILE, "r") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading stats: {str(e)}")

# Serve frontend build static files if they exist
if os.path.exists(STATIC_DIR):
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    
    # Fallback to index.html for React SPA router
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        # Prevent capturing API endpoints
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

if __name__ == "__main__":
    import uvicorn
    print("Starting Dashboard API Server at http://localhost:8000")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
