"""FastAPI entrypoint for the MedTriage Agent web app."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from agent import AgentError, MAX_STEPS, MODEL_NAME, run_agent
from tools import load_preferences, save_feedback

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("medtriage")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="MedTriage Agent",
    description="Clinical literature & market research triage agent (manual ReAct loop, no frameworks).",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=400, description="Medical or drug topic")
    mode: str = Field(default="business", pattern="^(business|clinical)$")


class FeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    rating: str = Field(..., pattern="^(accurate|flag_issue)$")
    note: str = Field(default="", max_length=1_000)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="static/index.html is missing.")
    return FileResponse(page)


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "max_steps": MAX_STEPS,
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip())
        and os.getenv("GEMINI_API_KEY") != "your_api_key_here",
        "memory_entries": len(load_preferences()),
    }


@app.post("/api/research")
async def research(payload: ResearchRequest) -> dict:
    try:
        # The agent is synchronous (httpx + SDK); keep the event loop free.
        result = await run_in_threadpool(run_agent, payload.query, payload.mode)
    except AgentError as exc:
        logger.warning("Agent error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - never leak a stack trace to the browser
        logger.exception("Unexpected agent failure")
        raise HTTPException(status_code=500, detail="Unexpected agent failure.") from exc
    return result


@app.post("/api/feedback")
async def feedback(payload: FeedbackRequest) -> dict:
    message = await run_in_threadpool(
        save_feedback, payload.query, payload.rating, payload.note
    )
    saved = message.lower().startswith("feedback saved")
    if not saved:
        raise HTTPException(status_code=400, detail=message)
    return {"ok": True, "message": message}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
