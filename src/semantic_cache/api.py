"""POST /ask answers from the cache or from Claude. GET / shows what the cache saves."""

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from semantic_cache.store import SemanticCache

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "evaluation" / "results" / "replay.json"
MODEL = os.getenv("SEMANTIC_CACHE_MODEL", "claude-haiku-5-5")
# Dollars per million tokens for claude-haiku-5-5 prompts up to 100K tokens, December 2026.
PRICE_IN, PRICE_OUT = 0.10, 0.50
SYSTEM = "You are the support assistant of a bank. Answer in at most three short sentences."
SCOPE = f"{MODEL}/support-v1"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_dotenv()
    if not CALIBRATION.exists():
        raise RuntimeError("no threshold yet: run `python -m evaluation.replay` first")
    chosen = json.loads(CALIBRATION.read_text())["chosen"]
    if chosen is None:
        raise RuntimeError("no threshold keeps the wrong answers within the limit")
    (ROOT / ".cache").mkdir(exist_ok=True)
    app.state.cache = SemanticCache(ROOT / ".cache" / "answers.sqlite", chosen["threshold"])
    yield


app = FastAPI(title="Semantic Cache", lifespan=lifespan)


class Ask(BaseModel):
    prompt: str = Field(min_length=3, max_length=1000, pattern=r"\S")


@app.post("/ask")
def ask(body: Ask, request: Request) -> dict:
    cache: SemanticCache = request.app.state.cache
    if hit := cache.get(body.prompt, SCOPE):
        return {"answer": hit.answer, "cached": True, "matched_prompt": hit.prompt}
    try:
        response = anthropic.Anthropic().messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": body.prompt}],
        )
    except anthropic.APIError as error:
        raise HTTPException(status_code=502, detail="the model call failed") from error
    answer = "".join(block.text for block in response.content if block.type == "text")
    if response.stop_reason != "end_turn" or not answer:
        raise HTTPException(status_code=502, detail="the model returned no complete answer")
    usage = response.usage
    cost = (usage.input_tokens * PRICE_IN + usage.output_tokens * PRICE_OUT) / 1e6
    cache.put(body.prompt, answer, cost, SCOPE)
    return {"answer": answer, "cached": False, "matched_prompt": None}


@app.get("/stats")
def stats(request: Request) -> dict:
    return request.app.state.cache.stats_dict()


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> str:
    now = request.app.state.cache.stats()
    rate = now.hits / now.requests if now.requests else 0
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="refresh" content="5"><title>Semantic cache</title>
<style>body{{font:18px/1.5 system-ui;max-width:32rem;margin:4rem auto;padding:0 1rem}}
dt{{color:#555}}dd{{margin:0 0 1.5rem;font-size:2.25rem;font-weight:600}}</style>
<h1>Semantic cache</h1><dl><dt>Requests</dt><dd>{now.requests:,}</dd>
<dt>Answered from cache</dt><dd>{rate:.0%}</dd>
<dt>Saved</dt><dd>${now.dollars_saved:,.4f}</dd></dl></html>"""
