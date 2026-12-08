# backend/app/main.py
import sys

# Silence Windows asyncio [WinError 10054] when clients (Streamlit/browser) disconnect abruptly
if sys.platform == "win32":
    import asyncio
    from asyncio.proactor_events import _ProactorBasePipeTransport

    _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

    def _silenced_call_connection_lost(self, exc):
        try:
            _orig_call_connection_lost(self, exc)
        except (ConnectionResetError, OSError):
            pass

    _ProactorBasePipeTransport._call_connection_lost = _silenced_call_connection_lost
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Any
import uvicorn
from dotenv import load_dotenv

from app.router import execute_neuroroute, run_head_to_head_benchmark, compare_query
from app.triage import classify_query, get_learned_memory, reset_learned_memory

load_dotenv()

app = FastAPI(
    title="NeuroRoute API",
    description="Adaptive AI Inference Engine with Self-Auditing & Frontier Benchmarking",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RouteRequest(BaseModel):
    query: str
    document_text: Optional[str] = None
    document_name: Optional[str] = None


class TriageRequest(BaseModel):
    query: str


class RouteResponse(BaseModel):
    final_answer: str
    complexity: str
    confidence: float
    escalated: bool
    total_latency_ms: float
    total_cost_usd: float
    token_usage: Optional[dict] = None
    trace: List[Any]


@app.get("/health")
def health_check():
    return {"status": "online", "engine": "NeuroRoute-v2.1"}


@app.post("/triage-only")
def triage_endpoint(req: TriageRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return classify_query(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/route", response_model=RouteResponse)
def route_endpoint(req: RouteRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return execute_neuroroute(
            query=req.query,
            document_text=req.document_text,
            document_name=req.document_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Routing execution error: {str(e)}")


@app.post("/compare")
def compare_custom_query_endpoint(req: RouteRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return compare_query(
            query=req.query,
            document_text=req.document_text,
            document_name=req.document_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}")


@app.get("/benchmark/run")
def benchmark_endpoint():
    try:
        return run_head_to_head_benchmark()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark error: {str(e)}")


@app.get("/memory/learned")
def get_memory_endpoint():
    return {"learned_count": len(get_learned_memory()), "memory": get_learned_memory()}


@app.delete("/memory/reset")
def reset_memory_endpoint():
    reset_learned_memory()
    return {"status": "reset_successful", "learned_count": 0}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
