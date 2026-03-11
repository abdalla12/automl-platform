import uuid
import asyncio
import json
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import UPLOAD_DIR, REPORTS_DIR, RESULTS_DIR
from backend.schemas import (
    UploadResponse, RunRequest, RunResponse,
    StatusResponse, ResultsResponse, DatasetInfo,
)
from backend import state
from pipelines.orchestrator import PipelineOrchestrator
app = FastAPI(
    title="AutoML Platform",
    description="Autonomous AI Data Scientist — upload dataset, get ML results automatically",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
async def root():
    return {"message": "AutoML Platform API", "version": "1.0.0"}
@app.post("/api/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No file provided")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls"):
        raise HTTPException(400, "Only CSV and Excel files are supported")
    dataset_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{dataset_id}_{file.filename}"
    content = await file.read()
    save_path.write_bytes(content)
    try:
        if ext == ".csv":
            df = pd.read_csv(save_path)
        else:
            df = pd.read_excel(save_path)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not parse file: {e}")
    size_mb = round(len(content) / 1024 / 1024, 2)
    state.register_dataset(
        dataset_id=dataset_id,
        filename=file.filename,
        rows=len(df),
        columns=len(df.columns),
        size_mb=size_mb,
    )
    return UploadResponse(
        dataset_id=dataset_id,
        filename=file.filename,
        rows=len(df),
        columns=len(df.columns),
        size_mb=size_mb,
    )
@app.get("/api/datasets")
async def list_datasets():
    return state.list_datasets()
@app.post("/api/run/{dataset_id}", response_model=RunResponse)
async def run_pipeline(dataset_id: str, req: RunRequest = RunRequest()):
    ds = state.datasets.get(dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    csv_files = list(UPLOAD_DIR.glob(f"{dataset_id}_*"))
    if not csv_files:
        raise HTTPException(404, "Dataset file not found on disk")
    filepath = csv_files[0]
    ext = filepath.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    run_id = str(uuid.uuid4())[:8]
    state.register_run(run_id, dataset_id)
    asyncio.get_event_loop().run_in_executor(
        None, _run_pipeline_sync, run_id, df, ds["filename"], req.target_column
    )
    return RunResponse(run_id=run_id, dataset_id=dataset_id, status="running")
def _run_pipeline_sync(run_id: str, df: pd.DataFrame, dataset_name: str, target_column: str | None):
    def progress_cb(info):
        state.update_run_progress(run_id, info)
        _broadcast_ws(run_id, info)
    orchestrator = PipelineOrchestrator(progress_callback=progress_cb)
    result = orchestrator.run(df, dataset_name=dataset_name, target_column=target_column, run_id=run_id)
    state.update_run_result(run_id, result)
def _broadcast_ws(run_id: str, info: dict):
    conns = state.websocket_connections.get(run_id, [])
    dead = []
    for ws in conns:
        try:
            asyncio.run(ws.send_json(info))
        except Exception:
            dead.append(ws)
    for ws in dead:
        conns.remove(ws)
@app.get("/api/status/{run_id}", response_model=StatusResponse)
async def get_status(run_id: str):
    run = state.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    prog = state.get_progress(run_id) or {}
    stage_idx = prog.get("stage_index")
    total = prog.get("total_stages", 7)
    pct = round((stage_idx + 1) / total * 100, 1) if stage_idx is not None else 0
    return StatusResponse(
        run_id=run_id,
        status=run["status"],
        current_stage=prog.get("stage"),
        stage_index=stage_idx,
        total_stages=total,
        detail=prog.get("detail"),
        progress_pct=pct,
    )
@app.get("/api/results/{run_id}")
async def get_results(run_id: str):
    run = state.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    if not run.get("result"):
        return JSONResponse({"run_id": run_id, "status": run["status"], "message": "Pipeline still running"})
    result = run["result"]
    return JSONResponse(content=json.loads(json.dumps(result, default=str)))
@app.get("/api/report/{run_id}", response_class=HTMLResponse)
async def get_report(run_id: str):
    report_path = REPORTS_DIR / f"{run_id}_report.html"
    if not report_path.exists():
        raise HTTPException(404, "Report not found. Pipeline may still be running.")
    return HTMLResponse(content=report_path.read_text(encoding="utf-8"))
@app.websocket("/ws/progress/{run_id}")
async def websocket_progress(websocket: WebSocket, run_id: str):
    await websocket.accept()
    if run_id not in state.websocket_connections:
        state.websocket_connections[run_id] = []
    state.websocket_connections[run_id].append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        state.websocket_connections[run_id].remove(websocket)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
