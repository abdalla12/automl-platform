from typing import Any
from datetime import datetime
datasets: dict[str, dict[str, Any]] = {}
runs: dict[str, dict[str, Any]] = {}
progress: dict[str, dict[str, Any]] = {}
websocket_connections: dict[str, list] = {}
def register_dataset(
    dataset_id: str,
    filename: str,
    rows: int,
    columns: int,
    size_mb: float,
) -> dict[str, Any]:
    entry = {
        "dataset_id": dataset_id,
        "filename": filename,
        "rows": rows,
        "columns": columns,
        "size_mb": size_mb,
        "uploaded_at": datetime.now().isoformat(),
    }
    datasets[dataset_id] = entry
    return entry
def register_run(run_id: str, dataset_id: str) -> dict[str, Any]:
    entry = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "status": "pending",
        "current_stage": None,
        "result": None,
    }
    runs[run_id] = entry
    return entry
def update_run_progress(run_id: str, info: dict[str, Any]) -> None:
    progress[run_id] = info
    if run_id in runs:
        runs[run_id]["current_stage"] = info.get("stage")
        runs[run_id]["status"] = info.get("status", "running")
def update_run_result(run_id: str, result: dict[str, Any]) -> None:
    if run_id in runs:
        runs[run_id]["result"] = result
        runs[run_id]["status"] = result.get("status", "completed")
def get_run(run_id: str) -> dict[str, Any] | None:
    return runs.get(run_id)
def get_progress(run_id: str) -> dict[str, Any] | None:
    return progress.get(run_id)
def list_datasets() -> list[dict[str, Any]]:
    return list(datasets.values())
