from pydantic import BaseModel
from typing import Any
class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    size_mb: float
class RunRequest(BaseModel):
    target_column: str | None = None
class RunResponse(BaseModel):
    run_id: str
    dataset_id: str
    status: str
class StatusResponse(BaseModel):
    run_id: str
    status: str
    current_stage: str | None = None
    stage_index: int | None = None
    total_stages: int = 7
    detail: str | None = None
    progress_pct: float | None = None
class ResultsResponse(BaseModel):
    run_id: str
    status: str
    best_model_name: str | None = None
    best_params: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None
    profile: dict[str, Any] | None = None
    cleaning_log: dict[str, Any] | None = None
    feature_engineering_log: dict[str, Any] | None = None
    model_search_log: dict[str, Any] | None = None
    optimization_log: dict[str, Any] | None = None
    duration_seconds: float | None = None
    error: str | None = None
class DatasetInfo(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    size_mb: float
    uploaded_at: str
