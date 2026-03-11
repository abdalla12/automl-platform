const API_BASE = 'http://localhost:8000';
export async function uploadDataset(file) {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/api/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Upload failed');
  }
  return res.json();
}
export async function runPipeline(datasetId, targetColumn = null) {
  const body = {};
  if (targetColumn) body.target_column = targetColumn;
  const res = await fetch(`${API_BASE}/api/run/${datasetId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Run failed');
  }
  return res.json();
}
export async function getStatus(runId) {
  const res = await fetch(`${API_BASE}/api/status/${runId}`);
  if (!res.ok) throw new Error('Failed to get status');
  return res.json();
}
export async function getResults(runId) {
  const res = await fetch(`${API_BASE}/api/results/${runId}`);
  if (!res.ok) throw new Error('Failed to get results');
  return res.json();
}
export async function listDatasets() {
  const res = await fetch(`${API_BASE}/api/datasets`);
  if (!res.ok) throw new Error('Failed to list datasets');
  return res.json();
}
export function getReportUrl(runId) {
  return `${API_BASE}/api/report/${runId}`;
}
export function createProgressWebSocket(runId, onMessage) {
  const ws = new WebSocket(`ws://localhost:8000/ws/progress/${runId}`);
  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    onMessage(data);
  };
  ws.onerror = () => {};
  ws.onclose = () => {};
  return ws;
}
