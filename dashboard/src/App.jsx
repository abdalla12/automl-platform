import { useState, useRef, useEffect, useCallback } from 'react';
import './index.css';
import { uploadDataset, runPipeline, getStatus, getResults, getReportUrl } from './api';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, PieChart, Pie,
} from 'recharts';
const STAGES = [
  { key: 'data_profiling', label: 'Data Profiling', icon: '🔍', desc: 'Analyzing dataset structure' },
  { key: 'data_cleaning', label: 'Data Cleaning', icon: '🧹', desc: 'Cleaning and transforming data' },
  { key: 'feature_engineering', label: 'Feature Engineering', icon: '⚙️', desc: 'Generating features' },
  { key: 'model_search', label: 'Model Search', icon: '🔎', desc: 'Evaluating candidate models' },
  { key: 'hyperparameter_optimization', label: 'Hyperparameter Optimization', icon: '🎯', desc: 'Tuning with Optuna' },
  { key: 'evaluation', label: 'Evaluation', icon: '📊', desc: 'Testing best model' },
  { key: 'report_generation', label: 'Report Generation', icon: '📄', desc: 'Creating final report' },
];
const CHART_COLORS = ['#00d2ff', '#7b2ff7', '#ff6b9d', '#ffd93d', '#6bff6b', '#ff9f43', '#ff6b6b'];
function App() {
  const [page, setPage] = useState('upload');
  const [uploadResult, setUploadResult] = useState(null);
  const [runId, setRunId] = useState(null);
  const [pipelineStatus, setPipelineStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const pollRef = useRef(null);
  const handleUpload = async (file) => {
    setError(null);
    setIsUploading(true);
    try {
      const res = await uploadDataset(file);
      setUploadResult(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setIsUploading(false);
    }
  };
  const handleRun = async () => {
    if (!uploadResult) return;
    setError(null);
    setIsRunning(true);
    setResults(null);
    setPipelineStatus(null);
    try {
      const res = await runPipeline(uploadResult.dataset_id);
      setRunId(res.run_id);
      setPage('progress');
      startPolling(res.run_id);
    } catch (e) {
      setError(e.message);
      setIsRunning(false);
    }
  };
  const startPolling = useCallback((rid) => {
    if (pollRef.current) clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      try {
        const status = await getStatus(rid);
        setPipelineStatus(status);
        if (status.status === 'completed' || status.status === 'failed') {
          clearInterval(pollRef.current);
          pollRef.current = null;
          setIsRunning(false);
          if (status.status === 'completed') {
            const r = await getResults(rid);
            setResults(r);
            setPage('results');
          } else {
            setError('Pipeline failed');
          }
        }
      } catch (e) {
      }
    }, 1500);
  }, []);
  useEffect(() => {
    return () => { if (pollRef.current) clearInterval(pollRef.current); };
  }, []);
  return (
    <div className="app-container">
      <header className="app-header">
        <h1>🤖 AutoML Platform</h1>
        <p>Autonomous AI Data Scientist — Upload → Analyze → Train → Report</p>
      </header>
      {(page !== 'upload' || results) && (
        <div className="nav-tabs">
          <button className={`nav-tab ${page === 'upload' ? 'active' : ''}`} onClick={() => setPage('upload')}>
            📁 Upload
          </button>
          <button className={`nav-tab ${page === 'progress' ? 'active' : ''}`}
            onClick={() => runId && setPage('progress')} disabled={!runId}>
            ⚡ Pipeline
          </button>
          <button className={`nav-tab ${page === 'results' ? 'active' : ''}`}
            onClick={() => results && setPage('results')} disabled={!results}>
            📊 Results
          </button>
          <button className={`nav-tab ${page === 'report' ? 'active' : ''}`}
            onClick={() => results && setPage('report')} disabled={!results}>
            📄 Report
          </button>
        </div>
      )}
      {error && <div className="error-message fade-in">⚠️ {error}</div>}
      {page === 'upload' && (
        <UploadPage
          onUpload={handleUpload}
          uploadResult={uploadResult}
          onRun={handleRun}
          isUploading={isUploading}
          isRunning={isRunning}
        />
      )}
      {page === 'progress' && (
        <PipelineProgress status={pipelineStatus} />
      )}
      {page === 'results' && results && (
        <ResultsDashboard results={results} />
      )}
      {page === 'report' && runId && (
        <ReportViewer runId={runId} />
      )}
    </div>
  );
}
function UploadPage({ onUpload, uploadResult, onRun, isUploading, isRunning }) {
  const fileRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files[0];
    if (file) onUpload(file);
  };
  const handleChange = (e) => {
    const file = e.target.files[0];
    if (file) onUpload(file);
  };
  return (
    <div className="fade-in">
      <div className="card">
        <h2>Upload Dataset</h2>
        <div
          className={`dropzone ${dragActive ? 'active' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => fileRef.current?.click()}
        >
          <div className="dropzone-icon">{isUploading ? '⏳' : '📁'}</div>
          <h3>{isUploading ? 'Uploading...' : 'Drop your dataset here'}</h3>
          <p>or click to browse — supports CSV, XLSX</p>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.xlsx,.xls"
            onChange={handleChange}
            style={{ display: 'none' }}
          />
        </div>
        {uploadResult && (
          <div className="upload-info">
            <div className="upload-info-icon">✅</div>
            <div className="upload-info-text">
              <h4>{uploadResult.filename}</h4>
              <p>{uploadResult.rows.toLocaleString()} rows × {uploadResult.columns} columns — {uploadResult.size_mb} MB</p>
            </div>
          </div>
        )}
      </div>
      {uploadResult && (
        <div className="card fade-in" style={{ textAlign: 'center' }}>
          <h2>Ready to Analyze</h2>
          <p style={{ color: 'var(--text-secondary)', marginBottom: 24 }}>
            The AutoML engine will automatically profile, clean, engineer features, search models, tune hyperparameters, and generate a full report.
          </p>
          <button className="btn-primary" onClick={onRun} disabled={isRunning}>
            {isRunning ? '⏳ Running Pipeline...' : '🚀 Start AutoML Pipeline'}
          </button>
        </div>
      )}
    </div>
  );
}
function PipelineProgress({ status }) {
  const currentStageIdx = status?.stage_index ?? -1;
  const progressPct = status?.progress_pct ?? 0;
  return (
    <div className="fade-in">
      <div className="card">
        <h2>Pipeline Progress</h2>
        <div className="pipeline-stages">
          {STAGES.map((stage, idx) => {
            let stageStatus = 'pending';
            if (idx < currentStageIdx) stageStatus = 'completed';
            else if (idx === currentStageIdx) {
              stageStatus = status?.status === 'failed' ? 'failed' : 'running';
            }
            return (
              <div key={stage.key} className={`stage-item ${stageStatus}`}>
                <div className={`stage-icon ${stageStatus}`}>
                  {stageStatus === 'completed' ? '✓' :
                   stageStatus === 'running' ? '⟳' :
                   stageStatus === 'failed' ? '✗' :
                   (idx + 1)}
                </div>
                <div className="stage-info">
                  <div className="stage-name">{stage.icon} {stage.label}</div>
                  <div className="stage-detail">
                    {stageStatus === 'running' ? (status?.detail || stage.desc) :
                     stageStatus === 'completed' ? 'Completed' :
                     stageStatus === 'failed' ? 'Failed' :
                     stage.desc}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
        <div className="progress-bar-container">
          <div className="progress-bar-fill" style={{ width: `${progressPct}%` }}></div>
        </div>
        <p style={{ textAlign: 'center', marginTop: 12, color: 'var(--text-secondary)', fontSize: '0.9em' }}>
          {Math.round(progressPct)}% complete
        </p>
      </div>
    </div>
  );
}
function ResultsDashboard({ results }) {
  const eval_ = results.evaluation || {};
  const taskType = eval_.task_type || 'classification';
  const fi = eval_.feature_importance || [];
  const searchLog = results.model_search_log || {};
  const allCandidates = searchLog.all_candidates || [];
  const profile = results.profile || {};
  const fiChartData = fi.slice(0, 10).map((f) => ({
    name: f.feature.length > 20 ? f.feature.slice(0, 18) + '…' : f.feature,
    importance: +(f.importance * 100).toFixed(2),
  }));
  const modelData = allCandidates
    .filter(c => c.mean_score > -Infinity)
    .map(c => ({ name: c.name, score: +(c.mean_score * 100).toFixed(2) }));
  const metricsCards = taskType === 'classification' ? [
    { label: 'Accuracy', value: eval_.accuracy },
    { label: 'Precision', value: eval_.precision },
    { label: 'Recall', value: eval_.recall },
    { label: 'F1 Score', value: eval_.f1 },
    { label: 'ROC AUC', value: eval_.roc_auc },
  ] : [
    { label: 'R²', value: eval_.r2 },
    { label: 'MAE', value: eval_.mae },
    { label: 'RMSE', value: eval_.rmse },
    { label: 'MSE', value: eval_.mse },
  ];
  const radarData = taskType === 'classification' ? [
    { metric: 'Accuracy', value: (eval_.accuracy || 0) * 100 },
    { metric: 'Precision', value: (eval_.precision || 0) * 100 },
    { metric: 'Recall', value: (eval_.recall || 0) * 100 },
    { metric: 'F1', value: (eval_.f1 || 0) * 100 },
    { metric: 'AUC', value: (eval_.roc_auc || 0) * 100 },
  ] : [];
  const cm = eval_.confusion_matrix || [];
  const cmData = [];
  if (cm.length > 0) {
    cm.forEach((row, i) => {
      row.forEach((val, j) => {
        cmData.push({ actual: `Class ${i}`, predicted: `Class ${j}`, value: val });
      });
    });
  }
  return (
    <div className="fade-in">
      <div className="card">
        <h2>🏆 Best Model: {results.best_model_name || 'N/A'}</h2>
        <div className="metrics-grid">
          {metricsCards.map((m) => (
            <div key={m.label} className="metric-card">
              <div className="metric-value">{m.value != null ? (typeof m.value === 'number' ? m.value.toFixed(4) : m.value) : 'N/A'}</div>
              <div className="metric-label">{m.label}</div>
            </div>
          ))}
        </div>
      </div>
      {taskType === 'classification' && radarData.length > 0 && (
        <div className="card">
          <h2>📈 Performance Radar</h2>
          <div className="chart-wrapper">
            <ResponsiveContainer width="100%" height={350}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(255,255,255,0.1)" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: '#a0a0c0', fontSize: 12 }} />
                <PolarRadiusAxis tick={{ fill: '#666', fontSize: 10 }} domain={[0, 100]} />
                <Radar dataKey="value" stroke="#00d2ff" fill="#00d2ff" fillOpacity={0.2} strokeWidth={2} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
      {modelData.length > 0 && (
        <div className="card">
          <h2>🔬 Model Comparison</h2>
          <div className="chart-wrapper">
            <h4>Cross-Validation Scores (%)</h4>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={modelData} layout="vertical" margin={{ left: 80 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis type="number" tick={{ fill: '#a0a0c0' }} />
                <YAxis type="category" dataKey="name" tick={{ fill: '#e0e0e0', fontSize: 12 }} />
                <Tooltip
                  contentStyle={{ background: '#1a1a2e', border: '1px solid rgba(0,210,255,0.3)', borderRadius: 8 }}
                  labelStyle={{ color: '#00d2ff' }}
                />
                <Bar dataKey="score" radius={[0, 6, 6, 0]}>
                  {modelData.map((_, i) => (
                    <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
      {fiChartData.length > 0 && (
        <div className="card">
          <h2>🎯 Feature Importance</h2>
          <div className="chart-wrapper">
            <h4>Top 10 Features</h4>
            <ResponsiveContainer width="100%" height={350}>
              <BarChart data={fiChartData} layout="vertical" margin={{ left: 120 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis type="number" tick={{ fill: '#a0a0c0' }} />
                <YAxis type="category" dataKey="name" tick={{ fill: '#e0e0e0', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ background: '#1a1a2e', border: '1px solid rgba(0,210,255,0.3)', borderRadius: 8 }}
                  labelStyle={{ color: '#00d2ff' }}
                />
                <Bar dataKey="importance" radius={[0, 6, 6, 0]}>
                  {fiChartData.map((_, i) => (
                    <Cell key={i} fill={CHART_COLORS[i % CHART_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {fi.length > 0 && (
            <div className="results-section">
              <h3>Detailed Feature Ranking</h3>
              <table className="data-table">
                <thead>
                  <tr><th>#</th><th>Feature</th><th>Importance</th><th>Score</th></tr>
                </thead>
                <tbody>
                  {fi.slice(0, 15).map((f, i) => (
                    <tr key={i}>
                      <td>{i + 1}</td>
                      <td>{f.feature}</td>
                      <td>
                        <div className="importance-bar-bg">
                          <div className="importance-bar-fill"
                            style={{ width: `${(f.importance / fi[0].importance) * 100}%` }} />
                        </div>
                      </td>
                      <td>{(f.importance * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
      {cm.length > 0 && (
        <div className="card">
          <h2>🔢 Confusion Matrix</h2>
          <div className="chart-wrapper" style={{ overflowX: 'auto' }}>
            <table className="data-table" style={{ textAlign: 'center' }}>
              <thead>
                <tr>
                  <th></th>
                  {cm[0].map((_, j) => <th key={j}>Pred {j}</th>)}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, i) => (
                  <tr key={i}>
                    <td style={{ fontWeight: 600, color: 'var(--accent-cyan)' }}>Actual {i}</td>
                    {row.map((val, j) => (
                      <td key={j} style={{
                        background: i === j
                          ? `rgba(107,255,107,${Math.min(val / Math.max(...cm.flat()), 0.3)})`
                          : `rgba(255,107,107,${Math.min(val / Math.max(...cm.flat()), 0.3)})`,
                        fontWeight: i === j ? 700 : 400,
                      }}>{val}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="card">
        <h2>📋 Dataset Summary</h2>
        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-value">{(profile.n_rows || 0).toLocaleString()}</div>
            <div className="metric-label">Rows</div>
          </div>
          <div className="metric-card">
            <div className="metric-value">{profile.n_columns || 0}</div>
            <div className="metric-label">Columns</div>
          </div>
          <div className="metric-card">
            <div className="metric-value">{profile.total_missing_pct || 0}%</div>
            <div className="metric-label">Missing</div>
          </div>
          <div className="metric-card">
            <div className="metric-value">{profile.duplicated_rows || 0}</div>
            <div className="metric-label">Duplicates</div>
          </div>
        </div>
        {results.duration_seconds && (
          <p style={{ textAlign: 'center', color: 'var(--text-secondary)', marginTop: 12 }}>
            Pipeline completed in <strong style={{ color: 'var(--accent-cyan)' }}>{results.duration_seconds}s</strong>
          </p>
        )}
      </div>
    </div>
  );
}
function ReportViewer({ runId }) {
  return (
    <div className="fade-in">
      <div className="card">
        <h2>📄 Full AutoML Report</h2>
        <p style={{ color: 'var(--text-secondary)', marginBottom: 20 }}>
          Interactive HTML report with embedded charts and detailed analysis.
        </p>
        <a href={getReportUrl(runId)} target="_blank" rel="noopener noreferrer" className="btn-primary"
          style={{ display: 'inline-block', textDecoration: 'none', marginBottom: 20 }}>
          🔗 Open Report in New Tab
        </a>
        <iframe
          src={getReportUrl(runId)}
          className="report-frame"
          title="AutoML Report"
        />
      </div>
    </div>
  );
}
export default App;
