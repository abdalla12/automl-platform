import base64
import io
import json
from datetime import datetime
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
def generate_report(
    dataset_name: str,
    profile: dict[str, Any],
    cleaning_log: dict[str, Any],
    feature_log: dict[str, Any],
    search_log: dict[str, Any],
    optimization_log: dict[str, Any],
    evaluation_results: dict[str, Any],
    best_model_name: str,
) -> str:
    task_type = profile.get("task_type", "classification")
    plots = _generate_plots(evaluation_results, search_log, optimization_log, task_type)
    html = _build_html(
        dataset_name=dataset_name,
        profile=profile,
        cleaning_log=cleaning_log,
        feature_log=feature_log,
        search_log=search_log,
        optimization_log=optimization_log,
        evaluation_results=evaluation_results,
        best_model_name=best_model_name,
        plots=plots,
        task_type=task_type,
    )
    return html
def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#1a1a2e")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"
def _generate_plots(
    eval_results: dict,
    search_log: dict,
    opt_log: dict,
    task_type: str,
) -> dict[str, str]:
    plots = {}
    plt.style.use("dark_background")
    colors = ["#00d2ff", "#7b2ff7", "#ff6b6b", "#ffd93d", "#6bff6b", "#ff6bff", "#ff9f43"]
    candidates = search_log.get("all_candidates", [])
    if candidates:
        fig, ax = plt.subplots(figsize=(10, 5))
        names = [c["name"] for c in candidates if c["mean_score"] > float("-inf")]
        scores = [c["mean_score"] for c in candidates if c["mean_score"] > float("-inf")]
        bar_colors = colors[:len(names)]
        bars = ax.barh(names, scores, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("CV Score", fontsize=12, color="white")
        ax.set_title("Model Comparison (Quick CV)", fontsize=14, fontweight="bold", color="white")
        ax.tick_params(colors="white")
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{score:.4f}", va="center", fontsize=10, color="white")
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        plots["model_comparison"] = _fig_to_base64(fig)
    fi = eval_results.get("feature_importance", [])
    if fi:
        fig, ax = plt.subplots(figsize=(10, 6))
        top_fi = fi[:15]
        names = [f["feature"] for f in reversed(top_fi)]
        imps = [f["importance"] for f in reversed(top_fi)]
        ax.barh(names, imps, color="#00d2ff", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Importance", fontsize=12, color="white")
        ax.set_title("Top Feature Importances", fontsize=14, fontweight="bold", color="white")
        ax.tick_params(colors="white")
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        plots["feature_importance"] = _fig_to_base64(fig)
    if task_type == "classification":
        cm = eval_results.get("confusion_matrix")
        if cm:
            fig, ax = plt.subplots(figsize=(7, 6))
            sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="YlOrRd",
                        ax=ax, linewidths=0.5, linecolor="white")
            ax.set_xlabel("Predicted", fontsize=12, color="white")
            ax.set_ylabel("Actual", fontsize=12, color="white")
            ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", color="white")
            ax.tick_params(colors="white")
            fig.patch.set_facecolor("#1a1a2e")
            plots["confusion_matrix"] = _fig_to_base64(fig)
    lc = eval_results.get("learning_curve")
    if lc:
        fig, ax = plt.subplots(figsize=(10, 5))
        sizes = lc["train_sizes"]
        ax.plot(sizes, lc["train_mean"], "o-", color="#00d2ff", label="Train Score")
        ax.fill_between(sizes,
                        np.array(lc["train_mean"]) - np.array(lc["train_std"]),
                        np.array(lc["train_mean"]) + np.array(lc["train_std"]),
                        alpha=0.15, color="#00d2ff")
        ax.plot(sizes, lc["val_mean"], "o-", color="#ff6b6b", label="Validation Score")
        ax.fill_between(sizes,
                        np.array(lc["val_mean"]) - np.array(lc["val_std"]),
                        np.array(lc["val_mean"]) + np.array(lc["val_std"]),
                        alpha=0.15, color="#ff6b6b")
        ax.set_xlabel("Training Set Size", fontsize=12, color="white")
        ax.set_ylabel("Score", fontsize=12, color="white")
        ax.set_title("Learning Curve", fontsize=14, fontweight="bold", color="white")
        ax.legend(fontsize=10)
        ax.tick_params(colors="white")
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        plots["learning_curve"] = _fig_to_base64(fig)
    opt_results = opt_log.get("results", [])
    if opt_results:
        fig, ax = plt.subplots(figsize=(10, 5))
        names = [r["name"] for r in opt_results]
        scores = [r["best_score"] for r in opt_results]
        bar_colors = colors[:len(names)]
        bars = ax.barh(names, scores, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Best Optimized Score", fontsize=12, color="white")
        ax.set_title("Hyperparameter Optimization Results", fontsize=14, fontweight="bold", color="white")
        ax.tick_params(colors="white")
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{score:.4f}", va="center", fontsize=10, color="white")
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        plots["optimization_results"] = _fig_to_base64(fig)
    return plots
def _build_html(
    dataset_name: str,
    profile: dict,
    cleaning_log: dict,
    feature_log: dict,
    search_log: dict,
    optimization_log: dict,
    evaluation_results: dict,
    best_model_name: str,
    plots: dict,
    task_type: str,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if task_type == "classification":
        primary_metric = f"Accuracy: {evaluation_results.get('accuracy', 'N/A')}"
        metrics_html = f"""
        <div class="metrics-grid">
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('accuracy', 'N/A')}</div><div class="metric-label">Accuracy</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('precision', 'N/A')}</div><div class="metric-label">Precision</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('recall', 'N/A')}</div><div class="metric-label">Recall</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('f1', 'N/A')}</div><div class="metric-label">F1 Score</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('roc_auc', 'N/A')}</div><div class="metric-label">ROC AUC</div></div>
        </div>"""
    else:
        primary_metric = f"R²: {evaluation_results.get('r2', 'N/A')}"
        metrics_html = f"""
        <div class="metrics-grid">
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('r2', 'N/A')}</div><div class="metric-label">R² Score</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('mae', 'N/A')}</div><div class="metric-label">MAE</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('rmse', 'N/A')}</div><div class="metric-label">RMSE</div></div>
            <div class="metric-card"><div class="metric-value">{evaluation_results.get('mse', 'N/A')}</div><div class="metric-label">MSE</div></div>
        </div>"""
    fi_html = ""
    fi = evaluation_results.get("feature_importance", [])
    if fi:
        fi_rows = ""
        for i, f in enumerate(fi[:15], 1):
            pct = round(f["importance"] * 100, 2) if f["importance"] <= 1 else round(f["importance"], 4)
            fi_rows += f'<tr><td>{i}</td><td>{f["feature"]}</td><td><div class="bar-container"><div class="bar" style="width: {min(f["importance"] / fi[0]["importance"] * 100, 100)}%"></div></div></td><td>{pct}</td></tr>'
        fi_html = f"""
        <table class="data-table">
            <tr><th>#</th><th>Feature</th><th>Importance</th><th>Score</th></tr>
            {fi_rows}
        </table>"""
    cleaning_steps_html = ""
    for step in cleaning_log.get("steps", []):
        action = step.get("action", "")
        cleaning_steps_html += f'<li><strong>{action}</strong>: {_summarize_step(step)}</li>'
    fe_steps_html = ""
    for step in feature_log.get("steps", []):
        action = step.get("action", "")
        count = step.get("count", step.get("features_dropped", ""))
        fe_steps_html += f'<li><strong>{action}</strong>: {count} features</li>'
    model_rows = ""
    for c in search_log.get("all_candidates", []):
        if c.get("mean_score", float("-inf")) > float("-inf"):
            model_rows += f'<tr><td>{c["name"]}</td><td>{c["mean_score"]:.4f}</td><td>±{c["std_score"]:.4f}</td></tr>'
    plots_html = ""
    for title, key in [
        ("Model Comparison", "model_comparison"),
        ("Feature Importance", "feature_importance"),
        ("Confusion Matrix", "confusion_matrix"),
        ("Learning Curve", "learning_curve"),
        ("Optimization Results", "optimization_results"),
    ]:
        if key in plots:
            plots_html += f'<div class="chart-container"><h3>{title}</h3><img src="{plots[key]}" alt="{title}"></div>'
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AutoML Report — {dataset_name}</title>
<style>
  * {  margin: 0; padding: 0; box-sizing: border-box; } 
  body {  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: #0a0a1a; color: #e0e0e0; line-height: 1.6; } 
  .container {  max-width: 1200px; margin: 0 auto; padding: 40px 20px; } 
  .header {  text-align: center; padding: 60px 20px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); border-radius: 20px; margin-bottom: 40px; } 
  .header h1 {  font-size: 2.5em; background: linear-gradient(135deg, #00d2ff, #7b2ff7); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 10px; } 
  .header .subtitle {  font-size: 1.1em; color: #a0a0c0; } 
  .hero-stat {  display: inline-block; margin: 20px 15px 0; padding: 15px 30px; background: rgba(0,210,255,0.1); border: 1px solid rgba(0,210,255,0.3); border-radius: 12px; } 
  .hero-stat .label {  font-size: 0.85em; color: #a0a0c0; } 
  .hero-stat .value {  font-size: 1.4em; font-weight: 700; color: #00d2ff; } 
  .section {  background: rgba(26,26,46,0.8); border: 1px solid rgba(255,255,255,0.05); border-radius: 16px; padding: 30px; margin-bottom: 30px; backdrop-filter: blur(10px); } 
  .section h2 {  font-size: 1.5em; margin-bottom: 20px; color: #00d2ff; border-bottom: 2px solid rgba(0,210,255,0.3); padding-bottom: 10px; } 
  .section h3 {  font-size: 1.15em; margin: 15px 0 10px; color: #c0c0e0; } 
  .metrics-grid {  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; } 
  .metric-card {  background: linear-gradient(135deg, #16213e, #1a1a2e); border: 1px solid rgba(0,210,255,0.2); border-radius: 12px; padding: 20px; text-align: center; } 
  .metric-value {  font-size: 2em; font-weight: 700; color: #00d2ff; } 
  .metric-label {  font-size: 0.9em; color: #a0a0c0; margin-top: 5px; } 
  .data-table {  width: 100%; border-collapse: collapse; margin: 15px 0; } 
  .data-table th, .data-table td {  padding: 10px 15px; text-align: left; border-bottom: 1px solid rgba(255,255,255,0.08); } 
  .data-table th {  color: #00d2ff; font-weight: 600; background: rgba(0,210,255,0.05); } 
  .data-table tr:hover {  background: rgba(0,210,255,0.05); } 
  .bar-container {  width: 100%; background: rgba(255,255,255,0.05); border-radius: 4px; overflow: hidden; } 
  .bar {  height: 8px; background: linear-gradient(90deg, #00d2ff, #7b2ff7); border-radius: 4px; } 
  .chart-container {  margin: 20px 0; text-align: center; } 
  .chart-container img {  max-width: 100%; border-radius: 12px; border: 1px solid rgba(255,255,255,0.1); } 
  ul {  list-style: none; padding: 0; } 
  ul li {  padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.05); } 
  ul li strong {  color: #7b2ff7; } 
  .info-grid {  display: grid; grid-template-columns: 1fr 1fr; gap: 10px; } 
  .info-item {  padding: 8px 12px; background: rgba(255,255,255,0.03); border-radius: 8px; } 
  .info-item .key {  color: #a0a0c0; font-size: 0.85em; } 
  .info-item .val {  color: #fff; font-weight: 600; } 
  .footer {  text-align: center; padding: 30px; color: #666; font-size: 0.85em; } 
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>AutoML Report</h1>
    <div class="subtitle">Dataset: {dataset_name} &bull; Generated: {now}</div>
    <div>
      <div class="hero-stat"><div class="label">Best Model</div><div class="value">{best_model_name}</div></div>
      <div class="hero-stat"><div class="label">Primary Metric</div><div class="value">{primary_metric}</div></div>
      <div class="hero-stat"><div class="label">Task Type</div><div class="value">{task_type.title()}</div></div>
    </div>
  </div>
  <div class="section">
    <h2>Dataset Summary</h2>
    <div class="info-grid">
      <div class="info-item"><div class="key">Rows</div><div class="val">{profile.get('n_rows', 'N/A'):,}</div></div>
      <div class="info-item"><div class="key">Columns</div><div class="val">{profile.get('n_columns', 'N/A')}</div></div>
      <div class="info-item"><div class="key">Numeric Features</div><div class="val">{len(profile.get('numeric_columns', []))}</div></div>
      <div class="info-item"><div class="key">Categorical Features</div><div class="val">{len(profile.get('categorical_columns', []))}</div></div>
      <div class="info-item"><div class="key">Total Missing</div><div class="val">{profile.get('total_missing_pct', 0)}%</div></div>
      <div class="info-item"><div class="key">Duplicate Rows</div><div class="val">{profile.get('duplicated_rows', 0)}</div></div>
      <div class="info-item"><div class="key">Target Column</div><div class="val">{profile.get('target_column', 'N/A')}</div></div>
      <div class="info-item"><div class="key">Memory Usage</div><div class="val">{profile.get('memory_usage_mb', 'N/A')} MB</div></div>
    </div>
  </div>
  <div class="section">
    <h2>Data Cleaning</h2>
    <div class="info-grid">
      <div class="info-item"><div class="key">Before</div><div class="val">{cleaning_log.get('original_shape', ['N/A', 'N/A'])}</div></div>
      <div class="info-item"><div class="key">After</div><div class="val">{cleaning_log.get('final_shape', ['N/A', 'N/A'])}</div></div>
    </div>
    <h3>Steps Performed</h3>
    <ul>{cleaning_steps_html}</ul>
  </div>
  <div class="section">
    <h2>Feature Engineering</h2>
    <div class="info-grid">
      <div class="info-item"><div class="key">Features Before</div><div class="val">{feature_log.get('features_before', 'N/A')}</div></div>
      <div class="info-item"><div class="key">Features After</div><div class="val">{feature_log.get('features_after', 'N/A')}</div></div>
      <div class="info-item"><div class="key">Net New</div><div class="val">{feature_log.get('new_features_net', 'N/A')}</div></div>
    </div>
    <h3>Steps</h3>
    <ul>{fe_steps_html}</ul>
  </div>
  <div class="section">
    <h2>Model Search</h2>
    <table class="data-table">
      <tr><th>Model</th><th>CV Score</th><th>Std Dev</th></tr>
      {model_rows}
    </table>
    {plots.get("model_comparison", "") and f'<div class="chart-container"><img src="{plots["model_comparison"]}" alt="Model Comparison"></div>'}
  </div>
  <div class="section">
    <h2>Best Model: {best_model_name}</h2>
    {metrics_html}
  </div>
  <div class="section">
    <h2>Feature Importance</h2>
    {fi_html}
    {plots.get("feature_importance", "") and f'<div class="chart-container"><img src="{plots["feature_importance"]}" alt="Feature Importance"></div>'}
  </div>
  {f'<div class="section"><h2>Confusion Matrix</h2><div class="chart-container"><img src="{plots["confusion_matrix"]}" alt="Confusion Matrix"></div></div>' if "confusion_matrix" in plots else ""}
  {f'<div class="section"><h2>Learning Curve</h2><div class="chart-container"><img src="{plots["learning_curve"]}" alt="Learning Curve"></div></div>' if "learning_curve" in plots else ""}
  {f'<div class="section"><h2>Hyperparameter Optimization</h2><div class="chart-container"><img src="{plots["optimization_results"]}" alt="Optimization Results"></div></div>' if "optimization_results" in plots else ""}
  <div class="footer">
    Generated by AutoML Platform &bull; {now}
  </div>
</div>
</body>
</html>"""
    return html
def _summarize_step(step: dict) -> str:
    action = step.get("action", "")
    if action == "drop_high_missing_columns":
        cols = step.get("columns", [])
        return f"Dropped {len(cols)} column(s): {', '.join(cols[:5])}"
    elif action == "remove_duplicates":
        return f"Removed {step.get('rows_removed', 0)} duplicate rows"
    elif action == "impute_numeric":
        dets = step.get("details", [])
        return f"Imputed {len(dets)} numeric column(s) with median"
    elif action == "impute_categorical":
        dets = step.get("details", [])
        return f"Imputed {len(dets)} categorical column(s) with mode"
    elif action == "clip_outliers_iqr":
        dets = step.get("details", [])
        total = sum(d.get("outliers_clipped", 0) for d in dets)
        return f"Clipped {total} outliers across {len(dets)} column(s)"
    elif action == "encode_categoricals":
        dets = step.get("details", [])
        return f"Encoded {len(dets)} categorical column(s)"
    elif action == "encode_target":
        return f"Encoded target column: {step.get('column', '')}"
    return json.dumps(step, default=str)[:200]
