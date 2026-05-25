import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const emptyApproval = {
  approved: false,
  approved_by: null,
  approved_at: null,
  forecast_id: null,
};

function formatKey(key) {
  return String(key || "").replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function statusClass(value) {
  const v = String(value || "").toLowerCase();
  if (v.includes("fail") || v.includes("error") || v.includes("critical")) return "danger";
  if (v.includes("warn") || v.includes("waiting") || v.includes("pending")) return "warning";
  if (v.includes("approved") || v.includes("active") || v.includes("success") || v.includes("loaded") || v.includes("enabled") || v.includes("healthy")) return "success";
  return "info";
}

function numberValue(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

function hasImpossibleQuantiles(rows) {
  if (!rows || !rows.length) return false;
  const cols = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"];
  return rows.some((row) => cols.some((c) => {
    const v = Number(row[c]);
    return !Number.isFinite(v) || v < -80 || v > 60;
  }));
}

function MetricCard({ title, value, sub, tone = "info" }) {
  return (
    <div className={`metric-card ${tone}`}>
      <span>{title}</span>
      <strong>{value}</strong>
      {sub && <small>{sub}</small>}
    </div>
  );
}

function Sparkline({ values, tone = "cyan" }) {
  const safe = values && values.length ? values.map(Number).filter((v) => Number.isFinite(v)) : [0, 1, 0];
  const width = 320;
  const height = 96;
  const max = Math.max(...safe);
  const min = Math.min(...safe);
  const span = max - min || 1;
  const points = safe
    .map((v, i) => {
      const x = safe.length === 1 ? 0 : (i / (safe.length - 1)) * width;
      const y = height - ((v - min) / span) * (height - 16) - 8;
      return `${x},${y}`;
    })
    .join(" ");
  return (
    <svg className={`spark ${tone}`} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
      <polyline points={points} />
    </svg>
  );
}

function QuantileChart({ rows }) {
  if (!rows || rows.length === 0) return <div className="chart-caption">Run the real pipeline to generate quantiles.</div>;
  const horizons = rows.map((r) => Number(r.horizon));
  const series = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"];
  const allValues = rows.flatMap((r) => series.map((s) => Number(r[s])).filter((v) => Number.isFinite(v)));
  const width = 740;
  const height = 280;
  const pad = 34;
  const minX = Math.min(...horizons);
  const maxX = Math.max(...horizons);
  const minY = Math.min(...allValues);
  const maxY = Math.max(...allValues);
  const x = (h) => pad + ((h - minX) / (maxX - minX || 1)) * (width - 2 * pad);
  const y = (v) => height - pad - ((v - minY) / (maxY - minY || 1)) * (height - 2 * pad);
  const colors = {
    "q0.025": "#60a5fa",
    "q0.25": "#22d3ee",
    "q0.5": "#f8fafc",
    "q0.75": "#34d399",
    "q0.975": "#a78bfa",
  };
  return (
    <div className="quantile-chart-wrap">
      <svg className="quantile-chart" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
        {[0, 1, 2, 3].map((i) => (
          <line key={i} x1={pad} x2={width - pad} y1={pad + i * 62} y2={pad + i * 62} className="grid-line" />
        ))}
        {series.map((s) => {
          const points = rows.map((r) => `${x(Number(r.horizon))},${y(Number(r[s]))}`).join(" ");
          return <polyline key={s} points={points} style={{ stroke: colors[s] }} />;
        })}
      </svg>
      <div className="legend-row">
        {series.map((s) => <span key={s}><i style={{ background: colors[s] }} />{s}</span>)}
      </div>
    </div>
  );
}

function formatCell(value, key) {
  if (value === null || value === undefined) return "";
  const numericKeys = new Set([
    "t2m", "d2m", "tp", "tcc", "predicted_residual", "t2m_corrected",
    "q0.025", "q0.25", "q0.5", "q0.75", "q0.975",
  ]);
  if (numericKeys.has(key) && Number.isFinite(Number(value))) {
    return Number(value).toFixed(key === "tp" || key === "tcc" ? 4 : 2);
  }
  return String(value);
}

function DataTable({ rows, columns, emptyText = "No data yet." }) {
  if (!rows || rows.length === 0) return <div className="empty-table">{emptyText}</div>;
  const cols = columns || Object.keys(rows[0] || {});
  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead>
          <tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={idx}>{cols.map((c) => <td key={c}>{formatCell(row[c], c)}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function App() {
  const [data, setData] = useState(null);
  const [logs, setLogs] = useState([]);
  const [health, setHealth] = useState(null);
  const [reviewer, setReviewer] = useState("Team reviewer");
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadInfo, setUploadInfo] = useState(null);
  const [outputPath, setOutputPath] = useState("data/output/react_real_pipeline_forecast.csv");
  const [exportInfo, setExportInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const approval = data?.approval || emptyApproval;
  const reports = data?.reports || {};
  const dq = reports.data_quality || {};
  const model = reports.model_inference || {};
  const quantile = reports.quantile || {};

  const loadLogs = async () => {
    try {
      const res = await fetch(`${API_BASE}/logs?limit=80&_=${Date.now()}`, { cache: "no-store" });
      const result = await res.json();
      setLogs(result.logs || []);
    } catch (e) {
      console.error(e);
    }
  };

  const loadHealth = async () => {
    try {
      const res = await fetch(`${API_BASE}/health?_=${Date.now()}`, { cache: "no-store" });
      const result = await res.json();
      setHealth(result);
    } catch (e) {
      console.error(e);
    }
  };

  const uploadForecastFile = async () => {
    if (!selectedFile) {
      throw new Error("Choose a CSV file first. The real pipeline does not run a hidden default file.");
    }
    const form = new FormData();
    form.append("file", selectedFile);
    const res = await fetch(`${API_BASE}/upload-forecast`, { method: "POST", body: form });
    const result = await res.json();
    if (!res.ok) throw new Error(result.detail || "Upload failed");
    setUploadInfo(result);
    setData(null);
    setExportInfo(null);
    return result;
  };

  const uploadForecast = async () => {
    setLoading(true);
    setError("");
    try {
      await uploadForecastFile();
      await Promise.all([loadLogs(), loadHealth()]);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  const runRealPipeline = async () => {
    setLoading(true);
    setError("");
    setExportInfo(null);
    // Clear old results immediately. This prevents stale impossible quantiles from a previous backend run
    // from remaining visible if the new run fails a safety check.
    setData(null);
    try {
      // If the user selected a CSV but did not press Upload, upload it first.
      // This prevents the common bug where the backend keeps using an older forecast file.
      if (selectedFile && uploadInfo?.filename !== selectedFile.name) {
        await uploadForecastFile();
      }
      const res = await fetch(`${API_BASE}/forecast?_=${Date.now()}`, { cache: "no-store" });
      const result = await res.json();
      if (!res.ok) {
        const detail = typeof result.detail === "object" ? JSON.stringify(result.detail) : result.detail;
        throw new Error(detail || "Real pipeline failed");
      }
      if (hasImpossibleQuantiles(result.quantiles)) {
        throw new Error("Frontend safety check blocked impossible temperature quantiles. Restart the fixed backend and rerun the pipeline.");
      }
      setData(result);
      await Promise.all([loadLogs(), loadHealth()]);
    } catch (e) {
      setData(null);
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  const approveForecast = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviewer }),
      });
      const result = await res.json();
      if (!res.ok) throw new Error(result.detail || "Approval failed");
      setData((prev) => prev ? { ...prev, approval: result, alerts: [...(prev.alerts || []), { level: "success", title: "Forecast approved", text: `Approved by ${result.approved_by}` }] } : prev);
      await loadLogs();
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  const resetApproval = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/reset-approval`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ forecast_id: data?.forecast_id || null }),
      });
      const result = await res.json();
      if (!res.ok) throw new Error(result.detail || "Reset failed");
      setData((prev) => prev ? { ...prev, approval: result } : prev);
      await loadLogs();
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  const resetBackendState = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/reset-state`, { method: "POST" });
      const result = await res.json();
      if (!res.ok) throw new Error(result.detail || "Reset failed");
      setData(null);
      setExportInfo(null);
      await Promise.all([loadLogs(), loadHealth()]);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  const exportCsv = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ output_path: outputPath }),
      });
      const result = await res.json();
      if (!res.ok) {
        const detail = typeof result.detail === "object" ? JSON.stringify(result.detail) : result.detail;
        throw new Error(detail || "Export failed");
      }
      setExportInfo(result);
      await loadLogs();
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHealth();
    loadLogs();
  }, []);

  const residualValues = useMemo(() => (data?.corrected_preview || []).map((d) => Number(d.predicted_residual)).filter(Number.isFinite), [data]);
  const correctedValues = useMemo(() => (data?.corrected_preview || []).map((d) => Number(d.t2m_corrected)).filter(Number.isFinite), [data]);
  const rawValues = useMemo(() => (data?.corrected_preview || []).map((d) => Number(d.t2m)).filter(Number.isFinite), [data]);
  const alerts = data?.alerts || [];

  return (
    <div className="page">
      <header className="dashboard-header">
        <div>
          <div className="eyebrow">Real NWP CSV · PyTorch residual correction · quantile forecast</div>
          <h1>MeteoAgents Real Pipeline Dashboard</h1>
          <p>{data?.region || "React + FastAPI frontend connected to the real MeteoAgents backend. Upload a real NWP CSV before running."}</p>
        </div>
        <div className="header-actions">
          <div className={`system-status ${health?.status === "warning" ? "warning" : "success"}`}>
            <span /> {health?.status === "warning" ? "System Warning" : "System Healthy"}
          </div>
          <button onClick={runRealPipeline} disabled={loading}>{loading ? "Running..." : "Run Real Pipeline"}</button>
        </div>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <div className="layout">
        <aside className="sidebar">
          <section className="panel compact">
            <h2>Controls</h2>
            <label>Upload real NWP forecast CSV</label>
            <input type="file" accept=".csv" onChange={(e) => setSelectedFile(e.target.files?.[0] || null)} />
            <button className="secondary full" onClick={uploadForecast} disabled={loading}>Upload CSV</button>
            <button className="secondary full" onClick={resetBackendState} disabled={loading}>Clear Old Results</button>
            {uploadInfo && <p className="small-note">Active uploaded file: <b>{uploadInfo.filename}</b><br />Rows estimate: {uploadInfo.row_count_estimate}<br />Saved as: {uploadInfo.saved_path}</p>}
            {!uploadInfo && <p className="small-note warning-note">No active upload yet. The pipeline will not use the old 05/01 file automatically.</p>}
            <button className="full" onClick={runRealPipeline} disabled={loading}>Run Data Cleaning + PyTorch + Quantiles</button>
          </section>

          <section className="panel compact">
            <h2>Model Artifacts</h2>
            {(health?.model_artifacts?.files || data?.model_artifacts?.files || []).map((file) => (
              <div className="file-row" key={file.name}>
                <span>{file.name}</span>
                <strong>{file.exists && file.size_bytes > 0 ? (file.size_bytes < 1024 ? `${file.size_bytes} B` : `${Math.round(file.size_bytes / 1024)} KB`) : "Missing"}</strong>
              </div>
            ))}
          </section>

          <section className="panel compact">
            <h2>Trace Context</h2>
            <div className="trace-item"><span>Uploaded file</span><strong>{data?.uploaded_filename || uploadInfo?.filename || health?.uploaded_filename || "-"}</strong></div>
            <div className="trace-item"><span>Forecast date</span><strong>{data?.forecast_date || health?.forecast_date || "-"}</strong></div>
            <div className="trace-item"><span>Forecast ID</span><strong>{data?.forecast_id || "-"}</strong></div>
            <div className="trace-item"><span>Run time</span><strong>{data?.generated_at || "-"}</strong></div>
            <div className="trace-item"><span>Input</span><strong>{data?.input_path || health?.current_input_path || "No uploaded file"}</strong></div>
            <div className="trace-item"><span>API</span><strong>{API_BASE}</strong></div>
            <div className="trace-item"><span>Backend version</span><strong>{data?.pipeline_version || health?.pipeline_version || "unknown"}</strong></div>
          </section>
        </aside>

        <main className="main-content">
          <section className="panel pipeline-panel">
            <div className="section-head">
              <h2>Real Workflow Pipeline</h2>
              <span className="badge">Real NWP pipeline</span>
            </div>
            <div className="workflow real-workflow">
              {[
                ["Upload", uploadInfo || data ? "success" : "warning"],
                ["Data Quality", dq.valid ? "success" : "warning"],
                ["PyTorch Correction", model.valid ? "success" : "warning"],
                ["Quantiles", quantile.valid ? "success" : "warning"],
                ["Human Approval", approval.approved ? "success" : "warning"],
                ["Export", exportInfo ? "success" : "warning"],
              ].map(([step, tone], i) => (
                <div className="step" key={step}>
                  <div className={`step-icon ${tone}`}>{i + 1}</div>
                  <span>{step}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="panel compact active-file-panel">
            <div className="active-file-grid">
              <div><span>Active uploaded file</span><strong>{data?.uploaded_filename || uploadInfo?.filename || "No file uploaded"}</strong></div>
              <div><span>Forecast date used by pipeline</span><strong>{data?.forecast_date || "Run pipeline to infer date"}</strong></div>
              <div><span>Input path used</span><strong>{data?.input_path || uploadInfo?.saved_path || "Waiting for upload"}</strong></div>
            </div>
          </section>

          <section className="metrics-grid">
            <MetricCard title="Cleaned Rows" value={dq.row_count_cleaned ?? "-"} sub={`${dq.row_count_original ?? "-"} original rows`} tone="info" />
            <MetricCard title="Rows Predicted" value={model.rows_predicted ?? "-"} sub="PyTorch inference" tone={model.valid ? "success" : "warning"} />
            <MetricCard title="Residual Mean" value={numberValue(model.predicted_residual_mean, 3)} sub="predicted correction" tone="info" />
            <MetricCard title="Quantile Rows" value={quantile.row_count ?? "-"} sub="expected 28" tone={quantile.valid ? "success" : "warning"} />
            <MetricCard title="Approval" value={approval.approved ? "Approved" : "Pending"} sub={approval.approved_by || "human review"} tone={approval.approved ? "success" : "warning"} />
          </section>

          <section className="panel">
            <div className="section-head">
              <div>
                <h2>Data Quality Report</h2>
                <p>Real forecast CSV validation before model inference. Raw NWP temperature columns may still appear in Kelvin here; Celsius conversion is applied during PyTorch inference.</p>
              </div>
              <span className={`badge ${dq.valid ? "" : "purple"}`}>{dq.valid ? "Valid" : "Waiting"}</span>
            </div>
            <div className="mini-report-grid">
              <div><span>Removed leadtime 0</span><strong>{dq.removed_leadtime_0_rows ?? "-"}</strong></div>
              <div><span>Duplicates</span><strong>{dq.duplicate_rows ?? "-"}</strong></div>
              <div><span>Leadtime range</span><strong>{dq.leadtime_min ?? "-"} – {dq.leadtime_max ?? "-"}</strong></div>
              <div><span>Missing values</span><strong>{dq.missing_values ? Object.keys(dq.missing_values).length : 0} columns</strong></div>
            </div>
            <DataTable rows={data?.cleaned_preview || []} columns={["valid_time", "member", "leadtime_hours", "t2m", "d2m", "tp", "tcc"]} emptyText="Run the real pipeline to preview cleaned rows." />
          </section>

          <section className="panel">
            <div className="section-head">
              <div>
                <h2>PyTorch Residual Correction</h2>
                <p>The model predicts residual = observed temperature − raw t2m, then computes corrected t2m.</p>
              </div>
              <span className="badge purple">PyTorch Model</span>
            </div>
            <div className="mini-report-grid">
              <div><span>Residual min</span><strong>{numberValue(model.predicted_residual_min, 3)}</strong></div>
              <div><span>Residual max</span><strong>{numberValue(model.predicted_residual_max, 3)}</strong></div>
              <div><span>Corrected min</span><strong>{numberValue(model.t2m_corrected_min, 2)}°C</strong></div>
              <div><span>Corrected max</span><strong>{numberValue(model.t2m_corrected_max, 2)}°C</strong></div>
            </div>
            <div className="charts-grid two">
              <div className="chart-panel embedded"><h2>Predicted Residual Preview</h2><Sparkline values={residualValues} tone="purple" /></div>
              <div className="chart-panel embedded"><h2>Raw t2m vs Corrected Signal</h2><Sparkline values={rawValues.concat(correctedValues)} tone="cyan" /></div>
            </div>
            <DataTable rows={data?.corrected_preview || []} columns={["valid_time", "leadtime_hours", "member", "t2m", "predicted_residual", "t2m_corrected"]} emptyText="Run the real pipeline to preview corrected member rows." />
          </section>

          <section className="panel">
            <div className="section-head">
              <div>
                <h2>Quantile Forecast Output</h2>
                <p>Final probabilistic forecast computed from corrected ensemble members.</p>
              </div>
              <span className="badge">Submission Format</span>
            </div>
            {hasImpossibleQuantiles(data?.quantiles || []) && <div className="error-banner">Impossible temperature values detected. The table is blocked by frontend safety rules.</div>}
            <QuantileChart rows={hasImpossibleQuantiles(data?.quantiles || []) ? [] : (data?.quantiles || [])} />
            <DataTable rows={data?.quantiles || []} columns={["forecast_date", "target", "horizon", "q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]} emptyText="Run the real pipeline to generate quantiles." />
          </section>
        </main>

        <aside className="rightbar">
          <section className="panel compact alerts-panel">
            <h2>Alerts</h2>
            {(alerts.length ? alerts : [{ level: "info", title: "Ready", text: "Upload a real forecast CSV, then run the pipeline." }]).map((alert, i) => (
              <div className={`alert ${alert.level === "critical" ? "critical" : alert.level}`} key={i}>
                <strong>{alert.title}</strong>
                <p>{alert.text}</p>
              </div>
            ))}
          </section>

          <section className="panel compact approval-panel">
            <h2>Human Approval & Export</h2>
            {approval.approved ? (
              <div className="approved-box">
                Approved by {approval.approved_by}<br />
                <small>{approval.approved_at}</small>
                <button className="secondary full" onClick={resetApproval} disabled={loading}>Reset Approval</button>
              </div>
            ) : (
              <>
                <p>The real quantile forecast requires human approval before CSV export.</p>
                <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Reviewer name" />
                <button className="approve full" onClick={approveForecast} disabled={loading || !data?.quantiles?.length}>Approve Forecast</button>
              </>
            )}
            <label>Output CSV path</label>
            <input value={outputPath} onChange={(e) => setOutputPath(e.target.value)} />
            <button className="full" onClick={exportCsv} disabled={loading || !approval.approved || !data?.quantiles?.length}>Export CSV</button>
            {exportInfo && <a className="download-link" href={`${API_BASE}/download-output`}>Download exported CSV</a>}
          </section>

          <section className="panel compact">
            <h2>System Monitoring</h2>
            {Object.entries(data?.monitoring || health || {}).filter(([key]) => key !== "model_artifacts").map(([key, value]) => (
              <div className="info-row" key={key}>
                <span>{formatKey(key)}</span>
                <strong className={statusClass(value)}>{typeof value === "object" ? JSON.stringify(value) : String(value)}</strong>
              </div>
            ))}
          </section>
        </aside>
      </div>

      <section className="panel logs-panel">
        <div className="section-head">
          <div>
            <h2>Agent Activity Logs</h2>
            <p>Latest JSONL events produced by the real agents and tools.</p>
          </div>
          <button className="secondary" onClick={loadLogs}>Refresh Logs</button>
        </div>
        <div className="log-table">
          <div className="log-header"><span>Timestamp</span><span>Agent</span><span>Action</span><span>Status</span></div>
          {logs.slice(-16).reverse().map((log, index) => (
            <div className="log-row" key={index}>
              <span>{log.timestamp}</span>
              <strong>{log.agent}</strong>
              <span>{log.action}</span>
              <em className={statusClass(log.status)}>{log.status}</em>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

export default App;
