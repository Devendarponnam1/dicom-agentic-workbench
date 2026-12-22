import { useCallback, useEffect, useMemo, useState } from "react";
import "./auth.css";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BadgeCheck,
  Bell,
  BookOpenCheck,
  BrainCircuit,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Clock3,
  Database,
  FileImage,
  Fingerprint,
  Gauge,
  Layers3,
  LoaderCircle,
  LockKeyhole,
  Menu,
  Microscope,
  MoreHorizontal,
  Play,
  ScanLine,
  Shield,
  Sparkles,
  Stethoscope,
  SunMedium,
  X,
} from "lucide-react";

type Study = {
  study_id: string;
  label: string;
  patient_id: string;
  modality: string;
  description: string;
  slice_count: number;
  received_at: string;
  workflow_status: "Needs review" | "Reviewed";
  priority: "Routine" | "Expedited";
  age_minutes: number;
};

type WorkflowEvent = {
  step_id: string;
  agent: string;
  status: "complete" | "flag";
  summary: string;
  provenance: string;
  duration_ms: number;
};

type AiStatus = {
  mode: "demo" | "provider-ready" | "provider" | "provider-error";
  provider: string;
  model: string | null;
  configured: boolean;
  safety_mode: string;
  error?: string | null;
};

type WorkflowResult = {
  summary_mode: "demo" | "provider" | "provider-error";
  summary_provider: string;
  summary_model: string | null;
  summary_error: string | null;
  events: WorkflowEvent[];
};

type MonitoringMetric = {
  id: string;
  label: string;
  numerator: number;
  denominator: number;
  value_percent: number;
  explanation: string;
};

type Monitoring = {
  cohort_label: string;
  cohort_size: number;
  metrics: MonitoringMetric[];
  caveat: string;
};

type ModelEvaluation = {
  version: string;
  task: string;
  algorithm: string;
  dataset_label: string;
  sample_count: number;
  train_count: number;
  test_count: number;
  metrics: { accuracy: number; precision_macro: number; recall_macro: number; f1_macro: number };
  feature_importance: { feature: string; importance: number }[];
  confusion_matrix: number[][];
  caveat: string;
};

type Account = { id: string; full_name: string; email: string };

const API = "/api";
const agentIcons = [Database, Fingerprint, ScanLine, Gauge, BookOpenCheck];

function App() {
  const [account, setAccount] = useState<Account | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState("");
  const [studies, setStudies] = useState<Study[]>([]);
  const [selectedId, setSelectedId] = useState("phantom-01");
  const [slice, setSlice] = useState(6);
  const [windowWidth, setWindowWidth] = useState(65536);
  const [windowLevel, setWindowLevel] = useState(32768);
  const [events, setEvents] = useState<WorkflowEvent[]>([]);
  const [monitoring, setMonitoring] = useState<Monitoring | null>(null);
  const [modelEvaluations, setModelEvaluations] = useState<ModelEvaluation[]>([]);
  const [pacsConnected, setPacsConnected] = useState(false);
  const [aiStatus, setAiStatus] = useState<AiStatus | null>(null);
  const [summaryStatus, setSummaryStatus] = useState<AiStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [workflowLoading, setWorkflowLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeView, setActiveView] = useState("workbench");
  const [mobileMenu, setMobileMenu] = useState(false);

  const selectedStudy = useMemo(
    () => studies.find((study) => study.study_id === selectedId),
    [studies, selectedId],
  );
  const imageUrl = `${API}/studies/${selectedId}/slices/${slice - 1}.png?window=${windowWidth}&level=${windowLevel}`;

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [studyResponse, metricsResponse, pacsResponse, aiResponse, modelResponse] = await Promise.all([
        fetch(`${API}/studies`, { credentials: "same-origin" }),
        fetch(`${API}/monitoring`, { credentials: "same-origin" }),
        fetch(`${API}/pacs/status`, { credentials: "same-origin" }),
        fetch(`${API}/ai/status`, { credentials: "same-origin" }),
        fetch(`${API}/ml/evaluations`, { credentials: "same-origin" }),
      ]);
      if (!studyResponse.ok || !metricsResponse.ok || !pacsResponse.ok || !aiResponse.ok || !modelResponse.ok) {
        throw new Error("The demo API returned an unsuccessful response.");
      }
      const [studyData, metricsData, pacsData, aiData, modelData] = await Promise.all([
        studyResponse.json(),
        metricsResponse.json(),
        pacsResponse.json(),
        aiResponse.json(),
        modelResponse.json(),
      ]);
      setStudies(studyData);
      setMonitoring(metricsData);
      setPacsConnected(pacsData.connected);
      setAiStatus(aiData);
      setModelEvaluations(modelData.evaluations);
      if (!studyData.some((study: Study) => study.study_id === selectedId)) {
        setSelectedId(studyData[0]?.study_id ?? "");
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not reach the demo API.");
    } finally {
      setLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    let active = true;
    fetch(`${API}/auth/me`, { credentials: "same-origin" })
      .then(async (response) => response.ok ? response.json() : null)
      .then((user: Account | null) => {
        if (active) setAccount(user);
      })
      .catch(() => {
        if (active) setAccount(null);
      })
      .finally(() => {
        if (active) setAuthReady(true);
      });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (account) void refresh();
  }, [account, refresh]);

  useEffect(() => {
    if (!account) return;
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${scheme}//${window.location.host}/api/ws/agents`);
    socket.onmessage = (message) => {
      const update = JSON.parse(message.data) as {
        type: string;
        study_id?: string;
        event?: WorkflowEvent;
      };
      if (update.study_id && update.study_id !== selectedId) return;
      if (update.type === "run_started") {
        setEvents([]);
        setWorkflowLoading(true);
      } else if (update.type === "agent_step" && update.event) {
        setEvents((current) => [
          ...current.filter((item) => item.step_id !== update.event?.step_id),
          update.event as WorkflowEvent,
        ]);
      } else if (update.type === "run_completed") {
        setWorkflowLoading(false);
      }
    };
    return () => socket.close();
  }, [account, selectedId]);

  const submitAuth = async (form: FormData) => {
    setAuthBusy(true);
    setAuthError("");
    const payload = {
      email: String(form.get("email") ?? ""),
      password: String(form.get("password") ?? ""),
      ...(authMode === "signup" ? { full_name: String(form.get("full_name") ?? "") } : {}),
    };
    if (authMode === "signup" && form.get("password") !== form.get("confirm_password")) {
      setAuthError("The passwords do not match.");
      setAuthBusy(false);
      return;
    }
    try {
      const response = await fetch(`${API}/auth/${authMode}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Sign-in failed.");
      setAccount(result as Account);
    } catch (cause) {
      setAuthError(cause instanceof Error ? cause.message : "Could not sign in.");
    } finally {
      setAuthBusy(false);
    }
  };

  const signOut = async () => {
    await fetch(`${API}/auth/logout`, { method: "POST", credentials: "same-origin" });
    setAccount(null);
    setStudies([]);
    setEvents([]);
  };

  if (!authReady) {
    return <div className="auth-loading"><Activity size={21} /> Preparing secure demo workspace…</div>;
  }
  if (!account) {
    return <AuthScreen mode={authMode} setMode={setAuthMode} busy={authBusy} error={authError} onSubmit={submitAuth} />;
  }

  const runWorkflow = async () => {
    setWorkflowLoading(true);
    setError("");
    setSummaryStatus(null);
    try {
      const response = await fetch(`${API}/studies/${selectedId}/workflow`, { method: "POST" });
      if (!response.ok) throw new Error("Workflow could not be completed.");
      const result: WorkflowResult = await response.json();
      setEvents(result.events);
      setSummaryStatus({
        mode: result.summary_mode,
        provider: result.summary_provider,
        model: result.summary_model,
        configured: result.summary_mode === "provider",
        safety_mode: "strict",
        error: result.summary_error,
      });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Workflow could not be completed.");
    } finally {
      setWorkflowLoading(false);
    }
  };

  const markReviewed = async () => {
    try {
      const response = await fetch(`${API}/studies/${selectedId}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviewed: true }),
      });
      if (!response.ok) throw new Error("Review state could not be updated.");
      setStudies((current) =>
        current.map((study) =>
          study.study_id === selectedId ? { ...study, workflow_status: "Reviewed" } : study,
        ),
      );
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Review state could not be updated.");
    }
  };

  const navigate = (view: string) => {
    setActiveView(view);
    setMobileMenu(false);
    if (view === "monitoring") {
      document.getElementById("monitoring")?.scrollIntoView({ behavior: "smooth" });
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const currentStep = events.length ? events.length : 0;
  const activeStudies = studies.filter((study) => study.workflow_status === "Needs review").length;

  return (
    <div className="app-shell">
      {mobileMenu && <button className="mobile-backdrop" onClick={() => setMobileMenu(false)} aria-label="Close navigation" />}
      <aside className={`sidebar ${mobileMenu ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Activity size={19} strokeWidth={2.5} /></div>
          <div className="brand-copy"><strong>arcwell</strong><span>IMAGING INTELLIGENCE</span></div>
          <button className="icon-btn mobile-close" onClick={() => setMobileMenu(false)} aria-label="Close menu"><X size={18} /></button>
        </div>
        <div className="workspace-switch"><span className="workspace-avatar">R</span><span><b>Research workspace</b><small>Demo environment</small></span><ChevronDown size={15} /></div>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="main-nav" aria-label="Main navigation">
          <button className={activeView === "workbench" ? "nav-item active" : "nav-item"} onClick={() => navigate("workbench")}><Layers3 size={17} /> Workbench <span className="nav-count">{studies.length}</span></button>
          <button className={activeView === "monitoring" ? "nav-item active" : "nav-item"} onClick={() => navigate("monitoring")}><Gauge size={17} /> Monitoring <span className="nav-dot" /></button>
          <button className="nav-item" onClick={() => navigate("workbench")}><BrainCircuit size={17} /> Agent runs</button>
          <button className="nav-item" onClick={() => navigate("workbench")}><Database size={17} /> Data sources</button>
        </nav>
        <div className="nav-caption">STUDY QUEUE <button className="mini-add" aria-label="Study queue options"><MoreHorizontal size={15} /></button></div>
        <div className="queue-summary"><span className="queue-pulse" /> LIVE QUEUE <b>{activeStudies.toString().padStart(2, "0")}</b></div>
        <nav className="study-nav" aria-label="Synthetic study queue">
          {studies.map((study) => (
            <button key={study.study_id} className={study.study_id === selectedId ? "study-nav-item selected" : "study-nav-item"} onClick={() => { setSelectedId(study.study_id); setSlice(6); setEvents([]); setSummaryStatus(null); }}>
              <span className="study-nav-icon"><FileImage size={16} /></span><span className="study-nav-copy"><b>{study.label}</b><small>{study.modality} · {study.age_minutes}m ago</small></span>{study.workflow_status === "Reviewed" && <Check size={14} className="review-check" />}
            </button>
          ))}
          {!studies.length && !loading && <p className="sidebar-empty">No synthetic studies loaded.</p>}
        </nav>
        <div className="sidebar-bottom">
          <div className="privacy-card"><div className="privacy-icon"><Shield size={16} /></div><div><b>Privacy-first demo</b><span>Synthetic data only</span></div><BadgeCheck size={15} /></div>
          <button className="profile-button" onClick={() => void signOut()} title="Sign out"><span className="profile-avatar">{account.full_name.split(/\s+/).map((part) => part[0]).slice(0, 2).join("").toUpperCase()}</span><span><b>{account.full_name}</b><small>{account.email} · Sign out</small></span><MoreHorizontal size={18} /></button>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left"><button className="icon-btn mobile-menu" onClick={() => setMobileMenu(true)} aria-label="Open menu"><Menu size={19} /></button><span className="breadcrumb-muted">Workspace</span><ChevronRight size={14} /><span className="breadcrumb-current">{activeView === "monitoring" ? "Monitoring" : "Imaging workbench"}</span><span className="demo-pill"><span /> SYNTHETIC DEMO</span></div>
          <div className="topbar-actions"><div className={`connection-pill ${pacsConnected ? "connected" : ""}`}><span />{pacsConnected ? "Orthanc connected" : "Mock PACS active"}</div><button className="icon-btn" title="Help"><CircleHelp size={18} /></button><button className="icon-btn notification-btn" title="Notifications"><Bell size={18} /><i /></button><span className="top-avatar">JD</span></div>
        </header>

        <div className="page-content">
          <section className="page-heading">
            <div><div className="eyebrow"><span className="eyebrow-line" /> IMAGING OPERATIONS <span className="eyebrow-separator">/</span> SANDBOX</div><h1>{activeView === "monitoring" ? "Model monitoring" : "Imaging workbench"}</h1><p>{activeView === "monitoring" ? "Transparent metrics from a fixed synthetic evaluation cohort." : "A human-centered view of your synthetic imaging workflow."}</p></div>
            <div className="heading-actions"><span className="last-updated"><span className="live-dot" /> LIVE DEMO</span><button className="button button-outline" onClick={() => void refresh()}><Activity size={15} /> Refresh</button></div>
          </section>

          <div className="safety-banner"><div className="safety-icon"><LockKeyhole size={15} /></div><div><b>Research environment · synthetic data only</b><span>This workbench is not for clinical use. Never upload real patient data or PHI.</span></div><button className="safety-close" aria-label="Dismiss safety notice"><X size={16} /></button></div>
          {error && <div className="error-banner" role="alert"><CircleHelp size={16} />{error}<button onClick={() => setError("")} aria-label="Dismiss error"><X size={15} /></button></div>}

          {loading && !studies.length ? <div className="loading-state"><LoaderCircle className="spin" size={24} /><span>Loading synthetic study workspace…</span></div> : (
            <>
              {activeView !== "monitoring" && (
                <>
                  <section className="stat-grid">
                    <StatCard icon={<Layers3 size={17} />} label="Studies in queue" value={studies.length.toString().padStart(2, "0")} note="Synthetic phantom studies" trend="Stable" />
                    <StatCard icon={<Clock3 size={17} />} label="Awaiting review" value={activeStudies.toString().padStart(2, "0")} note="Human checkpoint required" trend="Action needed" warm />
                    <StatCard icon={<BrainCircuit size={17} />} label="Agent steps" value="05" note="Bounded · auditable · non-diagnostic" trend="Ready" />
                    <StatCard icon={<Shield size={17} />} label="Privacy status" value="Protected" note="Generated synthetic data" trend="No PHI" safe />
                  </section>
                  <div className="workbench-grid">
                    <section className="panel viewer-panel">
                      <div className="panel-heading viewer-heading"><div><div className="section-title"><span className="panel-icon"><Microscope size={16} /></span> Study viewer <span className="viewer-badge">SYNTHETIC</span></div><p>{selectedStudy ? selectedStudy.description : "Select a synthetic study"}</p></div><button className="icon-btn" title="Viewer options"><MoreHorizontal size={19} /></button></div>
                      <div className="study-meta-row"><span><b>{selectedStudy?.label ?? "—"}</b><small>{selectedStudy?.patient_id ?? "No study"}</small></span><span className="modality-badge">OT</span><span className="meta-divider" /><span><small>STUDY DATE</small><b>22 DEC 2026</b></span><span className="meta-divider" /><span className="series-field"><small>SERIES</small><b>1 series · {selectedStudy?.slice_count ?? 0} images</b></span><button className="meta-open" title="Study details"><MoreHorizontal size={18} /></button></div>
                      <div className="viewer-stage">
                        <div className="viewer-label"><span>AXIAL · SYNTHETIC PHANTOM</span><span>W {windowWidth} / L {windowLevel}</span></div>
                        <div className="image-frame">
                          {selectedStudy ? <img src={imageUrl} alt={`Synthetic phantom slice ${slice}`} /> : <div className="image-placeholder"><FileImage size={28} /><span>Select a synthetic study</span></div>}
                          <div className="image-overlay overlay-top-left">SYNTHETIC<br />PHANTOM</div><div className="image-overlay overlay-top-right">OT<br />{selectedStudy?.patient_id}</div><div className="image-overlay overlay-bottom-left">SLICE {slice.toString().padStart(2, "0")} / {selectedStudy?.slice_count.toString().padStart(2, "0")}</div><div className="image-overlay overlay-bottom-right">128 × 128 px<br />16-bit MONO</div>
                          <div className="orientation orientation-top">A</div><div className="orientation orientation-bottom">P</div><div className="orientation orientation-left">R</div><div className="orientation orientation-right">L</div>
                        </div>
                        <div className="viewer-controls"><button className="icon-btn" onClick={() => setSlice((value) => Math.max(1, value - 1))} aria-label="Previous slice"><ChevronLeft size={17} /></button><div className="slice-control"><span>SLICE</span><input aria-label="Slice position" type="range" min="1" max={selectedStudy?.slice_count ?? 12} value={slice} onChange={(event) => setSlice(Number(event.target.value))} /><b>{slice} <span>/ {selectedStudy?.slice_count ?? 12}</span></b></div><button className="icon-btn" onClick={() => setSlice((value) => Math.min(selectedStudy?.slice_count ?? 12, value + 1))} aria-label="Next slice"><ChevronRight size={17} /></button><div className="control-divider" /><button className="window-button" onClick={() => { setWindowWidth((value) => value === 65536 ? 32000 : 65536); setWindowLevel((value) => value === 32768 ? 30000 : 32768); }}><SunMedium size={16} /><span>W/L</span></button></div>
                      </div>
                      <div className="viewer-footer"><span><span className="green-dot" /> DICOM parsed with pydicom</span><span>Slice navigation · window/level controls</span></div>
                    </section>

                    <section className="panel worklist-panel">
                      <div className="panel-heading"><div><div className="section-title"><span className="panel-icon panel-icon-blue"><Activity size={16} /></span> Worklist <span className="counter-badge">{studies.length}</span></div><p>Generated phantom studies</p></div><button className="icon-btn" title="Worklist options"><MoreHorizontal size={19} /></button></div>
                      <div className="table-scroll"><table className="study-table"><thead><tr><th>STUDY</th><th>PRIORITY</th><th>STATUS</th></tr></thead><tbody>
                        {studies.map((study) => <tr key={study.study_id} onClick={() => { setSelectedId(study.study_id); setEvents([]); setSummaryStatus(null); }} className={study.study_id === selectedId ? "row-selected" : ""}><td><div className="study-name-cell"><span className="study-file-icon"><FileImage size={15} /></span><span><b>{study.label}</b><small>{study.patient_id}</small></span></div></td><td><span className={`priority ${study.priority === "Expedited" ? "priority-warm" : ""}`}><i />{study.priority}</span></td><td><span className={`status-badge ${study.workflow_status === "Reviewed" ? "status-done" : ""}`}>{study.workflow_status === "Reviewed" ? "Reviewed" : "Review"}</span></td></tr>)}
                      </tbody></table></div>
                      <div className="worklist-foot"><span><span className="green-dot" /> All records are synthetic</span><button onClick={() => navigate("workbench")}>View queue <ChevronRight size={14} /></button></div>
                    </section>
                  </div>

                  <section className="panel agents-panel">
                    <div className="panel-heading agent-panel-heading"><div><div className="section-title"><span className="panel-icon panel-icon-purple"><Sparkles size={16} /></span> Agent workflow <span className="workflow-chip">5 STEPS</span><span className={`ai-mode-chip ai-mode-${summaryStatus?.mode ?? aiStatus?.mode ?? "demo"}`}>{summaryStatus?.mode === "provider" ? `AI · ${summaryStatus.model ?? "PROVIDER"}` : summaryStatus?.mode === "provider-error" ? "AI · PROVIDER ERROR" : aiStatus?.mode === "provider-ready" ? `AI READY · ${aiStatus.model}` : "AI · DEMO"}</span></div><p>Bounded agents · typed outputs · full provenance</p></div><button className="button button-primary" disabled={workflowLoading || !selectedStudy} onClick={() => void runWorkflow()}>{workflowLoading ? <LoaderCircle className="spin" size={15} /> : <Play size={14} fill="currentColor" />} {workflowLoading ? "Running agents…" : events.length ? "Run again" : "Analyze workflow"}</button></div>
                    {summaryStatus?.mode === "provider-error" && <div className="ai-error-note" role="status"><CircleHelp size={14} /><span><b>AI provider unavailable.</b> {summaryStatus.error} The deterministic summary is shown instead.</span></div>}
                    <div className="agent-track">
                      {["Intake", "Privacy", "Image QA", "Priority", "Summary"].map((step, index) => {
                        const Icon = agentIcons[index];
                        const done = index < currentStep;
                        const flagged = events[index]?.status === "flag";
                        return <div key={step} className={`agent-step ${done ? "step-done" : ""} ${flagged ? "step-flagged" : ""}`}><div className="agent-node">{done ? flagged ? <ArrowUpRight size={15} /> : <Check size={15} /> : <Icon size={15} />}</div><div><b>{step}</b><small>{done ? `${events[index]?.duration_ms} ms` : "Ready"}</small></div></div>;
                      })}
                    </div>
                    {events.length > 0 ? <div className="event-list">{events.map((event) => <div className="event-row" key={event.step_id}><div className={`event-icon ${event.status === "flag" ? "event-flag" : ""}`}>{event.status === "flag" ? <ArrowUpRight size={15} /> : <Check size={15} />}</div><div className="event-copy"><b>{event.agent}</b><span>{event.summary}</span><small><Fingerprint size={12} /> {event.provenance}</small></div><span className="event-time">{event.duration_ms} ms</span></div>)}<div className="human-review"><div className="human-review-copy"><span className="human-icon"><Stethoscope size={16} /></span><span><b>Human review required</b><small>Agent output is a workflow aid, not a clinical decision.</small></span></div><button className="button button-review" disabled={selectedStudy?.workflow_status === "Reviewed"} onClick={() => void markReviewed()}>{selectedStudy?.workflow_status === "Reviewed" ? <><Check size={14} /> Reviewed</> : "Mark reviewed"}</button></div></div> : <div className="agent-empty"><div className="agent-empty-icon"><BrainCircuit size={18} /></div><span><b>Ready for a synthetic study</b><small>Run the workflow to inspect five auditable agent steps and provenance.</small></span><span className="empty-status"><span /> IDLE</span></div>}
                  </section>
                </>
              )}

              <section className="panel monitoring-panel" id="monitoring">
                <div className="panel-heading"><div><div className="section-title"><span className="panel-icon panel-icon-green"><Gauge size={16} /></span> Evaluation & monitoring <span className="synthetic-tag">SIMULATED</span></div><p>Transparent rule coverage from a fixed synthetic cohort — not clinical performance.</p></div><button className="text-button" onClick={() => navigate("monitoring")}>View details <ChevronRight size={14} /></button></div>
                {monitoring ? <>
                  <div className="monitoring-summary"><div className="cohort-icon"><Database size={17} /></div><div><small>{monitoring.cohort_label}</small><b>{monitoring.cohort_size} <span>generated records</span></b></div><div className="monitoring-note"><Shield size={14} /> No real patient data</div></div>
                  <div className="metric-grid">{monitoring.metrics.map((metric, index) => <div className="metric-card" key={metric.id}><div className="metric-top"><span>{metric.label}</span><span className={`metric-trend ${index === 1 ? "trend-down" : ""}`}>{index === 1 ? <ArrowDownRight size={14} /> : <ArrowUpRight size={14} />} {index === 1 ? "rule coverage" : "cohort count"}</span></div><div className="metric-value">{metric.value_percent.toFixed(1)}<span>%</span></div><div className="metric-bar"><span style={{ width: `${metric.value_percent}%` }} /></div><div className="metric-explain">{metric.numerator} of {metric.denominator} · {metric.explanation}</div></div>)}</div>
                  <div className="monitoring-caveat"><CircleHelp size={14} />{monitoring.caveat}</div>
                  <div className="model-evaluation-grid">
                    {modelEvaluations.map((model) => (
                      <article className="model-evaluation" key={model.version}>
                        <div className="model-title"><span><b>{model.task}</b><small>{model.algorithm} · {model.version}</small></span><span className="model-score">{(model.metrics.f1_macro * 100).toFixed(1)}<small>macro F1</small></span></div>
                        <p>{model.dataset_label} · {model.train_count} train / {model.test_count} held-out synthetic samples</p>
                        <div className="model-features"><b>Gini impurity feature importance</b>{model.feature_importance.slice(0, 4).map((item) => <span key={item.feature}>{item.feature}<i><em style={{ width: `${item.importance * 100}%` }} /></i><small>{(item.importance * 100).toFixed(0)}%</small></span>)}</div>
                        <div className="model-caveat">Confusion matrix [actual × predicted]: {model.confusion_matrix.map((row) => row.join(" / ")).join(" · ")}. {model.caveat}</div>
                      </article>
                    ))}
                  </div>
                </> : <div className="loading-inline"><LoaderCircle className="spin" size={16} /> Loading synthetic metrics…</div>}
              </section>

              <footer className="page-footer"><span>ARCWELL <b>·</b> DICOM AGENTIC WORKBENCH</span><span>Research demo <i /> Not for clinical use</span><button onClick={() => window.open("http://localhost:8001/docs", "_blank", "noopener,noreferrer")}><BookOpenCheck size={13} /> API docs</button></footer>
            </>
          )}
        </div>
      </main>
    </div>
  );
}

function AuthScreen({ mode, setMode, busy, error, onSubmit }: {
  mode: "login" | "signup";
  setMode: (mode: "login" | "signup") => void;
  busy: boolean;
  error: string;
  onSubmit: (form: FormData) => void;
}) {
  return (
    <main className="auth-screen">
      <section className="auth-card">
        <div className="auth-brand"><span className="brand-mark"><Activity size={19} /></span><span><b>arcwell</b><small>IMAGING INTELLIGENCE</small></span></div>
        <div className="auth-kicker"><Shield size={14} /> PRIVATE SYNTHETIC WORKSPACE</div>
        <h1>{mode === "login" ? "Welcome back" : "Create your workspace"}</h1>
        <p>Explore auditable AI-agent workflows on generated DICOM phantom studies.</p>
        {error && <div className="auth-error" role="alert">{error}</div>}
        <form onSubmit={(event) => { event.preventDefault(); void onSubmit(new FormData(event.currentTarget)); }} className="auth-form">
          {mode === "signup" && <label>Full name<input name="full_name" autoComplete="name" minLength={2} maxLength={80} required placeholder="Avery Example" /></label>}
          <label>Email address<input name="email" type="email" autoComplete="email" required placeholder="you@example.com" /></label>
          <label>Password<input name="password" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} minLength={mode === "signup" ? 12 : 1} required placeholder={mode === "signup" ? "At least 12 characters" : "Your password"} /></label>
          {mode === "signup" && <label>Confirm password<input name="confirm_password" type="password" autoComplete="new-password" minLength={12} required placeholder="Enter your password again" /></label>}
          <button className="auth-submit" disabled={busy}>{busy ? "Please wait…" : mode === "login" ? "Sign in securely" : "Create account"}</button>
        </form>
        <button className="auth-switch" onClick={() => setMode(mode === "login" ? "signup" : "login")}>{mode === "login" ? "New here? Create an account" : "Already have an account? Sign in"}</button>
        <div className="demo-credentials"><b>Demo account</b><span>demo@arcwell.local</span><code>Demo-Study-2026!</code></div>
        <div className="auth-safety"><LockKeyhole size={14} /> Synthetic data only · Not for clinical use</div>
      </section>
    </main>
  );
}

function StatCard({ icon, label, value, note, trend, warm = false, safe = false }: { icon: React.ReactNode; label: string; value: string; note: string; trend: string; warm?: boolean; safe?: boolean }) {
  return <div className="stat-card"><div className={`stat-icon ${warm ? "stat-warm" : safe ? "stat-safe" : ""}`}>{icon}</div><div className="stat-label">{label}</div><div className="stat-value">{value}</div><div className="stat-note">{note}</div><span className={`stat-trend ${warm ? "trend-warm" : safe ? "trend-safe" : ""}`}>{safe && <Shield size={12} />}{trend}</span></div>;
}

export default App;
