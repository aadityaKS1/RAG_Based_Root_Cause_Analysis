import React, { useEffect, useMemo, useState } from "react";
import { Activity, AlertTriangle, Bot, Check, ChevronDown, Clock3, Cpu, Database, GitBranch, Layers3, Play, Search, Server, ShieldCheck, Sparkles, Wifi, X } from "lucide-react";

const API = "http://localhost:8000";
const methods = [
  ["vector", "Vector RAG", "TF-IDF historical retrieval"],
  ["vectorless", "Vectorless RAG", "Structured historical retrieval"],
  ["llm_only", "LLM-only", "Current telemetry only"],
];

function Metric({ label, value, unit = "", icon: Icon, bar = 0 }) {
  return <div className="metric">
    <div className="metric-top"><span>{label}</span><Icon size={15}/></div>
    <div className="metric-value">{value ?? "N/A"}<small>{unit}</small></div>
    <div className="track"><i style={{ width: Math.max(0, Math.min(100, bar)) + "%" }}/></div>
  </div>;
}

function App() {
  const [health, setHealth] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [dataset, setDataset] = useState("");
  const [subset, setSubset] = useState("");
  const [cases, setCases] = useState([]);
  const [caseId, setCaseId] = useState("");
  const [method, setMethod] = useState("vector");
  const [explain, setExplain] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState("evidence");

  useEffect(() => {
    fetch(API + "/api/health")
      .then(r => { if (!r.ok) throw new Error("API health check failed"); return r.json(); })
      .then(setHealth)
      .catch(() => setHealth({ api: "offline", ollama: { status: "unknown", models: [] } }));

    fetch(API + "/api/datasets")
      .then(r => { if (!r.ok) throw new Error("Could not load datasets"); return r.json(); })
      .then(data => {
        const available = data.datasets || [];
        setDatasets(available);
        if (available.length) {
          setDataset(available[0].name);
          setSubset(available[0].subsets[0] || "");
        }
      })
      .catch(e => setError(e.message));
  }, []);

  const availableSubsets = datasets.find(d => d.name === dataset)?.subsets || [];

  useEffect(() => {
    if (!dataset || !subset) return;
    setCases([]);
    setCaseId("");
    setResult(null);
    setError("");
    fetch(API + "/api/cases?dataset=" + encodeURIComponent(dataset) + "&subset=" + encodeURIComponent(subset))
      .then(r => r.json().then(data => { if (!r.ok) throw new Error(data.detail || "Could not load cases"); return data; }))
      .then(data => {
        const items = data.cases || [];
        setCases(items);
        setCaseId(items[0]?.case_id || "");
      })
      .catch(e => setError(e.message));
  }, [dataset, subset]);

  const filteredCases = useMemo(
    () => cases.filter(c => c.display_id.toLowerCase().includes(query.toLowerCase())),
    [cases, query]
  );

  const selectedCase = cases.find(c => c.case_id === caseId);
  const telemetry = result?.telemetry;
  const diagnosis = result?.diagnosis;
  const serviceScores = telemetry?.service_scores || [];
  const maxScore = Math.max(1, ...serviceScores.map(s => s.score));

  async function analyze() {
    if (!dataset || !subset || !caseId) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(API + "/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset, subset, case_id: caseId, method, explain })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed");
      setResult(data);
    } catch (e) {
      setError(e.message + (e.message.includes("fetch") ? ". Start the FastAPI server on port 8000." : ""));
    } finally {
      setLoading(false);
    }
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Activity size={21}/></div><div><b>diagnova</b><small>DIAGNOSTIC INTELLIGENCE</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <button className="nav active"><Layers3 size={17}/> Investigations <span className="nav-count">{cases.length}</span></button>
      <button className="nav"><Activity size={17}/> Service health</button>
      <button className="nav"><Database size={17}/> Datasets</button>
      <button className="nav"><GitBranch size={17}/> Experiments</button>
      <div className="nav-label space">SYSTEM</div>
      <button className="nav"><Server size={17}/> API & models</button>
      <div className="side-bottom">
        <div className="model-status"><span className="pulse"/><div><b>Ollama · {health?.ollama?.status || "checking"}</b><small>{health?.ollama?.models?.join(", ") || "llama3.2:3b"}</small></div></div>
        <div className="user"><div className="avatar">AK</div><div><b>Research workspace</b><small>Prototype 5</small></div><ChevronDown size={15}/></div>
      </div>
    </aside>

    <main className="main">
      <header className="topbar"><div className="crumb">Workspace <span>/</span> <b>Investigations</b></div><div className="top-actions">
        <span className="live"><i/> {health?.api === "online" ? "API CONNECTED" : "API OFFLINE"}</span>
        <div className="avatar mini">AK</div>
      </div></header>

      <div className="content">
        <div className="page-heading"><div><div className="eyebrow">OPERATIONS CENTER <span className="eyebrow-divider">/</span> ROOT CAUSE ANALYSIS</div><h1>Incident command</h1><p>Investigate microservice failures using telemetry evidence and comparable diagnosis methods.</p></div><div className="workspace-meta"><span className="env-dot"/><span>LOCAL BENCHMARK ENVIRONMENT</span><b>{dataset || "DATASET"} / {subset || "SUBSET"}</b></div></div>

        <div className="summary-strip">
          <div><span className="summary-icon"><Database size={17}/></span><div><small>TEST CASES</small><b>{cases.length} <em>{subset || "Loading subset"}</em></b></div></div>
          <div><span className="summary-icon amber"><Activity size={17}/></span><div><small>SELECTED METHOD</small><b>{methods.find(m => m[0] === method)?.[1]}</b></div></div>
          <div><span className="summary-icon green"><ShieldCheck size={17}/></span><div><small>FASTAPI STATUS</small><b>{health?.api === "online" ? "Connected" : "Offline"}</b></div></div>
          <div><span className="summary-icon violet"><Bot size={17}/></span><div><small>OLLAMA STATUS</small><b>{health?.ollama?.status || "Checking"}</b></div></div>
        </div>

        <div className="section-head"><div><div className="eyebrow">01 / INVESTIGATION INPUT</div><h2>Incident selection</h2><p>Cases are loaded from the saved held-out test split.</p></div>
          <div className="search"><Search size={15}/><input placeholder="Filter case IDs" value={query} onChange={e => setQuery(e.target.value)}/></div>
        </div>
        <section className="panel selection-panel">
          <div className="selection-controls">
            <label>Dataset<select value={dataset} onChange={e => { const next = datasets.find(d => d.name === e.target.value); setDataset(e.target.value); setSubset(next?.subsets[0] || ""); }}><option value="">Select dataset</option>{datasets.map(d => <option key={d.name} value={d.name}>{d.name}</option>)}</select></label>
            <label>Subset<select value={subset} onChange={e => setSubset(e.target.value)}>{availableSubsets.map(s => <option key={s} value={s}>{s}</option>)}</select></label>
            <label>Test case<select value={caseId} onChange={e => { setCaseId(e.target.value); setResult(null); }}><option value="">Select case</option>{filteredCases.map(c => <option key={c.case_id} value={c.case_id}>{c.display_id}</option>)}</select></label>
          </div>
          <div className="method-box"><div><small>DIAGNOSIS METHOD</small><b>{methods.find(m => m[0] === method)[1]}</b><span>{methods.find(m => m[0] === method)[2]}</span></div>
            <select value={method} onChange={e => { setMethod(e.target.value); setResult(null); }}>{methods.map(m => <option key={m[0]} value={m[0]}>{m[1]}</option>)}</select>
          </div>
          {method !== "llm_only" && <label className="explain-toggle"><input type="checkbox" checked={explain} onChange={e => setExplain(e.target.checked)}/> Add Ollama explanation (keeps the deterministic service ranking unchanged)</label>}
          <button className="run-btn" onClick={analyze} disabled={loading || !caseId || health?.api !== "online"}>
            {loading ? <><span className="spinner"/> Running RCA pipeline…</> : <><Play size={16} fill="currentColor"/> Run AI analysis <Sparkles size={16}/></>}
          </button>
          <div className="notice"><span className={health?.api === "online" ? "pulse" : "offline-dot"}/> {health?.api === "online" ? "Connected to local FastAPI" : "Start the backend to run real analysis"}</div>
        </section>

        {error && <div className="error-banner"><AlertTriangle size={16}/><span>{error}</span><button onClick={() => setError("")}><X size={15}/></button></div>}

        {result && <>
          
          <section className="panel signal-panel">
            <div className="panel-head"><div><div className="eyebrow">02 / SERVICE TELEMETRY</div><h2>Service signal overview</h2><p>Signals returned by the selected case analysis. Bar lengths are normalized within this result.</p></div><span className="sample-tag real-tag">CASE DATA</span></div>
            {serviceScores.length ? <div className="signal-grid">{serviceScores.slice(0, 8).map((s, i) => {
              const related = (telemetry?.features || []).filter(f => f.service === s.service);
              return <div className={"signal-card " + (s.service === diagnosis?.likely_service ? "signal-primary" : "")} key={s.service}>
                <div className="signal-card-top"><span className="signal-node"><Server size={15}/></span><span className="signal-index">S{i + 1}</span></div>
                <b>{s.service}</b><div className="signal-score"><span>Service score</span><strong>{Number(s.score).toFixed(3)}</strong></div>
                <div className="signal-track"><i style={{width: (Math.max(0, Number(s.score)) / maxScore * 100) + "%"}}/></div>
                <small>{related.length} telemetry feature{related.length === 1 ? "" : "s"} flagged</small>
              </div>;
            })}</div> : <div className="signal-empty"><Activity size={18}/><span>Run an analysis to load service-level signals from the selected case.</span></div>}
          </section>
          <div className="analysis-layout">
            <section className="panel diagnosis-panel">
              <div className="panel-head"><div><div className="eyebrow">03 / ROOT CAUSE CANDIDATES</div><h2>Diagnosis overview</h2></div><span className="sample-tag real-tag">ANALYSIS COMPLETE</span></div>
              <div className="selected-case"><div className="service-icon"><Server size={20}/></div><div className="selected-info"><small>TOP RANKED SERVICE</small><h2>{diagnosis?.likely_service || "unknown"}</h2><span>{result.case_id}</span></div><div className="score"><b>{diagnosis?.confidence || "low"}</b><small>CONFIDENCE</small></div></div>
              <div className="rank-list"><h3>Ranked service candidates</h3>{(diagnosis?.ranked_services || []).map((service, i) => <div className="rank-row" key={service}><span>{i + 1}</span><b>{service}</b><i style={{width: Math.max(5, 100 - i * 14) + "%"}}/></div>)}</div>
              <div className="method-foot"><span><Database size={14}/> {result.retrieval.enabled ? result.retrieval.count + " historical cases retrieved" : "Historical retrieval disabled"}</span><span><ShieldCheck size={14}/> Ground truth excluded from diagnosis</span></div>
            </section>

            <section className="panel explanation-panel">
              <div className="panel-head"><div><div className="eyebrow">04 / EVIDENCE INTERPRETATION</div><h2>Diagnosis explanation</h2></div><div className="ai-mark"><Bot size={18}/></div></div>
              <div className="confidence-row"><span className="confidence"><i/> {String(diagnosis?.confidence ?? "low").toUpperCase()} CONFIDENCE</span><span className="muted">{result.method === "llm_only" ? "Independent LLM diagnosis" : explain ? "Ollama explanation" : "Deterministic ranking"}</span></div>
              <p className="reason-text">{diagnosis?.rationale || "No explanation returned."}</p>
              <div className="caution"><AlertTriangle size={16}/><p><b>Interpretation note</b><br/>A ranked service is a candidate, not proof of the underlying fault. Validate using logs, traces and deployment history.</p></div>
            </section>
          </div>

          <section className="panel lower-panel">
            <div className="panel-head"><div><div className="eyebrow">05 / INVESTIGATION EVIDENCE</div><h2>Evidence explorer</h2><p>Telemetry deviations, historical matches and service scores returned by the pipeline.</p></div></div>
            <div className="tabs"><button className={tab === "evidence" ? "tab active-tab" : "tab"} onClick={() => setTab("evidence")}>Telemetry features ({telemetry?.features?.length || 0})</button><button className={tab === "retrieval" ? "tab active-tab" : "tab"} onClick={() => setTab("retrieval")}>Retrieved cases ({result.retrieval.count})</button><button className={tab === "scores" ? "tab active-tab" : "tab"} onClick={() => setTab("scores")}>Service scores</button></div>
            {tab === "evidence" && <div className="evidence-list">{(telemetry?.features || []).map((f, i) => <div className="evidence feature-row" key={f.metric + i}><span className="check"><Check size={13}/></span><p><b>{f.service}</b> · {f.metric}<br/><span>{f.change} · deviation score {Number(f.score).toFixed(2)} · baseline {Number(f.baseline).toFixed(3)} · peak {Number(f.peak).toFixed(3)}</span></p></div>)}{!telemetry?.features?.length && <p className="muted">No reliable significant metric deviations were returned.</p>}</div>}
            {tab === "retrieval" && <div className="history-list">{(result.retrieval.cases || []).map((c, i) => <div className="history-row" key={c.case_id + i}><div className="history-icon"><Database size={16}/></div><div className="history-info"><b>{c.case_id}</b><span>{c.summary}</span></div><div className="similarity"><b>{Number(c.score).toFixed(3)}</b><small>RETRIEVAL SCORE</small></div></div>)}{!result.retrieval.count && <p className="muted">LLM-only mode does not retrieve historical cases.</p>}</div>}
            {tab === "scores" && <div className="evidence-list">{serviceScores.map(s => <div className="score-line" key={s.service}><span>{s.service}</span><div className="track"><i style={{width: (s.score / maxScore * 100) + "%"}}/></div><b>{Number(s.score).toFixed(3)}</b></div>)}</div>}
            <div className="method-foot"><span><Activity size={14}/> {telemetry?.unreliable_features?.length || 0} unreliable metrics flagged</span><span><Clock3 size={14}/> {result.method} · {result.subset}</span></div>
          </section>
        </>}

        {!result && !loading && <section className="panel empty-state"><div className="empty-orbit"><div className="ai-mark"><Bot size={22}/></div><span/><i/></div><div className="eyebrow">AWAITING INVESTIGATION</div><h2>Ready to inspect an incident</h2><p>Select a held-out test case, choose a diagnosis method and start the RCA pipeline. Service signals and evidence will populate here.</p><div className="empty-steps"><span><b>01</b> Select case</span><span><b>02</b> Choose method</span><span><b>03</b> Run analysis</span></div></section>}
        {loading && <section className="panel loading-state"><span className="spinner large-spinner"/><div><div className="eyebrow">PIPELINE EXECUTION</div><h2>Analyzing incident telemetry</h2><p>Running {methods.find(m => m[0] === method)?.[1]} against {caseId}.</p></div></section>}
        <footer><span>Diagnova <b>Prototype 5</b></span><span>Microservice RCA · Research prototype</span></footer>
      </div>
    </main>
  </div>;
}

export default App;
