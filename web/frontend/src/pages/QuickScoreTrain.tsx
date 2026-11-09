import { useEffect, useMemo, useState } from "react";
import { get, post, postFile, QsCompare, QsLive, QsRun, Status } from "../api";
import { ChartCard, Confusion, Lines, MetricsTable, seriesColor } from "../components/charts";
import { ErrorNote, fixed, Log, Note, Pager, percent, Segmented, useAction, usePage, usePoll, Warnings } from "../components/ui";
import { epochMarkers, Progress, useLiveMetrics } from "./Finetune";

type Kind = "bert" | "tfidf";
interface KindOptions {
  limits: Record<string, [number, number]>;
  defaults: Record<string, number | string>;
  presets: Record<string, Record<string, number | string>>;
}
interface Options { kinds: Record<Kind, KindOptions>; gpus: string[]; schedulers: string[]; class_weights: string[] }
interface Checked {
  id: string; filename: string; rows: number; counts: Record<string, number>; warnings: string[];
  skipped: string[]; skipped_total: number;
}

const API = "/api/quick-score";
const RUNS_PER_PAGE = 10;
const KIND_LABEL: Record<Kind, string> = { bert: "BERT (cluster GPU)", tfidf: "TF-IDF (this laptop)" };
const KIND_BY_LABEL = Object.fromEntries(Object.entries(KIND_LABEL).map(([k, v]) => [v, k])) as Record<string, Kind>;
const WHOLE = new Set(["batch_size", "max_length", "seed", "hours", "max_word_features", "max_char_features", "steps"]);
const CHOICES: Record<string, (o: Options) => string[]> = {
  scheduler: (o) => o.schedulers, class_weights: (o) => o.class_weights, gpu: (o) => o.gpus,
};
const GROUPS: Record<Kind, { title: string; fields: [string, string][] }[]> = {
  bert: [
    { title: "Model", fields: [["base_model", "Base model (Hugging Face id)"]] },
    { title: "Training", fields: [["epochs", "Epochs"], ["lr", "Learning rate"], ["batch_size", "Batch size"], ["max_length", "Max tokens per message"], ["warmup_ratio", "Warmup ratio"], ["weight_decay", "Weight decay"], ["scheduler", "Scheduler"], ["class_weights", "Class weights"]] },
    { title: "Run", fields: [["val_ratio", "Validation ratio"], ["seed", "Seed"], ["gpu", "GPU type"], ["hours", "Time limit (hours)"]] },
  ],
  tfidf: [
    { title: "Features", fields: [["max_word_features", "Word n-grams kept"], ["max_char_features", "Character n-grams kept"], ["prior_blend", "Hand-set wording weight"]] },
    { title: "Optimiser", fields: [["l2_c", "L2 C (higher = less regularisation)"], ["lr", "Step size"], ["steps", "Gradient steps"]] },
    { title: "Data", fields: [["sg_weight", "Weight for files named *sg*"], ["val_ratio", "Validation ratio"], ["seed", "Seed"]] },
  ],
};

function fieldError(name: string, value: string, limits: KindOptions["limits"]): string | null {
  const range = limits[name];
  if (!range) return value.trim() === "" ? "Required" : null;
  const n = Number(value);
  if (value.trim() === "" || Number.isNaN(n)) return "Enter a number";
  if (n < range[0] || n > range[1]) return `${range[0]} to ${range[1]}`;
  if (WHOLE.has(name) && !Number.isInteger(n)) return "Whole number";
  return null;
}

const strings = (o: Record<string, number | string>) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, String(v)]));

function LiveBanner({ live, onChanged }: { live: QsLive | null; onChanged: () => void }) {
  const { busy, error, run } = useAction();
  if (!live) return null;
  const undo = () => {
    if (!window.confirm("Put back the quick_score model that was live before the last switch?")) return;
    run(async () => { await post(`${API}/live/undo`); onChanged(); });
  };
  return (
    <div className="card stack-sm">
      <div className="row spread">
        <div>
          <div className="eyebrow">Live quick_score model</div>
          <h2>{live.label} <span className="badge">{live.kind}</span></h2>
          {live.activated_at && <span className="tiny">Since {new Date(live.activated_at * 1000).toLocaleString()}</span>}
        </div>
        {live.can_undo && <button className="btn small" disabled={busy} onClick={undo}>Undo last switch</button>}
      </div>
      {live.override && (
        <Note kind="warning">SCAMLENS_QUICK_SCORE_MODEL is set to {live.override}, so the agent uses that and ignores the live model shown here.</Note>
      )}
      <ErrorNote error={error} />
    </div>
  );
}

function FileList({ files, onRemove }: { files: Checked[]; onRemove: (id: string) => void }) {
  return (
    <div className="stack-sm">
      {files.map((f) => (
        <div key={f.id} className="stack-sm">
          <div className="row spread">
            <Note kind="good">{f.filename}: {f.rows} rows ({f.counts.scam} scam, {f.counts.genuine} genuine)</Note>
            <button className="btn small" onClick={() => onRemove(f.id)}>Remove</button>
          </div>
          <Warnings items={f.warnings} />
          {f.skipped_total > 0 && <details><summary>{f.skipped_total} rows skipped</summary><Log text={f.skipped.join("\n")} /></details>}
        </div>
      ))}
    </div>
  );
}

function Submit({ options, status, onSubmitted }: { options: Options; status: Status | null; onSubmitted: (name: string) => void }) {
  const [kind, setKind] = useState<Kind>("tfidf");
  const [train, setTrain] = useState<Checked[]>([]);
  const [test, setTest] = useState<Checked | null>(null);
  const [name, setName] = useState("");
  const [preset, setPreset] = useState("Balanced");
  const [values, setValues] = useState<Record<string, string>>(() => strings(options.kinds.tfidf.defaults));
  const checking = useAction();
  const submitting = useAction();
  const opts = options.kinds[kind];

  const switchKind = (k: Kind) => {
    setKind(k);
    setPreset("Balanced");
    setValues({ ...strings(options.kinds[k].defaults), ...strings(options.kinds[k].presets.Balanced) });
  };
  useEffect(() => { switchKind("tfidf"); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const addTraining = (files: FileList | null) => checking.run(async () => {
    setTest(null);  // its overlap warning was worked out against the old training files
    for (const file of Array.from(files ?? [])) {
      const checked = await postFile<Checked>(`${API}/check?filename=${encodeURIComponent(file.name)}&role=train`, file);
      setTrain((t) => [...t, checked]);
    }
  });
  const chooseTest = (file: File | undefined) => checking.run(async () => {
    setTest(null);
    if (!file) return;
    const against = train.map((t) => t.id).join(",");
    setTest(await postFile<Checked>(`${API}/check?filename=${encodeURIComponent(file.name)}&role=test&against=${against}`, file));
  });

  const applyPreset = (label: string) => { setPreset(label); setValues((v) => ({ ...v, ...strings(opts.presets[label]) })); };
  const setField = (field: string, value: string) => { setPreset(""); setValues((v) => ({ ...v, [field]: value })); };
  const errors = Object.fromEntries(Object.keys(values).map((k) => [k, fieldError(k, values[k], opts.limits)]));
  const invalid = Object.values(errors).some(Boolean);
  const nameOk = /^[a-z0-9][a-z0-9_-]{0,40}$/.test(name);
  const needsCluster = kind === "bert" && !status?.cluster.connected;
  const totals = train.reduce((t, f) => ({ scam: t.scam + f.counts.scam, genuine: t.genuine + f.counts.genuine }), { scam: 0, genuine: 0 });

  const submit = () => submitting.run(async () => {
    const params = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, k in opts.limits ? Number(v) : v]));
    await post(`${API}/submit`, { kind, name, dataset_ids: train.map((t) => t.id), test_dataset_id: test?.id ?? null, params });
    onSubmitted(name);
  });

  return (
    <div className="card stack">
      <h2>New quick_score model</h2>
      <div className="row">
        <span className="small muted">Model type</span>
        <Segmented value={KIND_LABEL[kind]} options={Object.values(KIND_LABEL)} onChange={(l) => switchKind(KIND_BY_LABEL[l])} label="Model type" />
      </div>
      <label className="field">
        Training files (.csv, .jsonl, or a label&lt;TAB&gt;text file like uci_sms_spam). You can add several.
        <input type="file" multiple onChange={(e) => { addTraining(e.target.files); e.target.value = ""; }} />
      </label>
      {checking.busy && <p className="small muted">Checking...</p>}
      <ErrorNote error={checking.error} />
      {train.length > 0 && (
        <>
          <FileList files={train} onRemove={(id) => { setTrain((t) => t.filter((f) => f.id !== id)); setTest(null); }} />
          <p className="small">Up to {totals.scam + totals.genuine} rows in all: {totals.scam} scam, {totals.genuine} genuine.</p>
          <label className="field">
            Test file (recommended)
            <input type="file" onChange={(e) => chooseTest(e.target.files?.[0])} />
          </label>
          {test && (
            <>
              <Note kind="good">{test.filename}: {test.rows} test rows ({test.counts.scam} scam, {test.counts.genuine} genuine)</Note>
              <Warnings items={test.warnings} />
            </>
          )}
          <label className={`field ${name && !nameOk ? "invalid" : ""}`}>
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. bert-v1" />
            {name && !nameOk && <span className="field-error">Lowercase letters, numbers, - and _ only, at most 41 characters.</span>}
          </label>
          <div className="row">
            <span className="small muted">Preset</span>
            <div className="segmented" role="group" aria-label="Preset">
              {Object.keys(opts.presets).map((p) => (
                <button type="button" key={p} aria-pressed={p === preset} onClick={() => applyPreset(p)}>{p}</button>
              ))}
            </div>
            {!preset && <span className="tiny">Custom</span>}
          </div>
          {GROUPS[kind].map((group) => (
            <div key={group.title}>
              <div className="fieldset-title eyebrow">{group.title}</div>
              <div className="params-grid">
                {group.fields.map(([field, label]) => (
                  <label className={`field ${errors[field] ? "invalid" : ""}`} key={field}>
                    {label}
                    {CHOICES[field] ? (
                      <select value={values[field]} onChange={(e) => setField(field, e.target.value)}>
                        {CHOICES[field](options).map((o) => <option key={o}>{o}</option>)}
                      </select>
                    ) : field in opts.limits ? (
                      <input type="number" step="any" min={opts.limits[field][0]} max={opts.limits[field][1]} value={values[field] ?? ""} onChange={(e) => setField(field, e.target.value)} />
                    ) : (
                      <input value={values[field] ?? ""} onChange={(e) => setField(field, e.target.value)} />
                    )}
                    {errors[field] && <span className="field-error">{errors[field]}</span>}
                  </label>
                ))}
              </div>
            </div>
          ))}
          {!test && <Note kind="warning">Without a test file there is no fair score to compare with the live model.</Note>}
          {needsCluster && <Note kind="warning">Connect on the Cluster page to train BERT.</Note>}
          <ErrorNote error={submitting.error} />
          <div>
            <button className="btn primary" disabled={submitting.busy || checking.busy || invalid || !nameOk || needsCluster} onClick={submit}>
              {submitting.busy ? (kind === "bert" ? "Uploading..." : "Starting...") : kind === "bert" ? "Upload and start training" : "Start training"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function Results({ run, live }: { run: QsRun; live: QsLive | null }) {
  const [result, setResult] = useState<QsCompare | null>(null);
  const { busy, error, run: act } = useAction();
  const ready = run.state === "FINISHED";
  const liveKey = `${live?.kind}:${live?.name}`;
  useEffect(() => {
    setResult(null);
    if (ready) act(async () => setResult(await get<QsCompare>(`${API}/runs/${run.name}/eval`)));
  }, [run.name, ready, liveKey]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!ready) return null;
  const models = result?.status === "ok" ? result.models ?? [] : [];
  return (
    <div className="card stack-sm">
      <h3>Held-out results</h3>
      {busy && <p className="small muted">Scoring this run and the other models on the same rows...</p>}
      <ErrorNote error={error} />
      {result?.status === "pending" && <p className="small muted">The job hasn't written its scores yet.</p>}
      {result && result.status !== "ok" && result.status !== "pending" && <Note kind="warning">{result.reason ?? result.error ?? result.status}</Note>}
      {models.length > 0 && (
        <>
          <p className="small">On {result!.rows} {result!.source} rows, at a {result!.threshold} cutoff.</p>
          <Warnings items={result!.warnings} />
          <MetricsTable rows={models.map((m) => ({ label: m.label, metrics: m.metrics }))} />
          <div className="confusion-grid">
            {models.map((m) => (
              <Confusion key={m.role} title={m.role === "candidate" ? "This run" : m.label} confusion={m.metrics.confusion} columns={["likely_scam", "likely_genuine"]} />
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function Charts({ run, active }: { run: QsRun; active: boolean }) {
  const { rows, ended, problem } = useLiveMetrics(run.name, active, API);
  const training = rows.filter((r) => r.loss != null);
  const byStep = useMemo(() => {
    const m = new Map<number, Record<string, number>>();
    for (const r of rows) {
      const row = m.get(r.step) ?? { step: r.step };
      if (r.loss != null) row.loss = r.loss;
      if (r.val_loss != null) row.val_loss = r.val_loss;
      if (r.val_f1 != null) row.val_f1 = r.val_f1;
      m.set(r.step, row);
    }
    return [...m.values()].sort((a, b) => a.step - b.step);
  }, [rows]);
  const markers = useMemo(() => epochMarkers(rows, Number(run.params?.epochs) || undefined), [rows, run.params?.epochs]);
  const f1 = byStep.filter((r) => r.val_f1 != null);
  return (
    <>
      <ErrorNote error={problem} />
      {run.job?.state === "PENDING" && <Note>Waiting for a GPU ({run.job.reason}).</Note>}
      {rows.length === 0 && run.job?.state === "RUNNING" && <p className="small muted">Loading the model. Points appear when training starts.</p>}
      {rows.length === 0 && ended && <p className="small muted">This run logged no training points.</p>}
      <Progress rows={rows} />
      {rows.length > 0 && (
        <>
          <ChartCard title="Loss" sub={`Validation loss rising while training loss falls means overfitting. The best validation checkpoint is the one kept.${markers.length ? " Dashed lines mark each epoch." : ""}`}>
            <Lines data={byStep} x="step" height={260} series={[
              { key: "loss", label: "Training loss", color: seriesColor(0) },
              { key: "val_loss", label: "Validation loss", color: seriesColor(1), dots: true },
            ]} markers={markers} />
          </ChartCard>
          <div className="grid-2">
            <ChartCard title="Validation F1 (scam)">
              <Lines data={f1} x="step" height={170} format={(v) => fixed(v, 3)} series={[{ key: "val_f1", label: "Validation F1", color: seriesColor(2), dots: true }]} markers={markers.map(({ x }) => ({ x }))} />
            </ChartCard>
            <ChartCard title="Learning rate" sub="Follows the warmup and scheduler you chose.">
              <Lines data={training as unknown as Record<string, unknown>[]} x="step" height={170} format={(v) => v.toExponential(1)} series={[{ key: "learning_rate", label: "Learning rate", color: seriesColor(0) }]} markers={markers.map(({ x }) => ({ x }))} />
            </ChartCard>
          </div>
        </>
      )}
    </>
  );
}

/** 3e-05 reads as 0.00003 (3e-05), so tiny learning rates are readable either way. */
function settingValue(value: number | string | null | undefined): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number" && value !== 0 && Math.abs(value) < 0.001) {
    return `${value.toFixed(Math.min(20, Math.ceil(-Math.log10(Math.abs(value))) + 2)).replace(/0+$/, "")} (${value.toExponential().replace(/e-(\d)$/, "e-0$1")})`;
  }
  return String(value);
}

function RunSettings({ run }: { run: QsRun }) {
  if (!run.params) {
    return (
      <p className="small muted">
        {run.kind === "bert" ? "Settings are kept on the cluster. Connect on the Cluster page to see them." : "No settings were saved for this run."}
      </p>
    );
  }
  const params = run.params;
  return (
    <details className="run-settings" open>
      <summary>Settings</summary>
      <div className="stack-sm disclosure-body">
        {GROUPS[run.kind].map((group) => {
          const fields = group.fields.filter(([field]) => field in params);
          if (!fields.length) return null;
          return (
            <div key={group.title}>
              <div className="fieldset-title eyebrow">{group.title}</div>
              <dl className="settings-grid">
                {fields.map(([field, label]) => (
                  <div key={field}><dt>{label}</dt><dd>{settingValue(params[field])}</dd></div>
                ))}
              </dl>
            </div>
          );
        })}
        {run.files && (
          <div>
            <div className="fieldset-title eyebrow">Data</div>
            <dl className="settings-grid">
              <div><dt>Training files</dt><dd>{run.files.join(", ")}</dd></div>
              <div><dt>Test file</dt><dd>{run.test_file ?? "none"}</dd></div>
            </dl>
          </div>
        )}
      </div>
    </details>
  );
}

function RunDetail({ run, live, active, onChanged }: { run: QsRun; live: QsLive | null; active: boolean; onChanged: () => void }) {
  const [log, setLog] = useState("");
  const { busy, error, run: act } = useAction();
  const running = run.state === "TRAINING" || !!run.job;
  usePoll(() => { get<{ log: string }>(`${API}/runs/${run.name}/log`).then((l) => setLog(l.log)).catch(() => {}); }, 6000, active);

  const use = () => {
    if (!window.confirm(`Make ${run.name} the live quick_score model? It replaces ${live?.label ?? "the current model"}. You can undo this.`)) return;
    act(async () => { await post(`${API}/runs/${run.name}/activate`); onChanged(); });
  };
  const remove = () => {
    const where = run.kind === "bert" ? "on this laptop and on the cluster (model, logs and charts)" : "on this laptop";
    if (!window.confirm(`Delete ${run.name}? Its files ${where} are removed for good, along with its test scores.`)) return;
    act(async () => { await post(`${API}/runs/${run.name}`, undefined, "DELETE"); onChanged(); });
  };
  return (
    <div className="stack">
      <div className="card stack-sm">
        <div className="row spread">
          <h2>{run.name} <span className="badge">{run.kind === "bert" ? "BERT" : "TF-IDF"}</span></h2>
          <div className="row">
            <span className={`badge ${run.state === "FINISHED" ? "good" : run.state === "FAILED" ? "" : "accent"}`}>{run.state.toLowerCase()}</span>
            {run.live && <span className="badge good">live</span>}
            {run.job && <button className="btn small danger" disabled={busy} onClick={() => act(async () => { await post(`${API}/runs/${run.name}/cancel`); onChanged(); })}>Cancel run</button>}
            {run.kind === "bert" && run.state === "FINISHED" && !run.downloaded && (
              <button className="btn small" disabled={busy || run.downloading} onClick={() => act(async () => { await post(`${API}/runs/${run.name}/download`); onChanged(); })}>
                {run.downloading ? "Downloading..." : "Download to this laptop"}
              </button>
            )}
            {run.downloaded && !run.live && run.state === "FINISHED" && <button className="btn small primary" disabled={busy} onClick={use}>Use this model</button>}
            {!run.live && !running && !run.downloading && (
              <button className="btn small danger" disabled={busy} onClick={remove}>Delete</button>
            )}
          </div>
        </div>
        <ErrorNote error={error ?? run.error} />
        <RunSettings run={run} />
        {run.kind === "tfidf" && running && <p className="small muted">Training on this laptop...</p>}
        {run.kind === "tfidf" && (run.state === "STOPPED" || run.state === "FAILED") && (
          <Note>To train it again, submit with the same name. It starts from the beginning.</Note>
        )}
        {run.kind === "bert" && run.state === "STOPPED" && (
          <Note>To resume from its last checkpoint, submit again with the same name, the same files and the same settings. You may raise the time limit or change the GPU.</Note>
        )}
        {run.kind === "bert" && <Charts run={run} active={active} />}
      </div>
      <Results run={run} live={live} />
      <div className="card"><details open={running}><summary>{run.kind === "bert" ? "Job log" : "Training log"}</summary><Log text={log} /></details></div>
    </div>
  );
}

export default function QuickScoreTrain({ active, status }: { active: boolean; status: Status | null }) {
  const [options, setOptions] = useState<Options | null>(null);
  const [runs, setRuns] = useState<QsRun[]>([]);
  const [live, setLive] = useState<QsLive | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => { get<Options>(`${API}/options`).then(setOptions).catch((e) => setProblem(e.message)); }, []);
  const load = () => get<{ runs: QsRun[]; live: QsLive; problem: string | null }>(`${API}/runs`)
    .then((r) => { setRuns(r.runs); setLive(r.live); setProblem(r.problem); })
    .catch((e) => setProblem(e.message));
  const busy = runs.some((r) => r.state === "TRAINING" || r.downloading || r.job);
  usePoll(load, busy ? 4000 : 15000, active);

  const run = runs.find((r) => r.name === selected);
  const runPage = usePage(runs, RUNS_PER_PAGE);
  // A run picked from outside the table (just submitted) may be on another page: show the page it's on.
  const selectedIndex = runs.findIndex((r) => r.name === selected);
  const { page: shownPage, setPage: showPage } = runPage;
  useEffect(() => {
    if (selectedIndex >= 0 && Math.floor(selectedIndex / RUNS_PER_PAGE) !== shownPage) showPage(Math.floor(selectedIndex / RUNS_PER_PAGE));
    // Only when the selection or its position changes, so Previous/Next can still move away from it.
  }, [selected, selectedIndex]);
  return (
    <div className="stack">
      <LiveBanner live={live} onChanged={load} />
      <ErrorNote error={problem} />
      {options && <Submit options={options} status={status} onSubmitted={(name) => { setSelected(name); load(); }} />}
      <div className="card stack-sm">
        <h2>quick_score runs</h2>
        {runs.length === 0 && <p className="small muted">Nothing yet.{!status?.cluster.connected && " Connect on the Cluster page to see BERT runs."}</p>}
        {runs.length > 0 && (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr><th>Name</th><th>Type</th><th>State</th><th className="num">Test accuracy</th><th className="num">Test F1</th><th className="num">Genuine flagged</th><th></th></tr>
              </thead>
              <tbody>
                {runPage.rows.map((r) => (
                  <tr key={r.name} className={`clickable ${r.name === selected ? "selected" : ""}`} onClick={() => setSelected(r.name)}>
                    <td><button className="link" onClick={() => setSelected(r.name)}>{r.name}</button></td>
                    <td>{r.kind === "bert" ? "BERT" : "TF-IDF"}</td>
                    <td>{r.downloading ? "downloading" : r.state.toLowerCase()}</td>
                    <td className="num">{percent(r.summary?.accuracy.value, 1)}</td>
                    <td className="num">{fixed(r.summary?.f1)}</td>
                    <td className="num">{r.summary ? `${r.summary.false_positives.count} / ${r.summary.false_positives.of}` : "n/a"}</td>
                    <td>{r.live && <span className="badge good">live</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <Pager {...runPage} label="quick_score runs pages" />
      </div>
      {run && <RunDetail key={run.name} run={run} live={live} active={active} onChanged={load} />}
    </div>
  );
}
