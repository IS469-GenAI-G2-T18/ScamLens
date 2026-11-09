import { useEffect, useMemo, useRef, useState } from "react";
import { get, MetricRow, post, postFile, Run, Status } from "../api";
import { ChartCard, Lines, Marker, seriesColor } from "../components/charts";
import { ErrorNote, fixed, Log, Note, Segmented, useAction, usePoll, Warnings } from "../components/ui";
import QuickScoreTrain from "./QuickScoreTrain";

interface Options {
  limits: Record<string, [number, number]>;
  defaults: Record<string, number | string>;
  presets: Record<string, Record<string, number | string>>;
  gpus: string[];
  schedulers: string[];
  max_lora_rank: number;
  model: string;
}
interface Checked {
  id: string; filename: string; kind: string; examples: number; counts: Record<string, number>; warnings: string[];
  skipped: string[]; skipped_total: number; first_example: unknown; suggested_name: string;
}

const WHOLE = new Set(["batch_size", "grad_accum", "max_length", "lora_r", "lora_alpha", "seed", "hours"]);
const GROUPS: { title: string; fields: [string, string][] }[] = [
  { title: "Training", fields: [["epochs", "Epochs"], ["lr", "Learning rate"], ["batch_size", "Batch size"], ["grad_accum", "Gradient accumulation"], ["max_length", "Max tokens per example"], ["warmup_ratio", "Warmup ratio"], ["weight_decay", "Weight decay"], ["scheduler", "Scheduler"]] },
  { title: "LoRA", fields: [["lora_r", "Rank"], ["lora_alpha", "Alpha"], ["lora_dropout", "Dropout"]] },
  { title: "Run", fields: [["val_ratio", "Validation ratio"], ["seed", "Seed"], ["gpu", "GPU type"], ["hours", "Time limit (hours)"]] },
];

/** The same rule as FinetuneParams on the server, whose table this reads. The server still checks on submit. */
function fieldError(name: string, value: string, limits: Options["limits"]): string | null {
  const range = limits[name];
  if (!range) return null;
  const n = Number(value);
  if (value.trim() === "" || Number.isNaN(n)) return "Enter a number";
  if (n < range[0] || n > range[1]) return `${range[0]} to ${range[1]}`;
  if (WHOLE.has(name) && !Number.isInteger(n)) return "Whole number";
  return null;
}

function useFileCheck() {
  const [checked, setChecked] = useState<Checked | null>(null);
  const { busy, error, run, setError } = useAction();
  const check = (file: File | undefined, against?: string) => {
    setChecked(null);
    setError(null);
    if (!file) return;
    const extra = against ? `&against=${against}` : "";
    run(async () => setChecked(await postFile<Checked>(`/api/finetune/check?filename=${encodeURIComponent(file.name)}${extra}`, file)));
  };
  return { checked, busy, error, check, clear: () => setChecked(null) };
}

function Submit({ options, status, onSubmitted }: { options: Options; status: Status | null; onSubmitted: (name: string) => void }) {
  const train = useFileCheck();
  const test = useFileCheck();
  const [name, setName] = useState("");
  const [model, setModel] = useState(options.model);
  const [values, setValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(Object.entries(options.defaults).map(([k, v]) => [k, String(v)])));
  const [preset, setPreset] = useState("Balanced");
  const { busy, error, run } = useAction();

  useEffect(() => { if (train.checked) setName(train.checked.suggested_name); }, [train.checked]);

  const applyPreset = (label: string) => {
    setPreset(label);
    setValues((v) => ({ ...v, ...Object.fromEntries(Object.entries(options.presets[label]).map(([k, x]) => [k, String(x)])) }));
  };
  const setField = (field: string, value: string) => {
    setPreset("");
    setValues((v) => ({ ...v, [field]: value }));
  };
  const errors = Object.fromEntries(Object.keys(values).map((k) => [k, fieldError(k, values[k], options.limits)]));
  const invalid = Object.values(errors).some(Boolean);
  const nameOk = /^[a-z0-9][a-z0-9_-]{0,40}$/.test(name);

  const submit = () => run(async () => {
    const params = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, k in options.limits ? Number(v) : v]));
    await post("/api/finetune/submit", { name, model: model.trim(), dataset_id: train.checked!.id, test_dataset_id: test.checked?.id ?? null, params });
    onSubmitted(name);
  });

  return (
    <div className="card stack">
      <h2>New training run</h2>
      <label className="field">
        Training data (.jsonl or .csv)
        <input type="file" accept=".jsonl,.csv" onChange={(e) => { test.clear(); train.check(e.target.files?.[0]); }} />
        <span className="tiny">Chat rows: {'{"messages": [...], "tools": [...]}'}. Labelled rows: text and label columns.</span>
      </label>
      {train.busy && <p className="small muted">Checking the file...</p>}
      {train.error && <Note kind="critical">{train.error}</Note>}
      {train.checked && (
        <div className="stack-sm">
          <Note kind="good">
            {train.checked.examples} {train.checked.kind} examples
            {Object.keys(train.checked.counts).length > 0 && ` (${Object.entries(train.checked.counts).map(([k, v]) => `${v} ${k}`).join(", ")})`}
          </Note>
          <Warnings items={train.checked.warnings} />
          {train.checked.skipped_total > 0 && (
            <details><summary>{train.checked.skipped_total} rows skipped</summary><Log text={train.checked.skipped.join("\n")} /></details>
          )}
          <details><summary>First example, as the model will see it</summary><Log text={JSON.stringify(train.checked.first_example, null, 2)} /></details>
        </div>
      )}
      {train.checked && (
        <>
          <label className="field">
            Separate test file (optional)
            <input type="file" accept=".jsonl,.csv" onChange={(e) => test.check(e.target.files?.[0], train.checked!.id)} />
            <span className="tiny">Labelled rows scored after training. Without one, the validation rows are used.</span>
          </label>
          {test.error && <Note kind="critical">{test.error}</Note>}
          {test.checked && <Warnings items={test.checked.warnings.filter((w) => !w.startsWith("Labelled rows only") && !w.startsWith("Only "))} />}
          <div className="grid-2">
            <label className={`field ${name && !nameOk ? "invalid" : ""}`}>
              Name for the fine-tuned model
              <input value={name} onChange={(e) => setName(e.target.value)} />
              {name && !nameOk && <span className="field-error">Lowercase letters, numbers, - and _ only, at most 41 characters.</span>}
            </label>
            <label className="field">Base model<input value={model} onChange={(e) => setModel(e.target.value)} /></label>
          </div>
          <div className="row">
            <span className="small muted">Preset</span>
            <div className="segmented" role="group" aria-label="Preset">
              {Object.keys(options.presets).map((p) => (
                <button type="button" key={p} aria-pressed={p === preset} onClick={() => applyPreset(p)}>{p}</button>
              ))}
            </div>
            {!preset && <span className="tiny">Custom</span>}
          </div>
          {GROUPS.map((group) => (
            <div key={group.title}>
              <div className="fieldset-title eyebrow">{group.title}</div>
              <div className="params-grid">
                {group.fields.map(([field, label]) => (
                  <label className={`field ${errors[field] ? "invalid" : ""}`} key={field}>
                    {label}
                    {field === "scheduler" || field === "gpu" ? (
                      <select value={values[field]} onChange={(e) => setField(field, e.target.value)}>
                        {(field === "gpu" ? options.gpus : options.schedulers).map((o) => <option key={o}>{o}</option>)}
                      </select>
                    ) : (
                      <input type="number" step="any" min={options.limits[field][0]} max={options.limits[field][1]} value={values[field]} onChange={(e) => setField(field, e.target.value)} />
                    )}
                    {errors[field] && <span className="field-error">{errors[field]}</span>}
                  </label>
                ))}
              </div>
            </div>
          ))}
          <ErrorNote error={error} />
          {!status?.cluster.connected && <Note kind="warning">Connect on the Cluster page to start training.</Note>}
          <div>
            <button className="btn primary" disabled={busy || invalid || !nameOk || !status?.cluster.connected} onClick={submit}>
              {busy ? "Uploading..." : "Upload and start training"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}

/** Rows for one chart: latest entry per step and kind, because a resumed run logs steps again. */
function mergeRows(previous: MetricRow[], next: MetricRow[]): MetricRow[] {
  const byKey = new Map(previous.map((r) => [`${r.step}:${"val_loss" in r}`, r]));
  for (const r of next) byKey.set(`${r.step}:${"val_loss" in r}`, r);
  return [...byKey.values()].sort((a, b) => a.step - b.step);
}

/** Live while mounted and active. The connection closes when the chart closes, and that stops the server reading. */
export function useLiveMetrics(name: string | null, active: boolean, base = "/api/finetune") {
  const [rows, setRows] = useState<MetricRow[]>([]);
  const [ended, setEnded] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const previous = useRef<string | null>(null);
  useEffect(() => {
    if (previous.current !== name) {
      setRows([]);
      setEnded(false);
      setProblem(null);
      previous.current = name;
    }
    if (!name || !active) return;
    const source = new EventSource(`${base}/runs/${name}/metrics/stream`);
    source.addEventListener("metrics", (e) => setRows((old) => mergeRows(old, JSON.parse((e as MessageEvent).data))));
    source.addEventListener("end", () => { setEnded(true); source.close(); });
    source.addEventListener("problem", (e) => { setProblem(JSON.parse((e as MessageEvent).data).detail); source.close(); });
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) setProblem("Lost contact with the app server. Is it still running?");
    };
    return () => source.close();
  }, [name, active, base]);
  return { rows, ended, problem };
}

/**
 * The step where each full epoch ends, up to the latest logged step, so the lines appear as training reaches them.
 * Steps per epoch come from the trainer's total steps and the run's epochs, or else from a logged epoch fraction.
 * The end of the last epoch is the end of training, so it gets no line.
 */
export function epochMarkers(rows: MetricRow[], epochs?: number): Marker[] {
  const total = Math.max(0, ...rows.map((r) => r.total_steps ?? 0));
  const latest = [...rows].reverse().find((r) => (r.epoch ?? 0) > 0);
  const perEpoch = epochs && epochs > 0 && total ? total / epochs : latest ? latest.step / latest.epoch! : 0;
  const reached = Math.max(0, ...rows.map((r) => r.step));
  const end = Math.min(reached, total || reached);
  const out: Marker[] = [];
  if (perEpoch < 1) return out;
  for (let k = 1; k * perEpoch < end - 0.5; k++) out.push({ x: Math.round(k * perEpoch), label: `Epoch ${k}` });
  // Too many labels would overlap, so many epochs get unlabelled lines.
  return out.length > 8 ? out.map(({ x }) => ({ x })) : out;
}

const clock = (seconds: number) => {
  if (seconds >= 3600) return `${Math.floor(seconds / 3600)}h ${Math.round((seconds % 3600) / 60)}m`;
  return seconds >= 60 ? `${Math.round(seconds / 60)}m` : `${Math.round(seconds)}s`;
};

export function Progress({ rows }: { rows: MetricRow[] }) {
  const training = rows.filter((r) => r.loss != null);
  const last = training[training.length - 1];
  const total = Math.max(0, ...rows.map((r) => r.total_steps ?? 0));
  if (!last || !total) return null;
  const first = training[0];
  const perStep = last.step > first.step && last.time && first.time ? (last.time - first.time) / (last.step - first.step) : null;
  const left = Math.max(0, total - last.step);
  const vals = rows.filter((r) => r.val_loss != null);
  return (
    <div className="stack-sm">
      <div className="progress" role="progressbar" aria-label="Training progress" aria-valuenow={last.step} aria-valuemin={0} aria-valuemax={total}><div style={{ width: `${(last.step / total) * 100}%` }} /></div>
      <div className="stat-row">
        <div className="stat"><strong>{last.step} / {total}</strong><span>steps</span></div>
        <div className="stat"><strong>{fixed(last.epoch ?? null)}</strong><span>epoch</span></div>
        <div className="stat"><strong>{fixed(last.loss ?? null, 3)}</strong><span>training loss</span></div>
        {vals.length > 0 && <div className="stat"><strong>{fixed(vals[vals.length - 1].val_loss ?? null, 3)}</strong><span>validation loss</span></div>}
        {perStep != null && left > 0 && <div className="stat"><strong>{clock(perStep * left)}</strong><span>time left, roughly</span></div>}
      </div>
    </div>
  );
}

function RunDetail({ run, active, onCancelled }: { run: Run; active: boolean; onCancelled: () => void }) {
  const { rows, ended, problem } = useLiveMetrics(run.name, active);
  const [log, setLog] = useState("");
  const { busy, error, run: act } = useAction();
  usePoll(() => { get<{ log: string }>(`/api/finetune/runs/${run.name}/log`).then((l) => setLog(l.log)).catch(() => {}); }, 8000, active);

  const training = rows.filter((r) => r.loss != null);
  const lossRows = useMemo(() => {
    const byStep = new Map<number, Record<string, number>>();
    for (const r of rows) {
      const row = byStep.get(r.step) ?? { step: r.step };
      if (r.loss != null) row.loss = r.loss;
      if (r.val_loss != null) row.val_loss = r.val_loss;
      byStep.set(r.step, row);
    }
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  }, [rows]);
  const live = run.job && !ended;
  const epochs = Number(run.params?.epochs) || undefined;
  const markers = useMemo(() => epochMarkers(rows, epochs), [rows, epochs]);

  return (
    <div className="stack">
      <div className="card stack-sm">
        <div className="row spread">
          <h2>{run.name}</h2>
          <div className="row">
            <span className={`badge ${run.state === "FINISHED" ? "good" : run.state === "STOPPED" ? "" : "accent"}`}>{run.state.toLowerCase()}</span>
            {live && <span className="tiny">Updates every 5 seconds</span>}
            {run.job && (
              <button className="btn small danger" disabled={busy} onClick={() => act(async () => { await post(`/api/finetune/runs/${run.name}/cancel`); onCancelled(); })}>Cancel run</button>
            )}
          </div>
        </div>
        <ErrorNote error={error ?? problem} />
        {run.job?.state === "PENDING" && <Note>Waiting for a GPU ({run.job.reason}).</Note>}
        {rows.length === 0 && run.job?.state === "RUNNING" && <p className="small muted">Loading the model. Points appear when training starts.</p>}
        {rows.length === 0 && !run.job && <p className="small muted">This run logged no training points.</p>}
        <Progress rows={rows} />
      </div>
      {rows.length > 0 && (
        <>
          <ChartCard
            title="Loss" sub={`${training.length} training points, ${rows.length - training.length} validation points. Validation loss rising while training loss falls means overfitting.${markers.length ? " Dashed lines mark the end of each epoch." : ""}`}
            table={
              <table className="data">
                <thead><tr><th className="num">Step</th><th className="num">Training loss</th><th className="num">Validation loss</th></tr></thead>
                <tbody>{lossRows.map((r) => <tr key={r.step}><td className="num">{r.step}</td><td className="num">{fixed(r.loss, 4)}</td><td className="num">{fixed(r.val_loss, 4)}</td></tr>)}</tbody>
              </table>
            }
          >
            <Lines data={lossRows} x="step" height={280} series={[
              { key: "loss", label: "Training loss", color: seriesColor(0) },
              { key: "val_loss", label: "Validation loss", color: seriesColor(1), dots: true },
            ]} markers={markers} />
          </ChartCard>
          <div className="grid-2">
            <ChartCard title="Learning rate" sub="Follows the warmup and scheduler you chose.">
              <Lines data={training as unknown as Record<string, unknown>[]} x="step" height={170} format={(v) => v.toExponential(1)} series={[{ key: "learning_rate", label: "Learning rate", color: seriesColor(0) }]} markers={markers.map(({ x }) => ({ x }))} />
            </ChartCard>
            <ChartCard title="Gradient norm" sub="Sudden spikes suggest the learning rate is too high.">
              <Lines data={training as unknown as Record<string, unknown>[]} x="step" height={170} format={(v) => fixed(v, 2)} series={[{ key: "grad_norm", label: "Gradient norm", color: seriesColor(0) }]} markers={markers.map(({ x }) => ({ x }))} />
            </ChartCard>
          </div>
        </>
      )}
      <div className="card"><details open={!!run.job}><summary>Job log</summary><Log text={log} /></details></div>
    </div>
  );
}

const PARAM_ROWS: [string, string][] = [
  ["model", "Base model"], ["epochs", "Epochs"], ["lr", "Learning rate"], ["batch_size", "Batch size"], ["grad_accum", "Gradient accumulation"],
  ["max_length", "Max tokens"], ["warmup_ratio", "Warmup ratio"], ["weight_decay", "Weight decay"], ["scheduler", "Scheduler"],
  ["lora_r", "LoRA rank"], ["lora_alpha", "LoRA alpha"], ["lora_dropout", "LoRA dropout"], ["val_ratio", "Validation ratio"], ["seed", "Seed"],
];

function CompareRuns({ runs, chosen }: { runs: Run[]; chosen: string[] }) {
  const [data, setData] = useState<Record<string, MetricRow[]>>({});
  useEffect(() => {
    for (const name of chosen) {
      get<MetricRow[]>(`/api/finetune/runs/${name}/metrics`).then((rows) => setData((d) => ({ ...d, [name]: rows }))).catch(() => {});
    }
  }, [chosen.join(",")]); // eslint-disable-line react-hooks/exhaustive-deps

  // Colors follow the run's place in the full list, so unticking one run doesn't repaint the others.
  const color = (name: string) => seriesColor(runs.findIndex((r) => r.name === name));
  const merged = (field: "loss" | "val_loss") => {
    const byStep = new Map<number, Record<string, number>>();
    for (const name of chosen) {
      for (const r of data[name] ?? []) {
        if (r[field] == null) continue;
        const row = byStep.get(r.step) ?? { step: r.step };
        row[name] = r[field]!;
        byStep.set(r.step, row);
      }
    }
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  };
  const series = chosen.map((name) => ({ key: name, label: name, color: color(name) }));
  const params = chosen.map((name) => runs.find((r) => r.name === name)?.params ?? {});
  const differs = (k: string) => new Set(params.map((p) => String(p?.[k] ?? ""))).size > 1;

  return (
    <div className="stack">
      <div className="grid-2">
        <ChartCard title="Training loss by run"><Lines data={merged("loss")} x="step" series={series} /></ChartCard>
        <ChartCard title="Validation loss by run"><Lines data={merged("val_loss")} x="step" series={series.map((s) => ({ ...s, dots: true }))} /></ChartCard>
      </div>
      <div className="card">
        <h3>Settings</h3>
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Setting</th>{chosen.map((n) => <th key={n}>{n}</th>)}</tr></thead>
            <tbody>
              {PARAM_ROWS.map(([key, label]) => (
                <tr key={key} className={differs(key) ? "differs" : undefined}>
                  <td>{label}</td>{params.map((p, i) => <td key={i}>{String(p?.[key] ?? "n/a")}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

const MODES = ["Investigator LLM", "quick_score"] as const;

export default function FinetunePage({ active, status }: { active: boolean; status: Status | null }) {
  const [mode, setMode] = useState<(typeof MODES)[number]>("Investigator LLM");
  return (
    <div className="stack">
      <div className="row">
        <span className="small muted">Model to train</span>
        <Segmented value={mode} options={MODES} onChange={setMode} label="Model to train" />
      </div>
      {mode === "quick_score" ? <QuickScoreTrain active={active} status={status} /> : <LlmFinetune active={active} status={status} />}
    </div>
  );
}

function LlmFinetune({ active, status }: { active: boolean; status: Status | null }) {
  const [options, setOptions] = useState<Options | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [compare, setCompare] = useState<string[]>([]);
  const [loadError, setLoadError] = useState<string | null>(null);
  const connected = !!status?.cluster.connected;

  useEffect(() => { get<Options>("/api/finetune/options").then(setOptions).catch((e) => setLoadError(e.message)); }, []);
  const load = () => get<Run[]>("/api/finetune/runs").then((r) => { setRuns(r); setLoadError(null); }).catch((e) => setLoadError(e.message));
  usePoll(load, 15000, active && connected);

  const run = runs.find((r) => r.name === selected);
  return (
    <div className="stack">
      <ErrorNote error={loadError} />
      {options && <Submit options={options} status={status} onSubmitted={(name) => { setSelected(name); load(); }} />}
      <div className="card stack-sm">
        <h2>Training runs</h2>
        {!connected && <p className="small muted">Connect on the Cluster page to see runs.</p>}
        {connected && runs.length === 0 && <p className="small muted">Nothing yet.</p>}
        {runs.length > 0 && (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Compare</th><th>Name</th><th>State</th><th>Elapsed</th><th className="num">Val loss before</th><th className="num">Val loss after</th><th className="num">Epochs</th><th className="num">LR</th><th className="num">Rank</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.name} className={`clickable ${r.name === selected ? "selected" : ""}`} onClick={() => setSelected(r.name)}>
                    <td onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox" aria-label={`Compare ${r.name}`} checked={compare.includes(r.name)} disabled={!compare.includes(r.name) && compare.length >= 8}
                        onChange={(e) => setCompare((c) => (e.target.checked ? [...c, r.name] : c.filter((x) => x !== r.name)))}
                      />
                    </td>
                    <td><button className="link" onClick={() => setSelected(r.name)}>{r.name}</button></td>
                    <td>{r.state.toLowerCase()}</td>
                    <td>{r.job?.elapsed ?? ""}</td>
                    <td className="num">{fixed(r.metrics?.val_loss_before as number | undefined, 3)}</td>
                    <td className="num">{fixed(r.metrics?.val_loss_after as number | undefined, 3)}</td>
                    <td className="num">{r.params?.epochs ?? ""}</td>
                    <td className="num">{r.params?.lr ?? ""}</td>
                    <td className="num">{r.params?.lora_r ?? ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      {compare.length >= 2 && <CompareRuns runs={runs} chosen={compare} />}
      {run && <RunDetail key={run.name} run={run} active={active} onCancelled={load} />}
    </div>
  );
}
