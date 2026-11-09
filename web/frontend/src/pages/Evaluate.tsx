import { PencilSimple, Plus, Question, Trash, XCircle } from "@phosphor-icons/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Comparison, Example, followJob, get, JobEvent, Models, post, postFile, Run, ScamMetrics, Status } from "../api";
import { Bars, ChartCard, Confusion, MetricsTable, rateFields, seriesColor } from "../components/charts";
import { Scorecard } from "../components/Scorecard";
import { RISK, Timeline } from "../components/Timeline";
import { ErrorNote, Note, Pager, percent, Segmented, Thinking, useAction, usePage, usePoll, Warnings } from "../components/ui";

interface QuickRow { text: string; label: string; base: string | null; adapter: string | null; base_raw: string; adapter_raw: string }
interface Quick {
  status: string; reason?: string; error?: string; source?: string; total_rows?: number; warnings?: string[];
  rows?: QuickRow[]; models?: Record<"base" | "adapter", ScamMetrics>;
}
interface TestSet { id: string; name: string; messages: number; scam: number; genuine: number; unlabelled: number; skipped: string[]; skipped_total: number; warnings: string[] }

const percentAxis = (v: number) => `${Math.round(v * 100)}%`;

function metricRows(cells: { key: string; metrics: ScamMetrics }[]) {
  return [
    { metric: "Accuracy", field: "accuracy" as const },
    { metric: "Precision", field: "precision" as const },
    { metric: "Recall", field: "recall" as const },
  ].map(({ metric, field }) => {
    const row: Record<string, unknown> = { metric };
    for (const c of cells) Object.assign(row, rateFields(c.key, c.metrics[field]));
    return row;
  }).concat([Object.fromEntries([["metric", "F1 (no interval)"], ...cells.map((c) => [c.key, c.metrics.f1])])]);
}

function RiskChip({ risk, error }: { risk: string | null; error?: string | null }) {
  if (error) return <span className="badge critical"><XCircle size={14} weight="fill" aria-hidden />crashed</span>;
  const style = risk ? RISK[risk as keyof typeof RISK] : undefined;
  if (!style) return <span className="badge"><Question size={14} weight="bold" aria-hidden />unreadable</span>;
  return <span className={`badge ${style.kind}`}><style.Icon size={14} weight="fill" aria-hidden />{style.label.toLowerCase()}</span>;
}

function QuickClassification({ runs, active }: { runs: Run[]; active: boolean }) {
  const finished = runs.filter((r) => r.metrics);
  const [name, setName] = useState("");
  const [data, setData] = useState<Quick | null>(null);
  const { error, run } = useAction();
  const chosen = name || finished[0]?.name || "";
  usePoll(() => { if (chosen) run(async () => setData(await get<Quick>(`/api/finetune/runs/${chosen}/eval`))); }, 20000, active && !!chosen);
  useEffect(() => setData(null), [chosen]);

  const models = data?.models;
  const series = [
    { key: "adapter", label: `${chosen} (adapter on)`, color: seriesColor(0), errors: true },
    { key: "base", label: "Base model (adapter off)", color: seriesColor(1), errors: true },
  ];
  return (
    <div className="stack">
      <div className="card stack-sm">
        <h2>Quick classification</h2>
        {finished.length === 0 ? <p className="small muted">No finished runs yet. Connect on the Cluster page if you expected some.</p> : (
          <label className="field field-narrow">Training run
            <select value={chosen} onChange={(e) => setName(e.target.value)}>{finished.map((r) => <option key={r.name}>{r.name}</option>)}</select>
          </label>
        )}
        <ErrorNote error={error} />
        {data?.status === "pending" && <Note>This run has no evaluation yet. It may still be running, or it may have hit its time limit first.</Note>}
        {data?.status === "not_available" && <Note>Not available. {data.reason}</Note>}
        {data?.status === "failed" && <Note kind="critical">The evaluation failed, but the adapter is saved. {data.error}</Note>}
        <Warnings items={data?.warnings} />
      </div>
      {models && (
        <>
          <ChartCard
            title="Adapter on and off" sub={`n = ${data!.rows!.length} ${data!.source} rows. Whiskers are 95% Wilson intervals. Overlapping whiskers mean the difference may be chance.`}
            table={<MetricsTable rows={[{ label: `${chosen} (adapter on)`, metrics: models.adapter }, { label: "Base model", metrics: models.base }]} />}
          >
            <Bars data={metricRows([{ key: "adapter", metrics: models.adapter }, { key: "base", metrics: models.base }])} x="metric" series={series} domain={[0, 1]} format={percentAxis} />
          </ChartCard>
          <div className="card stack-sm">
            <h3>Confusion matrices</h3>
            <p className="chart-sub">Unreadable means the reply wasn't a verdict. It counts as not scam, and is never correct. Adapter: {models.adapter.unreadable}. Base: {models.base.unreadable}.</p>
            <div className="matrix-row">
              <Confusion title="Adapter on" confusion={models.adapter.confusion} columns={["likely_scam", "likely_genuine", "unreadable"]} />
              <Confusion title="Adapter off" confusion={models.base.confusion} columns={["likely_scam", "likely_genuine", "unreadable"]} />
            </div>
          </div>
          <div className="card">
            <details>
              <summary>Rows where the two models differ ({data!.rows!.filter((r) => r.base !== r.adapter).length})</summary>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th>Message</th><th>Actual</th><th>Adapter on</th><th>Adapter off</th></tr></thead>
                  <tbody>
                    {data!.rows!.filter((r) => r.base !== r.adapter).map((r, i) => (
                      <tr key={i}>
                        <td className="message-cell">{r.text}</td><td>{r.label.replace("likely_", "")}</td>
                        <td title={r.adapter_raw}><RiskChip risk={r.adapter} /></td><td title={r.base_raw}><RiskChip risk={r.base} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </div>
        </>
      )}
    </div>
  );
}

interface TypedRow { key: number; text: string; channel: string; sender: string; headers: string; label: "" | "scam" | "genuine" }
interface ExampleMessage { label: string; text: string; channel: string; sender: string; headers: string }

const SOURCES = ["Type messages", "Sample messages", "Upload a file"] as const;
const MAX_TYPED = 50;
let nextRowKey = 1;
const emptyRow = (): TypedRow => ({ key: nextRowKey++, text: "", channel: "sms", sender: "", headers: "", label: "" });

/** Messages typed into the page. A label is optional: unlabelled messages are compared but not scored. */
function TypedMessages({ rows, setRows, problems }: { rows: TypedRow[]; setRows: (f: (rows: TypedRow[]) => TypedRow[]) => void; problems: Record<number, string> }) {
  const [examples, setExamples] = useState<ExampleMessage[]>([]);
  useEffect(() => { get<ExampleMessage[]>("/api/examples").then(setExamples).catch(() => {}); }, []);
  const update = (key: number, change: Partial<TypedRow>) => setRows((all) => all.map((r) => (r.key === key ? { ...r, ...change } : r)));
  const addExample = (label: string) => {
    const e = examples.find((x) => x.label === label);
    if (!e) return;
    const row = { ...emptyRow(), text: e.text, channel: e.channel, sender: e.sender, headers: e.headers,
                  label: (e.label.startsWith("Scam: ") ? "scam" : "genuine") as TypedRow["label"] };
    // An untouched empty first row is replaced rather than left behind.
    setRows((all) => (all.length === 1 && !all[0].text.trim() ? [row] : [...all, row]));
  };
  return (
    <div className="stack-sm">
      {rows.map((r, i) => (
        <fieldset className="message-row" key={r.key}>
          <div className="row spread">
            <legend className="eyebrow">Message {i + 1}</legend>
            {rows.length > 1 && (
              <button type="button" className="btn small" aria-label={`Remove message ${i + 1}`} onClick={() => setRows((all) => all.filter((x) => x.key !== r.key))}>
                <Trash size={14} aria-hidden />Remove
              </button>
            )}
          </div>
          <label className={`field ${problems[r.key] ? "invalid" : ""}`}>
            Message text
            <textarea rows={3} value={r.text} onChange={(e) => update(r.key, { text: e.target.value })} aria-invalid={!!problems[r.key]} />
            {problems[r.key] && <span className="field-error">{problems[r.key]}</span>}
          </label>
          <div className="grid-3">
            <label className="field">Channel
              <select value={r.channel} onChange={(e) => update(r.key, { channel: e.target.value })}>
                {["sms", "email", "chat"].map((c) => <option key={c}>{c}</option>)}
              </select>
            </label>
            <label className="field">Sender (optional)
              <input value={r.sender} onChange={(e) => update(r.key, { sender: e.target.value })} placeholder={r.channel === "email" ? "Name <address>" : "DBS or +65 ..."} />
            </label>
            <label className="field">Actually a scam?
              <select value={r.label} onChange={(e) => update(r.key, { label: e.target.value as TypedRow["label"] })}>
                <option value="">Not labelled (compare only)</option>
                <option value="scam">Scam</option>
                <option value="genuine">Genuine</option>
              </select>
            </label>
          </div>
          {r.channel === "email" && (
            <label className="field">Email headers (optional)
              <textarea rows={2} value={r.headers} onChange={(e) => update(r.key, { headers: e.target.value })} />
            </label>
          )}
        </fieldset>
      ))}
      <div className="row">
        <button type="button" className="btn" disabled={rows.length >= MAX_TYPED} onClick={() => setRows((all) => [...all, emptyRow()])}>
          <Plus size={16} aria-hidden />Add message
        </button>
        {examples.length > 0 && (
          <label className="field field-narrow">
            <span className="visually-hidden">Add an example message</span>
            <select value="" disabled={rows.length >= MAX_TYPED} onChange={(e) => addExample(e.target.value)}>
              <option value="">Add an example...</option>
              {examples.map((e) => <option key={e.label} value={e.label}>{e.label}</option>)}
            </select>
          </label>
        )}
        <span className="tiny">{rows.length} of {MAX_TYPED} messages</span>
      </div>
    </div>
  );
}

function StartComparison({ models, tools, running, onStarted }: { models: Models | null; tools: string[]; running: boolean; onStarted: (id: string) => void }) {
  const [source, setSource] = useState<(typeof SOURCES)[number]>("Type messages");
  const [rows, setRows] = useState<TypedRow[]>(() => [emptyRow()]);
  const [problems, setProblems] = useState<Record<number, string>>({});
  const [fileSet, setFileSet] = useState<TestSet | null>(null);
  const [chosen, setChosen] = useState<string[]>([]);
  const [systems, setSystems] = useState<string[]>(["S4"]);
  const [repeats, setRepeats] = useState(1);
  const [disabled, setDisabled] = useState<string[]>([]);
  const [name, setName] = useState("");
  const { busy, error, setError, run } = useAction();

  // Keep only models the server offers now. A model that stopped being served would stay ticked but hidden,
  // and every investigation with it would fail.
  const servedIds = (models?.models ?? []).map((m) => m.id).join("\n");
  useEffect(() => {
    if (!models) return;
    const served = new Set(models.models.map((m) => m.id));
    setChosen((c) => {
      const kept = c.filter((id) => served.has(id));
      return kept.length ? kept : models.selected ? [models.selected] : [];
    });
  }, [servedIds, models?.selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const typed = source === "Type messages";
  const toggle = (list: string[], value: string, on: boolean) => (on ? [...list, value] : list.filter((x) => x !== value));
  const cells = chosen.length * systems.length;
  const messageCount = typed ? rows.length : fileSet?.messages ?? 0;
  const total = messageCount * cells * repeats;
  const ready = typed ? rows.length > 0 : !!fileSet;

  const editRows = (f: (rows: TypedRow[]) => TypedRow[]) => {
    setRows(f);
    setProblems({});
    setError(null);  // an earlier "empty message" error no longer applies once the rows change
  };

  const start = () => run(async () => {
    let testSetId = fileSet?.id;
    if (typed) {
      const empty = Object.fromEntries(rows.filter((r) => !r.text.trim()).map((r) => [r.key, "Type the message, or remove this row."]));
      setProblems(empty);
      if (Object.keys(empty).length) throw new Error("Some messages are empty. Fill them in or remove them.");
      const created = await post<TestSet>("/api/evaluate/test-sets/typed", {
        messages: rows.map((r) => ({ text: r.text, channel: r.channel, sender: r.sender || null,
                                     headers: r.channel === "email" ? r.headers || null : null, label: r.label || null })),
      });
      testSetId = created.id;
    }
    const job = await post<{ id: string }>("/api/evaluate/comparisons", { test_set_id: testSetId, models: chosen, systems, repeats, disabled_tools: disabled, name });
    setName("");
    onStarted(job.id);
  });

  return (
    <div className="card stack">
      <h2>Full agent comparison</h2>
      <div className="stack-sm">
        <div className="row">
          <span className="small muted">Messages to compare</span>
          <Segmented label="Messages to compare" value={source} options={SOURCES} onChange={setSource} />
        </div>
        {typed && <TypedMessages rows={rows} setRows={editRows} problems={problems} />}
        {source === "Sample messages" && (
          <div>
            <button className="btn" onClick={() => run(async () => setFileSet(await get<TestSet>("/api/evaluate/test-sets/sample")))}>Use sample messages</button>
          </div>
        )}
        {source === "Upload a file" && (
          <label className="field">Labelled test set (.jsonl or .csv)
            <input type="file" className="file-input" accept=".jsonl,.csv" onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) run(async () => setFileSet(await postFile<TestSet>(`/api/evaluate/test-sets?filename=${encodeURIComponent(f.name)}`, f)));
            }} />
          </label>
        )}
        {!typed && fileSet && (
          <Note kind="good">
            {fileSet.name}: {fileSet.messages} messages ({fileSet.scam} scam, {fileSet.genuine} genuine{fileSet.unlabelled ? `, ${fileSet.unlabelled} not labelled` : ""})
            {fileSet.skipped_total ? `, ${fileSet.skipped_total} rows skipped` : ""}
          </Note>
        )}
        {!typed && <Warnings items={fileSet?.warnings} />}
      </div>
      <div className="grid-3">
        <fieldset className="plain-fieldset stack-sm">
          <legend className="small muted">Models to compare</legend>
          {models?.models.map((m) => (
            <label className="check" key={m.id}>
              <input type="checkbox" checked={chosen.includes(m.id)} onChange={(e) => setChosen((c) => toggle(c, m.id, e.target.checked))} />
              <span className="mono">{m.id}</span>{m.parent && <span className="badge accent">fine-tuned</span>}
            </label>
          ))}
          {models && models.models.length < 2 && <span className="tiny">Only one model is served. Serve more on the Cluster page to compare them.</span>}
          {models && !models.reachable && <span className="field-error">The LLM server is not reachable, so every run would fail.</span>}
        </fieldset>
        <fieldset className="plain-fieldset stack-sm">
          <legend className="small muted">Systems</legend>
          {["S4", "S3", "S2", "S1"].map((s) => (
            <label className="check" key={s}><input type="checkbox" checked={systems.includes(s)} onChange={(e) => setSystems((c) => toggle(c, s, e.target.checked))} /> {s}</label>
          ))}
          <label className="field">Repeats per message
            <input type="number" min={1} max={10} value={repeats} onChange={(e) => setRepeats(Math.max(1, Math.min(10, Number(e.target.value) || 1)))} />
          </label>
        </fieldset>
        <details>
          <summary>Disable tools{disabled.length ? `: ${disabled.length} off` : ""}</summary>
          <div className="stack-sm disclosure-body">
            {tools.map((t) => (
              <label className="check" key={t}>
                <input type="checkbox" checked={disabled.includes(t)} onChange={(e) => setDisabled((d) => toggle(d, t, e.target.checked))} /><code>{t}</code>
              </label>
            ))}
          </div>
        </details>
      </div>
      <ErrorNote error={error} />
      {cells > 8 && <Note kind="warning">Choose at most 8 model and system combinations, so each can have its own color in the charts.</Note>}
      <label className="field">
        Name (optional)
        <input value={name} maxLength={80} placeholder="e.g. S4 with old quick_score" onChange={(e) => setName(e.target.value)} />
      </label>
      <div className="row">
        <button className="btn primary" disabled={busy || running || !ready || !cells || cells > 8} onClick={start}>Start comparison</button>
        {ready && cells > 0 && <span className="tiny">{total} investigation{total === 1 ? "" : "s"}</span>}
        {running && <span className="tiny">A comparison is already running.</span>}
      </div>
    </div>
  );
}

function ExampleTable({ examples, cellKeys, onTrace }: { examples: Example[]; cellKeys: string[]; onTrace: (runId: string) => void }) {
  const [filter, setFilter] = useState<"All" | "Disagreements" | "Errors">("All");
  const shown = examples.filter((e) => (filter === "All" ? true : filter === "Errors" ? e.has_error : e.disagree));
  return (
    <div className="card stack-sm">
      <div className="row spread">
        <h3>Verdicts by message ({shown.length} of {examples.length})</h3>
        <Segmented label="Filter examples" value={filter} options={["All", "Disagreements", "Errors"] as const} onChange={setFilter} />
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead><tr><th>Message</th><th>Actual</th>{cellKeys.map((k) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody>
            {shown.map((e) => (
              <tr key={e.id}>
                <td className="message-cell">
                  <div>{e.text.length > 160 ? `${e.text.slice(0, 160)}...` : e.text}</div>
                  <div className="tiny mono">{e.id} · {e.channel}{e.sender ? ` · ${e.sender}` : ""}</div>
                </td>
                <td>{e.label ?? <span className="tiny">not labelled</span>}</td>
                {cellKeys.map((k) => (
                  <td key={k}>
                    <div className="stack-xs">
                      {e.runs.filter((r) => r.cell === k).map((r) => (
                        <button key={r.run_id} className="chip-button" title="Open the investigation trace" aria-label={`Open trace ${r.run_id}`} onClick={() => onTrace(r.run_id)}>
                          <RiskChip risk={r.risk} error={r.error} />
                        </button>
                      ))}
                    </div>
                  </td>
                ))}
              </tr>
            ))}
            {shown.length === 0 && <tr><td colSpan={2 + cellKeys.length} className="muted">Nothing here.</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TraceModal({ runId, onClose }: { runId: string; onClose: () => void }) {
  const [events, setEvents] = useState<JobEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { get<JobEvent[]>(`/api/traces/${runId}`).then(setEvents).catch((e) => setError(e.message)); }, [runId]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal stack-sm" role="dialog" aria-modal="true" aria-label="Investigation trace" onClick={(e) => e.stopPropagation()}>
        <div className="row spread">
          <h3 className="mono">{runId}</h3>
          <button className="btn small" onClick={onClose} autoFocus>Close</button>
        </div>
        <ErrorNote error={error} />
        {events && <Timeline events={events} />}
      </div>
    </div>
  );
}

function ComparisonView({ doc }: { doc: Comparison }) {
  const [trace, setTrace] = useState<string | null>(null);
  const keys = Object.keys(doc.cells);
  const cells = keys.map((k) => doc.cells[k]);
  const color = (k: string) => seriesColor(keys.indexOf(k));
  const repeats = doc.config.repeats;
  const labelled = doc.examples.filter((e) => e.label).length;
  const tableFirst = labelled === 0 || doc.examples.length <= 20;
  const note = (counts: number[], what: string, messages: number) => {
    const values = [...new Set(counts)];
    return `n = ${values.join(" or ")} ${what}${values.join() === "1" ? "" : "s"} (${messages} message${messages === 1 ? "" : "s"} × ${repeats} repeat${repeats === 1 ? "" : "s"})`;
  };
  const sampleNote = note(keys.map((k) => doc.cells[k].n), "scored run", labelled);
  const usageNote = note(keys.map((k) => doc.cells[k].finished), "finished run", doc.test_set.messages);
  const errors = cells.reduce((sum, c) => sum + c.errors, 0);

  const perCell = (field: "tool_calls" | "tokens" | "latency_s") =>
    keys.map((k) => ({ cell: k, value: doc.cells[k][field] }));
  const via = [...new Set(cells.flatMap((c) => Object.keys(c.verdict_via)))];
  const toolNames = [...new Set(cells.flatMap((c) => Object.keys(c.tools_used)))];
  const reviewed = keys.filter((k) => doc.cells[k].review_approval.n > 0);

  return (
    <div className="stack">
      <div className="card stack-sm">
        <div className="row spread">
          <div>
            <h2>{doc.name || doc.test_set.name}</h2>
            {doc.name && <span className="tiny">{doc.test_set.name}</span>}
          </div>
          <div className="row">
            <span className="badge">{doc.status}</span>
            <span className={`badge ${doc.config.tool_mode === "replay" ? "good" : "warning"}`}>tools: {doc.config.tool_mode}</span>
            <span className="tiny">{doc.sources ? `${doc.sources} comparisons, latest ${doc.created}` : doc.created}</span>
          </div>
        </div>
        {doc.error && <Note kind="critical">{doc.error}</Note>}
        <Warnings items={doc.warnings} />
        {errors > 0 && <Note kind="critical">{errors} runs crashed. They are left out of the scores, and are listed in the example table.</Note>}      </div>
      {labelled === 0 && <Note>None of these messages has a label, so there are no accuracy scores. Compare each model's verdict below; select a verdict to see how the agent reached it.</Note>}
      {/* With few messages the side-by-side verdicts say more than the charts, so they come first. */}
      {tableFirst && <ExampleTable examples={doc.examples} cellKeys={keys} onTrace={setTrace} />}
      {labelled > 0 && <ChartCard
        title="Verdict scores" sub={sampleNote}
        table={<MetricsTable rows={keys.map((k) => ({ label: k, metrics: doc.cells[k] }))} />}
      >
        <Bars
          data={metricRows(keys.map((k) => ({ key: k, metrics: doc.cells[k] })))} x="metric" domain={[0, 1]} format={percentAxis} height={280}
          series={keys.map((k) => ({ key: k, label: k, color: color(k), errors: true }))}
        />
      </ChartCard>}
      {labelled > 0 && (
        <div className="card stack-sm">
          <h3>3-way confusion matrix</h3>
          <p className="chart-sub">{sampleNote}. Crashed and unlabelled runs are not counted.</p>
          <div className="matrix-row">
            {keys.map((k) => <Confusion key={k} title={k} confusion={doc.cells[k].confusion} columns={["likely_scam", "unsure", "likely_genuine"]} />)}
          </div>
        </div>
      )}
      <Scorecard keys={keys} cells={doc.cells} repeats={repeats} />
      <div className="grid-3">
        {(["tool_calls", "tokens", "latency_s"] as const).map((field) => (
          <ChartCard key={field} title={{ tool_calls: "Tool calls per message", tokens: "Tokens per message", latency_s: "Seconds per message" }[field]} sub={`Mean. ${usageNote}`}>
            <Bars data={perCell(field)} x="cell" horizontal format={field === "tokens" ? (v) => String(Math.round(v)) : undefined} series={[{ key: "value", label: field, color: seriesColor(0) }]} />
          </ChartCard>
        ))}
      </div>
      <div className="grid-2">
        <ChartCard title="How the verdict arrived" sub={`Runs per route. "tool" is normal. The others mean the model didn't use submit_verdict properly. ${usageNote}`}>
          <Bars
            stacked horizontal integer x="cell" format={(v) => String(Math.round(v))}
            data={keys.map((k) => ({ cell: k, ...doc.cells[k].verdict_via }))}
            series={via.map((v, i) => ({ key: v, label: v, color: seriesColor(i) }))}
          />
        </ChartCard>
        <ChartCard title="Reviewer approval" sub={reviewed.length ? `Share of drafts approved, with 95% intervals. ${usageNote}` : "The reviewer was off in every run."}>
          {reviewed.length > 0 && (
            <Bars
              horizontal x="cell" domain={[0, 1]} format={percentAxis}
              data={reviewed.map((k) => ({ cell: k, ...rateFields("approval", doc.cells[k].review_approval) }))}
              series={[{ key: "approval", label: "Approved", color: seriesColor(0), errors: true }]}
            />
          )}
        </ChartCard>
      </div>
      <ChartCard title="Tools used" sub={`Calls per tool, all runs. ${usageNote}`}>
        <Bars
          integer x="tool" format={(v) => String(Math.round(v))}
          data={toolNames.map((t) => ({ tool: t, ...Object.fromEntries(keys.map((k) => [k, doc.cells[k].tools_used[t] ?? 0])) }))}
          series={keys.map((k) => ({ key: k, label: k, color: color(k) }))}
        />
      </ChartCard>
      {repeats > 1 && (
        <div className="card">
          <h3>Accuracy on each repeat</h3>
          <div className="table-wrap">
            <table className="data">
              <tbody>{keys.map((k) => <tr key={k}><td>{k}</td><td>{doc.cells[k].accuracy_per_repeat.map((a) => percent(a)).join(", ")}</td></tr>)}</tbody>
            </table>
          </div>
        </div>
      )}
      {!tableFirst && <ExampleTable examples={doc.examples} cellKeys={keys} onTrace={setTrace} />}
      {trace && <TraceModal runId={trace} onClose={() => setTrace(null)} />}
    </div>
  );
}

export default function EvaluatePage({ active, status, models }: { active: boolean; status: Status | null; models: Models | null }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [tools, setTools] = useState<string[]>([]);
  const [saved, setSaved] = useState<{ id: string; name: string | null; status: string; created: string; test_set: { name: string; messages: number }; config: { models: string[]; systems: string[] }; runs: number; total: number }[]>([]);
  const [renaming, setRenaming] = useState<{ id: string; name: string } | null>(null);
  const renameAction = useAction();
  const savedPage = usePage(saved, 10);
  const [current, setCurrentState] = useState<string | null>(null);
  // Read by the job stream's callbacks, which would otherwise see a stale `current`.
  const currentRef = useRef<string | null>(null);
  const setCurrent = (id: string | null) => { currentRef.current = id; setCurrentState(id); };
  const [doc, setDoc] = useState<Comparison | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [progress, setProgress] = useState<{ done: number; total: number; model: string; system: string; message_id: string } | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const stop = useRef<() => void>(() => {});
  const lastLoad = useRef(0);
  const { error, run } = useAction();
  const connected = !!status?.cluster.connected;

  usePoll(() => { get<Run[]>("/api/finetune/runs").then(setRuns).catch(() => {}); }, 30000, active && connected);
  const loadSaved = () => get<typeof saved>("/api/evaluate/comparisons").then(setSaved).catch(() => {});
  // Drop the answer if the person has opened something else meanwhile, so a running
  // comparison's refreshes never replace the saved or combined view they are reading.
  const loadDoc = (id: string) => get<Comparison>(`/api/evaluate/comparisons/${id}`)
    .then((d) => { if (currentRef.current === id) setDoc(d); }).catch(() => {});
  const saveName = () => renameAction.run(async () => {
    if (!renaming) return;
    await post(`/api/evaluate/comparisons/${renaming.id}`, { name: renaming.name }, "PATCH");
    if (doc?.id === renaming.id) loadDoc(renaming.id);
    setRenaming(null);
    await loadSaved();
  });

  const follow = (id: string) => {
    stop.current();
    setJobId(id);
    setCurrent(id);
    setProgress(null);
    stop.current = followJob(id, (ev) => {
      if (ev.type === "progress") {
        setProgress(ev.data);
        // Charts fill in as results arrive, without rereading the file for every message.
        if (currentRef.current === id && Date.now() - lastLoad.current > 3000) {
          lastLoad.current = Date.now();
          loadDoc(id);
        }
      } else if (ev.type === "end") {
        setJobId(null);
        loadDoc(id);
        loadSaved();
      }
    });
  };

  useEffect(() => {
    get<{ tools: string[] }>("/api/tools").then((t) => setTools(t.tools)).catch(() => {});
    loadSaved();
    // A comparison keeps running on the server, so a reloaded page picks it up again.
    get<{ id: string; status: string }[]>("/api/jobs?kind=comparison").then((jobs) => {
      const running = jobs.find((j) => j.status === "running");
      if (running) follow(running.id);
    }).catch(() => {});
    return () => stop.current();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const open = (id: string) => {
    setCurrent(id);
    loadDoc(id);
  };
  // Saved comparisons in table order, so the chart colors follow the rows.
  const pickedInOrder = saved.filter((s) => picked.includes(s.id)).map((s) => s.id);
  const togglePick = (id: string, on: boolean) => setPicked((p) => (on ? [...p, id] : p.filter((x) => x !== id)));
  const showCombined = () => run(async () => {
    const combined = await get<Comparison>(`/api/evaluate/comparisons/combined?ids=${pickedInOrder.map(encodeURIComponent).join(",")}`);
    setCurrent(combined.id);
    setDoc(combined);
  });

  const ready = useMemo(() => doc && doc.id === current && Object.values(doc.cells).some((c) => c.runs > 0), [doc, current]);
  const cancel = () => run(async () => { if (jobId) await post(`/api/jobs/${jobId}/cancel`); });
  // Runs only what the saved comparison is missing, into the same comparison.
  const resumeAction = useAction();
  const resume = (id: string) => resumeAction.run(async () => {
    const job = await post<{ id: string }>(`/api/evaluate/comparisons/${id}/continue`);
    follow(job.id);
    loadSaved();
  });

  return (
    <div className="stack">
      <QuickClassification runs={runs} active={active} />
      <StartComparison models={models} tools={tools} running={!!jobId} onStarted={follow} />
      <ErrorNote error={error} />
      {jobId && (
        <div className="card stack-sm">
          <div className="row spread">
            <h3 aria-live="polite"><Thinking label="Comparison running" /></h3>
            <button className="btn small danger" onClick={cancel}>Cancel after this message</button>
          </div>
          {progress && (
            <>
              <div className="progress" role="progressbar" aria-label="Comparison progress" aria-valuenow={progress.done} aria-valuemin={0} aria-valuemax={progress.total}><div style={{ width: `${(progress.done / progress.total) * 100}%` }} /></div>
              <p className="small muted">{progress.done} of {progress.total}. Last: <span className="mono">{progress.message_id}</span> on <span className="mono">{progress.model} · {progress.system}</span></p>
            </>
          )}
          {!progress && <p className="small muted">Starting the tool server and the first investigation...</p>}
        </div>
      )}
      {saved.length > 0 && (
        <div className="card stack-sm">
          <div className="row spread">
            <h2>Saved comparisons</h2>
            <div className="row">
              {pickedInOrder.length > 0 && <button className="btn small" onClick={() => setPicked([])}>Clear</button>}
              <button className="btn small primary" disabled={pickedInOrder.length < 2} onClick={showCombined}>
                Compare{pickedInOrder.length ? ` (${pickedInOrder.length})` : ""}
              </button>
            </div>
          </div>
          <ErrorNote error={renameAction.error} />
          <ErrorNote error={resumeAction.error} />
          <div className="table-wrap">
            <table className="data">
              <thead><tr><th aria-label="Pick" /><th>Name</th><th>When</th><th>Test set</th><th>Models</th><th>Systems</th><th>Status</th></tr></thead>
              <tbody>
                {savedPage.rows.map((s) => (
                  <tr key={s.id} className={`clickable ${s.id === current ? "selected" : ""}`} onClick={() => open(s.id)}>
                    <td onClick={(e) => e.stopPropagation()}>
                      <input type="checkbox" aria-label={`Pick ${s.name ?? `the comparison from ${s.created}`}`} checked={picked.includes(s.id)} onChange={(e) => togglePick(s.id, e.target.checked)} />
                    </td>
                    <td onClick={(e) => e.stopPropagation()}>
                      {renaming?.id === s.id ? (
                        <form className="row" onSubmit={(e) => { e.preventDefault(); saveName(); }}>
                          <input autoFocus value={renaming.name} maxLength={80} aria-label="Comparison name"
                            onChange={(e) => setRenaming({ id: s.id, name: e.target.value })}
                            onKeyDown={(e) => { if (e.key === "Escape") setRenaming(null); }} />
                          <button className="btn small primary" type="submit" disabled={renameAction.busy}>Save</button>
                          <button className="btn small" type="button" onClick={() => setRenaming(null)}>Cancel</button>
                        </form>
                      ) : (
                        <div className="row">
                          {s.name ? <span>{s.name}</span> : <span className="muted">Untitled</span>}
                          <button type="button" className="icon-button" disabled={s.status === "running"}
                            title={s.status === "running" ? "Rename it once it finishes" : "Rename"}
                            aria-label={`Rename ${s.name ?? `the comparison from ${s.created}`}`}
                            onClick={() => { renameAction.setError(null); setRenaming({ id: s.id, name: s.name ?? "" }); }}>
                            <PencilSimple size={16} aria-hidden />
                          </button>
                        </div>
                      )}
                    </td>
                    <td className="nowrap"><button className="link" onClick={() => open(s.id)}>{s.created}</button></td>
                    <td>{s.test_set.name} ({s.test_set.messages})</td>
                    <td className="mono">{s.config.models.join(", ")}</td>
                    <td>{s.config.systems.join(", ")}</td>
                    <td onClick={(e) => e.stopPropagation()}>
                      <div className="row">
                        <span>{s.status}{s.runs < s.total && s.status !== "running" ? ` (${s.runs} of ${s.total})` : ""}</span>
                        {s.runs < s.total && s.status !== "running" && (
                          <button className="btn small" disabled={!!jobId || resumeAction.busy}
                            title={jobId ? "Wait for the running comparison to finish" : `Run the ${s.total - s.runs} runs it is missing`}
                            onClick={() => resume(s.id)}>Continue</button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pager {...savedPage} label="Saved comparisons pages" />
          {pickedInOrder.length > 0 && savedPage.pages > 1 && (
            <span className="tiny">Ticks are kept when you change page, so you can pick comparisons from different pages.</span>
          )}
        </div>
      )}
      {ready && <ComparisonView doc={doc!} />}
    </div>
  );
}
