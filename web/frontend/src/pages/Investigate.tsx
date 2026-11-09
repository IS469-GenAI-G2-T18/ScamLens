import { MagnifyingGlass, Sparkle, Timer } from "@phosphor-icons/react";
import { useEffect, useRef, useState } from "react";
import { followJob, get, JobEvent, Models, post } from "../api";
import { RISK, Timeline } from "../components/Timeline";
import { ErrorNote, Note, Segmented, Thinking, useAction } from "../components/ui";

interface Example { label: string; text: string; channel: string; sender: string; headers: string }
interface Verdict {
  risk: keyof typeof RISK;
  findings: { claim: string; evidence: string[] }[];
  could_not_check: string[];
  next_steps: string[];
}
interface Result {
  verdict: Verdict; tool_calls: number; prompt_tokens: number; completion_tokens: number; latency_s: number;
  trace_path: string; model: string;
}

const CHANNELS = ["sms", "email", "chat"] as const;
const SYSTEMS = ["S4", "S3", "S2", "S1"] as const;
const calls = (n: number) => `${n} tool call${n === 1 ? "" : "s"}`;

function VerdictCard({ result, events }: { result: Result; events: JobEvent[] }) {
  const v = result.verdict;
  const style = RISK[v.risk];
  const names = Object.fromEntries(events.filter((e) => e.type === "tool_call" && e.data.id).map((e) => [e.data.id, e.data.name]));
  return (
    <div className="card verdict stack-sm">
      <span className="eyebrow">Verdict</span>
      <div className={`verdict-banner ${style.kind}`}><style.Icon className="icon" size={26} weight="fill" aria-hidden /> {style.label}</div>
      {v.findings.length > 0 && (
        <div>
          <h3>Why</h3>
          <ul>
            {v.findings.map((f, i) => (
              <li key={i}>
                {f.claim}{" "}
                {f.evidence.length > 0 && <span className="tiny">({f.evidence.map((e) => (names[e] ? `${e} ${names[e]}` : e)).join(", ")})</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {v.could_not_check.length > 0 && (
        <div><h3>Could not check</h3><ul>{v.could_not_check.map((c, i) => <li key={i}>{c}</li>)}</ul></div>
      )}
      <div><h3>What to do</h3><ul>{v.next_steps.map((s, i) => <li key={i}>{s}</li>)}</ul></div>
      <div className="verdict-note">
        <Sparkle className="icon" size={14} weight="fill" aria-hidden />
        <div className="stack-xs">
          <span>Written by the AI agent from the checks below. Read the evidence before acting on it.</span>
          <span className="mono">
            {result.model} · {calls(result.tool_calls)} · {result.prompt_tokens + result.completion_tokens} tokens · {result.latency_s}s · trace: {result.trace_path}
          </span>
        </div>
      </div>
    </div>
  );
}

export default function InvestigatePage({ models }: { models: Models | null }) {
  const [examples, setExamples] = useState<Example[]>([]);
  const [tools, setTools] = useState<{ tools: string[]; mode: string } | null>(null);
  const [text, setText] = useState("");
  const [channel, setChannel] = useState<(typeof CHANNELS)[number]>("sms");
  const [sender, setSender] = useState("");
  const [headers, setHeaders] = useState("");
  const [system, setSystem] = useState<(typeof SYSTEMS)[number]>("S4");
  const [reviewer, setReviewer] = useState(true);
  const [guardrails, setGuardrails] = useState(true);
  const [disabled, setDisabled] = useState<string[]>([]);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [running, setRunning] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [seconds, setSeconds] = useState(0);
  const startedAt = useRef(0);
  const stop = useRef<() => void>(() => {});
  const { error, run } = useAction();

  const follow = (jobId: string) => {
    stop.current();
    setEvents([]);
    setResult(null);
    setFailure(null);
    setRunning(true);
    startedAt.current = Date.now();
    stop.current = followJob(jobId, (ev) => {
      if (ev.type === "end") {
        setRunning(false);
        if (ev.data.status === "done") {
          setResult(ev.data.result);
          setSeconds(ev.data.result.latency_s);
        } else {
          setFailure(ev.data.error ?? "The investigation stopped.");
        }
        return;
      }
      // After a reload the old events arrive at once, so the clock restarts from the run's own time.
      if (ev.t != null) startedAt.current = Date.now() - ev.t * 1000;
      setEvents((all) => [...all, ev]);
    });
  };

  useEffect(() => {
    get<Example[]>("/api/examples").then(setExamples).catch(() => {});
    get<{ tools: string[]; mode: string }>("/api/tools").then(setTools).catch(() => {});
    // Pick up the latest run, so a browser reload doesn't lose it.
    get<{ id: string }[]>("/api/jobs?kind=investigate").then((jobs) => {
      if (jobs.length) follow(jobs[jobs.length - 1].id);
    }).catch(() => {});
    return () => stop.current();
  }, []);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setSeconds((Date.now() - startedAt.current) / 1000), 100);
    return () => clearInterval(id);
  }, [running]);

  const chooseSystem = (s: (typeof SYSTEMS)[number]) => {
    setSystem(s);
    setReviewer(s === "S4");
    setGuardrails(s === "S4");
  };

  const loadExample = (label: string) => {
    const e = examples.find((x) => x.label === label);
    if (!e) return;
    setText(e.text);
    setChannel(e.channel as (typeof CHANNELS)[number]);
    setSender(e.sender);
    setHeaders(e.headers);
  };

  const start = () => run(async () => {
    const job = await post<{ id: string }>("/api/investigate", {
      text, channel, sender: sender || null, headers: channel === "email" ? headers || null : null, system,
      use_reviewer: reviewer, use_guardrails: guardrails, disabled_tools: disabled, model: models?.selected ?? null,
    });
    setSeconds(0);
    follow(job.id);
  });

  const checks = events.filter((e) => e.type === "tool_call");
  const statusLine = running
    ? events.some((e) => e.type === "review") ? "Reviewer is checking the draft..."
    : checks.length ? `Investigating... ${checks.length} check${checks.length === 1 ? "" : "s"} done, last: ${checks[checks.length - 1].data.name}`
    : "Investigating..."
    : result ? `How the agent investigated (${calls(result.tool_calls)})` : "Investigation failed";

  return (
    <div className="cols">
      <div className="card stack compose">
        <h2>Message to check</h2>
        <label className="field">
          Load an example
          <select value="" onChange={(e) => loadExample(e.target.value)}>
            <option value="">Choose...</option>
            {(["Scam", "Genuine"] as const).map((kind) => (
              <optgroup key={kind} label={kind === "Scam" ? "Scams" : "Genuine look-alikes"}>
                {examples.filter((e) => e.label.startsWith(`${kind}: `)).map((e) => (
                  <option key={e.label} value={e.label}>{e.label.slice(kind.length + 2)}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <label className="field">
          Paste the suspicious message
          <textarea rows={6} value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        <div className="grid-2">
          <label className="field">
            Channel
            <select value={channel} onChange={(e) => setChannel(e.target.value as typeof channel)}>
              {CHANNELS.map((c) => <option key={c}>{c}</option>)}
            </select>
          </label>
          <label className="field">
            Sender (optional)
            <input value={sender} onChange={(e) => setSender(e.target.value)} />
          </label>
        </div>
        {channel === "email" && (
          <label className="field">
            Email headers (optional)
            <textarea rows={3} value={headers} onChange={(e) => setHeaders(e.target.value)} />
          </label>
        )}
        <div className="stack-sm">
          <div className="row spread">
            <span className="small muted">System</span>
            <Segmented label="System" value={system} options={SYSTEMS} onChange={chooseSystem} />
          </div>
          <p className="tiny">S4 = full agent + reviewer. S3 = bare agent. S2 = sequential pipeline. S1 = zero-shot LLM.</p>
          <div className="row">
            <label className="check"><input type="checkbox" checked={reviewer} onChange={(e) => setReviewer(e.target.checked)} /> Reviewer</label>
            <label className="check"><input type="checkbox" checked={guardrails} onChange={(e) => setGuardrails(e.target.checked)} /> Guardrails</label>
          </div>
        </div>
        <details>
          <summary>Disable tools (ablation){disabled.length ? `: ${disabled.length} off` : ""}</summary>
          <div className="stack-sm disclosure-body">
            {tools?.tools.length === 0 && <Note kind="warning">Could not start the tool server, so the tool list is empty.</Note>}
            {tools?.tools.map((t) => (
              <label className="check" key={t}>
                <input
                  type="checkbox" checked={disabled.includes(t)}
                  onChange={(e) => setDisabled((d) => (e.target.checked ? [...d, t] : d.filter((x) => x !== t)))}
                />
                <code>{t}</code>
              </label>
            ))}
          </div>
        </details>
        <ErrorNote error={error} />
        {models && !models.reachable && <Note kind="warning">Could not reach the LLM server at {models.base_url}.</Note>}
        {models?.models.find((m) => m.id === models.selected)?.parent && (
          <p className="tiny">Fine-tuned model selected. For the S1 to S4 comparison, every system must use the same model.</p>
        )}
        <div className="row spread">
          <button className="btn primary" disabled={!text.trim() || running} onClick={start}>
            <MagnifyingGlass className="icon" size={18} weight="bold" aria-hidden />
            {running ? "Investigating..." : "Investigate"}
          </button>
          <span className="tiny mono">
            {models?.selected} · tools: {tools?.mode ?? "..."}
          </span>
        </div>
      </div>

      <div className="stack">
        {failure && <Note kind="critical">{failure}</Note>}
        {result && <VerdictCard result={result} events={events} />}
        {(running || events.length > 0 || failure) ? (
          <div className="card stack-sm">
            <div className="row spread">
              <h3 aria-live="polite">{running ? <Thinking label={statusLine} /> : statusLine}</h3>
              <span className={`timer ${running ? "" : "done"}`}>
                <Timer className="icon" size={16} aria-hidden />{seconds.toFixed(1)}s
              </span>
            </div>
            <Timeline events={events} />
          </div>
        ) : (
          <div className="card empty-state">
            <Sparkle className="icon" size={28} weight="duotone" aria-hidden />
            <h2>No investigation yet</h2>
          </div>
        )}
      </div>
    </div>
  );
}
