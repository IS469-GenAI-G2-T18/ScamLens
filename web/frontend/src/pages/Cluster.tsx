import { CheckCircle, XCircle } from "@phosphor-icons/react";
import { useEffect, useState } from "react";
import { ApiError, get, Models, post, ServerState, Status } from "../api";
import { ErrorNote, Log, Note, Segmented, useAction, usePoll } from "../components/ui";

interface Defaults { host: string; user: string; key_path: string; model: string; gpus: string[]; local_port: number }
interface ServerInfo extends ServerState { adapters: Record<string, { base_model?: string }>; local_port: number }

function Login({ defaults, dropped, refresh }: { defaults: Defaults | null; dropped: boolean; refresh: () => Promise<void> }) {
  const [host, setHost] = useState("");
  const [user, setUser] = useState("");
  const [method, setMethod] = useState<"SSH key" | "Password">("SSH key");
  const [keyPath, setKeyPath] = useState("");
  const [secret, setSecret] = useState("");
  const [fingerprint, setFingerprint] = useState<string | null>(null);
  const { busy, error, run } = useAction();

  useEffect(() => {
    if (defaults) {
      setHost(defaults.host);
      setUser(defaults.user);
      setKeyPath(defaults.key_path);
    }
  }, [defaults]);

  const connect = (trusted: string | null) => run(async () => {
    try {
      await post("/api/cluster/login", {
        host, user, trusted_fingerprint: trusted,
        password: method === "Password" ? secret : null,
        key_path: method === "SSH key" ? keyPath : null,
        passphrase: method === "SSH key" ? secret : null,
      });
      setSecret(""); // not kept once it has been used
      setFingerprint(null);
      await refresh();
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && e.data.fingerprint) {
        setFingerprint(String(e.data.fingerprint)); // the secret stays only until this is answered
        return;
      }
      setFingerprint(null);
      throw e;
    }
  });

  return (
    <form className="card stack card-narrow" onSubmit={(e) => { e.preventDefault(); connect(fingerprint); }}>
      <h2>Connect</h2>
      {dropped && <Note kind="warning">The connection to the cluster dropped. Jobs keep running there; log in again to see them.</Note>}
      <div className="grid-2">
        <label className="field">Login node address<input value={host} onChange={(e) => setHost(e.target.value)} autoComplete="off" /></label>
        <label className="field">Username<input value={user} onChange={(e) => setUser(e.target.value)} autoComplete="username" /></label>
      </div>
      <div className="row">
        <span className="small muted">Log in with</span>
        <Segmented label="Login method" value={method} options={["SSH key", "Password"] as const} onChange={setMethod} />
      </div>
      {method === "SSH key" && (
        <label className="field">Key file<input value={keyPath} onChange={(e) => setKeyPath(e.target.value)} /></label>
      )}
      <label className="field">
        {method === "Password" ? "Password" : "Key passphrase (if it has one)"}
        <input type="password" value={secret} onChange={(e) => setSecret(e.target.value)} autoComplete="off" />
        <span className="tiny">Only used to log in. It is not saved.</span>
      </label>
      <ErrorNote error={error} />
      {fingerprint && (
        <Note kind="warning">
          First connection to this host. Its key fingerprint is <code>{fingerprint}</code>. Trust it only if it matches what your cluster admin publishes.
        </Note>
      )}
      <div className="row">
        <button className="btn primary" disabled={busy || !host.trim() || !user.trim()} type="submit">
          {busy ? "Connecting..." : fingerprint ? "Trust this host and connect" : "Connect"}
        </button>
        {fingerprint && <button className="btn" type="button" onClick={() => { setFingerprint(null); setSecret(""); }}>Cancel</button>}
      </div>
    </form>
  );
}

function Setup({ active, defaults }: { active: boolean; defaults: Defaults | null }) {
  const [info, setInfo] = useState<{ state: string; log: string } | null>(null);
  const [model, setModel] = useState("");
  const { busy, error, setError, run } = useAction();
  const load = () => get<{ state: string; log: string }>("/api/cluster/setup").then(setInfo).catch((e) => setError(e.message));
  usePoll(load, 5000, active);
  useEffect(() => { if (defaults) setModel(defaults.model); }, [defaults]);

  const start = () => run(async () => {
    await post("/api/cluster/setup", { model: model.trim() });
    await load();
  });
  const state = info?.state;
  return (
    <div className="card stack-sm">
      <h2>1. Set up</h2>
      {state === "ready" && <Note kind="good">The cluster is set up.</Note>}
      {state === "running" && <Note>Setup is running on the login node. It can take 20 minutes or more, and it keeps going if you close this page.</Note>}
      {state === "failed" && <Note kind="critical">Setup stopped before finishing. The log below shows why.</Note>}
      {state === "not_started" && (
        <p className="small muted">
          This installs vLLM and the training packages into <code>~/venvs</code>, downloads the base model and creates the API key. It only needs to run once, and needs several GB of disk space.
        </p>
      )}
      <label className="field">Base model to download<input value={model} onChange={(e) => setModel(e.target.value)} /></label>
      <ErrorNote error={error} />
      <div>
        <button className="btn" disabled={busy || state === "running" || !model.trim()} onClick={start}>
          {state === "ready" || state === "failed" ? "Run setup again" : "Run setup"}
        </button>
      </div>
      {state && state !== "not_started" && <Log text={info!.log} />}
    </div>
  );
}

function Server({ active, defaults, models, refresh }: { active: boolean; defaults: Defaults | null; models: Models | null; refresh: () => Promise<void> }) {
  const [info, setInfo] = useState<ServerInfo | null>(null);
  const [log, setLog] = useState("");
  const [model, setModel] = useState("");
  const [chosen, setChosen] = useState<string[]>([]);
  const [hours, setHours] = useState(8);
  const [gpu, setGpu] = useState("a40");
  const [port, setPort] = useState(8000);
  const [tests, setTests] = useState<Record<string, { passed: boolean; ran: boolean; detail: string }>>({});
  const { busy, error, setError, run } = useAction();

  const load = () => get<ServerInfo>("/api/cluster/server").then((s) => {
    setInfo(s);
    if (s.state !== "stopped") get<{ log: string }>("/api/cluster/server/log").then((l) => setLog(l.log)).catch(() => {});
  }).catch((e) => setError(e.message));
  usePoll(load, 8000, active);
  useEffect(() => {
    if (defaults) {
      setModel(defaults.model);
      setGpu(defaults.gpus[0]);
      setPort(defaults.local_port);
    }
  }, [defaults]);

  const usable = Object.entries(info?.adapters ?? {}).filter(([, m]) => !m.base_model || m.base_model === model.trim()).map(([n]) => n);
  const jobExists = info && !["stopped", "no_cluster", "error"].includes(info.state);

  const start = () => run(async () => {
    await post("/api/cluster/server/start", { model: model.trim(), adapters: chosen, hours, gpu, local_port: port });
    await Promise.all([load(), refresh()]);
  });
  const stop = () => run(async () => {
    await post("/api/cluster/server/stop");
    await Promise.all([load(), refresh()]);
  });
  const test = (id: string) => run(async () => {
    const out = await post<{ passed: boolean; ran: boolean; detail: string }>("/api/cluster/test-tools", { model: id });
    setTests((t) => ({ ...t, [id]: out }));
  });

  return (
    <div className="card stack-sm">
      <h2>2. Serve</h2>
      <label className="field">Base model<input value={model} onChange={(e) => setModel(e.target.value)} /></label>
      <div className="stack-sm">
        <span className="small muted">Fine-tuned models to serve next to it</span>
        {usable.length === 0 && <span className="tiny">None finished yet for this base model.</span>}
        {usable.map((name) => (
          <label className="check" key={name}>
            <input type="checkbox" checked={chosen.includes(name)} onChange={(e) => setChosen((c) => (e.target.checked ? [...c, name] : c.filter((x) => x !== name)))} />
            {name}
          </label>
        ))}
      </div>
      <div className="grid-3">
        <label className="field">Time limit (hours)<input type="number" min={1} max={24} value={hours} onChange={(e) => setHours(Number(e.target.value))} /></label>
        <label className="field">GPU
          <select value={gpu} onChange={(e) => setGpu(e.target.value)}>{defaults?.gpus.map((g) => <option key={g}>{g}</option>)}</select>
        </label>
        <label className="field">Local port<input type="number" min={1024} max={65535} value={port} onChange={(e) => setPort(Number(e.target.value))} /></label>
      </div>
      <ErrorNote error={error} />
      <div className="row">
        <button className="btn primary" disabled={busy || !model.trim()} onClick={start}>{jobExists ? "Restart server with this list" : "Start server"}</button>
        {jobExists && <button className="btn danger" disabled={busy} onClick={stop}>Stop server</button>}
      </div>
      {info?.state === "stopped" && <Note>The LLM server is not running.</Note>}
      {info?.state === "error" && <Note kind="critical">{info.error}</Note>}
      {info?.state === "queued" && <Note>Job {info.job_id} is {info.reason ? `waiting (${info.reason})` : "queued"}. Waiting for a GPU.</Note>}
      {info?.state === "loading" && <Note>Job {info.job_id} is running on <code>{info.node}</code>. The model takes a few minutes to load.</Note>}
      {info?.state === "ready" && (
        <>
          <Note kind="good">Serving on <code>{info.node}</code>. Choose the model in the header.</Note>
          <div className="table-wrap">
            <table className="data">
              <tbody>
                {(info.models ?? models?.models ?? []).map((m) => (
                  <tr key={m.id}>
                    <td><code>{m.id}</code> <span className={`badge ${m.parent ? "accent" : ""}`}>{m.parent ? "fine-tuned" : "base"}</span></td>
                    <td>
                      <button className="btn small" disabled={busy} onClick={() => test(m.id)}>Test tool calling</button>
                      {tests[m.id] && (
                        <div className={`small test-result ${tests[m.id].passed ? "good" : "critical"}`}>
                          {tests[m.id].passed
                            ? <CheckCircle className="icon" size={16} weight="fill" aria-hidden />
                            : <XCircle className="icon" size={16} weight="fill" aria-hidden />}
                          <span>
                            {tests[m.id].passed ? "Called a tool: " : tests[m.id].ran ? "No tool call. It replied: " : ""}
                            <span className="mono">{tests[m.id].detail}</span>
                          </span>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {jobExists && <details><summary>Server log</summary><Log text={log} /></details>}
    </div>
  );
}

export default function ClusterPage({ active, status, models, refresh }: { active: boolean; status: Status | null; models: Models | null; refresh: () => Promise<void> }) {
  const [defaults, setDefaults] = useState<Defaults | null>(null);
  useEffect(() => { get<Defaults>("/api/cluster/defaults").then(setDefaults).catch(() => {}); }, []);
  const { run, error } = useAction();
  const connected = status?.cluster.connected;

  return (
    <div className="stack">
      {!connected && <Login defaults={defaults} dropped={!!status?.cluster.dropped} refresh={refresh} />}
      {connected && (
        <>
          <div className="row spread">
            <span>Connected to <code>{status!.cluster.user}@{status!.cluster.host}</code></span>
            <button className="btn small" onClick={() => run(async () => { await post("/api/cluster/logout"); await refresh(); })}>Disconnect</button>
          </div>
          <ErrorNote error={error} />
          <div className="grid-2">
            <Setup active={active} defaults={defaults} />
            <Server active={active} defaults={defaults} models={models} refresh={refresh} />
          </div>
        </>
      )}
    </div>
  );
}
