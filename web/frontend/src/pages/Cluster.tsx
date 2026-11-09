import { CheckCircle, XCircle } from "@phosphor-icons/react";
import { useEffect, useRef, useState } from "react";
import { ApiError, get, Models, post, ServerState, Status } from "../api";
import { ErrorNote, Log, Note, Segmented, useAction, usePoll } from "../components/ui";

interface Defaults { host: string; user: string; key_path: string; model: string; gpus: string[]; local_port: number }
interface ServerInfo extends ServerState { adapters: Record<string, { base_model?: string }>; local_port: number }
interface CachedModel { id: string; size_bytes: number; serving: boolean; adapters: string[] }

function formatBytes(bytes: number) {
  const gb = bytes / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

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

interface SetupInfo { state: string; log: string; gated?: boolean; gated_model?: string | null }

function Setup({ active, defaults, onFinished }: { active: boolean; defaults: Defaults | null; onFinished: () => void }) {
  const [info, setInfo] = useState<SetupInfo | null>(null);
  const [model, setModel] = useState("");
  const [hfToken, setHfToken] = useState("");
  const { busy, error, setError, run } = useAction();
  const previous = useRef<string | undefined>(undefined);
  const load = () => get<SetupInfo>("/api/cluster/setup").then((s) => {
    if (previous.current === "running" && s.state !== "running") onFinished();
    previous.current = s.state;
    setInfo(s);
  }).catch((e) => setError(e.message));
  usePoll(load, 5000, active);
  useEffect(() => { if (defaults) setModel(defaults.model); }, [defaults]);

  const start = () => run(async () => {
    await post("/api/cluster/setup", { model: model.trim(), ...(hfToken.trim() ? { hf_token: hfToken.trim() } : {}) });
    setHfToken("");
    await load();
  });
  const state = info?.state;
  return (
    <div className="card stack-sm">
      <h2>1. Set up</h2>
      {state === "ready" && <Note kind="good">The cluster is set up.</Note>}
      {state === "running" && <Note>Setup is running on the login node. It can take 20 minutes or more, and it keeps going if you close this page.</Note>}
      {state === "failed" && !info?.gated && <Note kind="critical">Setup stopped before finishing. The log below shows why.</Note>}
      {state === "failed" && info?.gated && (
        <Note kind="critical">
          {info.gated_model ? <strong>{info.gated_model}</strong> : "The model"} is a gated model. Log in to Hugging Face and accept its license
          {info.gated_model
            ? <> at <a href={`https://huggingface.co/${info.gated_model}`} target="_blank" rel="noreferrer noopener">huggingface.co/{info.gated_model}</a></>
            : " on its Hugging Face page"},
          then paste a token from <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer noopener">huggingface.co/settings/tokens</a> (Read
          access) below and run setup again.
        </Note>
      )}
      {state === "not_started" && (
        <p className="small muted">
          This installs vLLM and the training packages into <code>~/venvs</code>, downloads the base model and creates the API key. It only needs to run once, and needs several GB of disk space.
        </p>
      )}
      <label className="field">Base model to download<input value={model} onChange={(e) => setModel(e.target.value)} /></label>
      <label className="field">
        Hugging Face token (optional)
        <input type="password" autoComplete="off" spellCheck={false} placeholder="hf_..." value={hfToken} onChange={(e) => setHfToken(e.target.value)} />
        <span className="tiny">Only needed for gated models such as Llama. Saved on the cluster as ~/scratch/hf/token. Leave it empty to keep the one already there.</span>
      </label>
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
      <label className="field">Base model<input value={model} onChange={(e) => setModel(e.target.value)} />
        <span className="tiny">The tool-call parser and other vLLM settings follow the model family. Qwen3 runs with thinking off.</span>
      </label>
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
          <Note kind="good">
            Serving {info.model ? <code>{info.model}</code> : "the model"} on <code>{info.node}</code>
            {info.tool_parser && <> with the <code>{info.tool_parser}</code> tool parser{info.thinking_off ? ", thinking off" : ""}</>}. Choose the model in the header.
          </Note>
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

function DownloadedModels({ active, version }: { active: boolean; version: number }) {
  const [models, setModels] = useState<CachedModel[] | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleted, setDeleted] = useState<{ model: string; freed: number } | null>(null);
  const { busy, error, run } = useAction();
  const load = () => run(async () => setModels(await get<CachedModel[]>("/api/cluster/models")));
  useEffect(() => { if (active) load(); }, [active, version]);

  const remove = (id: string) => run(async () => {
    const out = await post<{ deleted: string; freed_bytes: number }>("/api/cluster/models/delete", { model: id });
    setConfirming(null);
    setDeleted({ model: out.deleted, freed: out.freed_bytes });
    setModels(await get<CachedModel[]>("/api/cluster/models"));
  });
  const total = (models ?? []).reduce((sum, m) => sum + m.size_bytes, 0);

  return (
    <div className="card stack-sm">
      <div className="row spread">
        <h2>Downloaded models</h2>
        <button className="btn small" disabled={busy} onClick={load}>{busy && !confirming ? "Checking..." : "Refresh"}</button>
      </div>
      {deleted && <Note kind="good">Deleted <code>{deleted.model}</code> and freed {formatBytes(deleted.freed)}.</Note>}
      <ErrorNote error={error} />
      {models === null && !error && <p className="small muted">Loading...</p>}
      {models?.length === 0 && <Note>No models are downloaded yet. Run setup to download one.</Note>}
      {!!models?.length && (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr><th>Model</th><th className="num">Size</th><th>Fine-tuned on it</th><th></th></tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.id}>
                  <td><code>{m.id}</code> {m.serving && <span className="badge good">serving</span>}</td>
                  <td className="num">{formatBytes(m.size_bytes)}</td>
                  <td>{m.adapters.length ? m.adapters.join(", ") : <span className="muted">None</span>}</td>
                  <td>
                    {confirming !== m.id && (
                      <button className="btn small danger" disabled={busy || m.serving} title={m.serving ? "Stop the server before deleting this model." : undefined}
                        onClick={() => { setConfirming(m.id); setDeleted(null); }}>Delete</button>
                    )}
                    {confirming === m.id && (
                      <div className="stack-sm">
                        <span className="small">Delete {formatBytes(m.size_bytes)} from the cluster? Using it again means downloading it again.</span>
                        {m.adapters.length > 0 && (
                          <Note kind="warning">{m.adapters.join(", ")} {m.adapters.length === 1 ? "was" : "were"} trained on this model and can't be served until it is downloaded again. The fine-tuned files are kept.</Note>
                        )}
                        <div className="row">
                          <button className="btn small danger" disabled={busy} onClick={() => remove(m.id)}>{busy ? "Deleting..." : "Yes, delete"}</button>
                          <button className="btn small" disabled={busy} onClick={() => setConfirming(null)}>Cancel</button>
                        </div>
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
            {models.length > 1 && (
              <tfoot><tr><td className="small muted">Total</td><td className="num small">{formatBytes(total)}</td><td colSpan={2}></td></tr></tfoot>
            )}
          </table>
        </div>
      )}
    </div>
  );
}

export default function ClusterPage({ active, status, models, refresh }: { active: boolean; status: Status | null; models: Models | null; refresh: () => Promise<void> }) {
  const [defaults, setDefaults] = useState<Defaults | null>(null);
  useEffect(() => { get<Defaults>("/api/cluster/defaults").then(setDefaults).catch(() => {}); }, []);
  const { run, error } = useAction();
  const [modelsVersion, setModelsVersion] = useState(0);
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
            <Setup active={active} defaults={defaults} onFinished={() => setModelsVersion((v) => v + 1)} />
            <Server active={active} defaults={defaults} models={models} refresh={refresh} />
          </div>
          <DownloadedModels active={active} version={modelsVersion} />
        </>
      )}
    </div>
  );
}
