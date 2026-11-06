import { ChartBar, Desktop, HardDrives, Icon, MagnifyingGlass, Moon, SlidersHorizontal, Sun } from "@phosphor-icons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import { get, Models, post, Status } from "./api";
import { usePoll } from "./components/ui";
import ClusterPage from "./pages/Cluster";
import EvaluatePage from "./pages/Evaluate";
import FinetunePage from "./pages/Finetune";
import InvestigatePage from "./pages/Investigate";

const PAGES = ["Investigate", "Cluster", "Fine-tune", "Evaluate"] as const;
type Page = (typeof PAGES)[number];

const PAGE_INFO: Record<Page, { icon: Icon; description: string }> = {
  Investigate: { icon: MagnifyingGlass, description: "Paste a suspicious message. The agent checks it with its tools and shows the evidence for its verdict." },
  Cluster: { icon: HardDrives, description: "Set up SMU's GPU cluster and serve models. Pick which model to use in the header." },
  "Fine-tune": { icon: SlidersHorizontal, description: "Train a LoRA adapter on the cluster and watch it learn. Jobs keep running if you close this page." },
  Evaluate: { icon: ChartBar, description: "Judge a fine-tuned model. Training charts are on the Fine-tune page." },
};

const pageFromHash = (): Page => PAGES.find((p) => `#${p.toLowerCase()}` === window.location.hash) ?? "Investigate";

const SERVER_LABEL: Record<string, { text: string; dot: string }> = {
  no_cluster: { text: "Using .env LLM", dot: "" },
  stopped: { text: "Server stopped", dot: "" },
  queued: { text: "Server queued", dot: "warning" },
  loading: { text: "Server loading model", dot: "warning" },
  ready: { text: "Server ready", dot: "good" },
  error: { text: "Server check failed", dot: "critical" },
};

type Theme = "system" | "light" | "dark";
const THEMES: { value: Theme; label: string; icon: Icon }[] = [
  { value: "system", label: "Match system theme", icon: Desktop },
  { value: "light", label: "Light theme", icon: Sun },
  { value: "dark", label: "Dark theme", icon: Moon },
];

function savedTheme(): Theme {
  try {
    const value = localStorage.getItem("scamlens-theme");
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

/** System follows the OS. Light and dark set data-theme, which the stylesheet's tokens follow. */
function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(savedTheme);
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") delete root.dataset.theme;
    else root.dataset.theme = theme;
    try {
      if (theme === "system") localStorage.removeItem("scamlens-theme");
      else localStorage.setItem("scamlens-theme", theme);
    } catch {
      /* the choice still applies for this visit */
    }
  }, [theme]);
  return [theme, setTheme];
}

function PageHead({ page }: { page: Page }) {
  return (
    <div className="page-head">
      <h1 id={`page-${page.toLowerCase()}`} tabIndex={-1}>{page}</h1>
      <p className="page-desc">{PAGE_INFO[page].description}</p>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [status, setStatus] = useState<Status | null>(null);
  const [models, setModels] = useState<Models | null>(null);
  const [offline, setOffline] = useState(false);
  const [theme, setTheme] = useTheme();
  const moved = useRef(false);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  // After choosing a page, move focus to its heading, so keyboard and screen reader users start there.
  useEffect(() => {
    if (moved.current) document.getElementById(`page-${page.toLowerCase()}`)?.focus();
    moved.current = true;
  }, [page]);

  const refresh = useCallback(async () => {
    try {
      const [s, m] = await Promise.all([get<Status>("/api/status"), get<Models>("/api/models")]);
      setStatus(s);
      setModels(m);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);
  usePoll(refresh, 15000);

  const selectModel = async (model: string) => {
    setModels((m) => (m ? { ...m, selected: model } : m));
    await post("/api/models/selected", { model }, "PUT");
  };

  const server = status ? SERVER_LABEL[status.server.state] ?? SERVER_LABEL.stopped : null;
  const fineTuned = new Set(models?.models.filter((m) => m.parent).map((m) => m.id));

  return (
    <>
      <a className="skip-link" href="#main">Skip to content</a>
      <header className="app-header">
        <div className="app-header-row">
          <span className="brand"><MagnifyingGlass className="icon" size={22} weight="bold" aria-hidden />ScamLens</span>
          <nav className="nav" aria-label="Pages">
            {PAGES.map((p) => {
              const PageIcon = PAGE_INFO[p].icon;
              return (
                <button
                  key={p} aria-current={p === page ? "page" : undefined}
                  onClick={() => { window.location.hash = p.toLowerCase(); setPage(p); }}
                >
                  <PageIcon className="icon" size={18} weight={p === page ? "fill" : "regular"} aria-hidden />
                  {p}
                </button>
              );
            })}
          </nav>
          <div className="status-row">
            {offline && <span className="status-item"><span className="dot critical" />App server not responding</span>}
            {status && (
              <span className="status-item" title="Cluster connection">
                <span className={`dot ${status.cluster.connected ? "good" : status.cluster.dropped ? "critical" : ""}`} />
                {status.cluster.connected ? `${status.cluster.user}@${status.cluster.host}` : status.cluster.dropped ? "Cluster connection dropped" : "Cluster not connected"}
              </span>
            )}
            {server && (
              <span className="status-item" title="LLM server">
                <span className={`dot ${server.dot}`} />{server.text}
              </span>
            )}
            {models && (
              <label className="status-item">
                <span className={`dot ${models.reachable ? "good" : "critical"}`} title={models.reachable ? "LLM server reachable" : "LLM server not reachable"} />
                Model
                <select value={models.selected ?? ""} onChange={(e) => selectModel(e.target.value)}>
                  {models.models.map((m) => (
                    <option key={m.id} value={m.id}>{m.id}{fineTuned.has(m.id) ? " (fine-tuned)" : ""}</option>
                  ))}
                </select>
              </label>
            )}
            <div className="theme-switch" role="group" aria-label="Theme">
              {THEMES.map(({ value, label, icon: ThemeIcon }) => (
                <button key={value} type="button" aria-label={label} title={label} aria-pressed={theme === value} onClick={() => setTheme(value)}>
                  <ThemeIcon size={16} aria-hidden />
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        {/* Pages stay mounted, so a running investigation or a half-filled form survives switching page. */}
        <section hidden={page !== "Investigate"}><PageHead page="Investigate" /><InvestigatePage models={models} /></section>
        <section hidden={page !== "Cluster"}><PageHead page="Cluster" /><ClusterPage active={page === "Cluster"} status={status} models={models} refresh={refresh} /></section>
        <section hidden={page !== "Fine-tune"}><PageHead page="Fine-tune" /><FinetunePage active={page === "Fine-tune"} status={status} /></section>
        <section hidden={page !== "Evaluate"}><PageHead page="Evaluate" /><EvaluatePage active={page === "Evaluate"} status={status} models={models} /></section>
      </main>
    </>
  );
}
