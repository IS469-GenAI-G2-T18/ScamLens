import { CheckCircle, Info, Warning, WarningOctagon } from "@phosphor-icons/react";
import { ReactNode, useEffect, useRef, useState } from "react";

const NOTE_ICON = { info: Info, warning: Warning, critical: WarningOctagon, good: CheckCircle };

export function Note({ kind = "info", children }: { kind?: "info" | "warning" | "critical" | "good"; children: ReactNode }) {
  const Icon = NOTE_ICON[kind];
  return (
    <div className={`note ${kind}`} role={kind === "critical" ? "alert" : undefined}>
      <Icon className="icon" size={18} weight="fill" aria-hidden />
      <div>{children}</div>
    </div>
  );
}

/** The agent is still working. Put it inside a live region if the change should be announced. */
export function Thinking({ label }: { label: string }) {
  return (
    <span className="thinking">
      <span className="thinking-dots" aria-hidden><i /><i /><i /></span>
      {label}
    </span>
  );
}

export function Warnings({ items }: { items?: string[] }) {
  if (!items?.length) return null;
  return (
    <div className="stack-sm">
      {items.map((w) => (
        <Note kind="warning" key={w}>
          {w}
        </Note>
      ))}
    </div>
  );
}

export function ErrorNote({ error }: { error: string | null | undefined }) {
  return error ? <Note kind="critical">{error}</Note> : null;
}

export function Log({ text, empty = "(no output yet)" }: { text: string; empty?: string }) {
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [text]);
  return (
    <pre className="log" ref={ref}>
      {text || empty}
    </pre>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T; options: readonly T[]; onChange: (v: T) => void; label: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((o) => (
        <button type="button" key={o} aria-pressed={o === value} onClick={() => onChange(o)}>
          {o}
        </button>
      ))}
    </div>
  );
}

/** Calls fn now and every ms, while enabled. The latest fn is always used. */
export function usePoll(fn: () => void | Promise<unknown>, ms: number, enabled = true) {
  const latest = useRef(fn);
  latest.current = fn;
  // When fn returns a promise, a tick is skipped while the last one is still waiting, so a slow server
  // (the cluster, over SSH) doesn't get a pile of requests for the same thing.
  const waiting = useRef(false);
  useEffect(() => {
    if (!enabled) return;
    const tick = () => {
      if (waiting.current) return;
      const result = latest.current();
      if (result instanceof Promise) {
        waiting.current = true;
        const done = () => { waiting.current = false; };
        result.then(done, done);   // not .finally(), which would report a failed request as unhandled
      }
    };
    tick();
    const id = setInterval(tick, ms);
    return () => clearInterval(id);
  }, [ms, enabled]);
}

/** Runs an async action with a busy flag and a readable error. */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async <T,>(action: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true);
    setError(null);
    try {
      return await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return undefined;
    } finally {
      setBusy(false);
    }
  };
  return { busy, error, setError, run };
}

export const percent = (v: number | null | undefined, digits = 0) => (v == null ? "n/a" : `${(v * 100).toFixed(digits)}%`);
export const fixed = (v: number | null | undefined, digits = 2) => (v == null ? "n/a" : v.toFixed(digits));

/** One page of a list. Stays on a valid page when the list shrinks. */
export function usePage<T>(items: T[], size = 10) {
  const [page, setPage] = useState(0);
  const pages = Math.max(1, Math.ceil(items.length / size));
  const current = Math.min(page, pages - 1);
  useEffect(() => { if (page !== current) setPage(current); }, [page, current]);
  return { rows: items.slice(current * size, (current + 1) * size), page: current, pages, total: items.length, size, setPage };
}

/** "11–20 of 34" with Previous and Next. Hidden when everything fits on one page. */
export function Pager({ page, pages, total, size, setPage, label }: {
  page: number; pages: number; total: number; size: number; setPage: (p: number) => void; label: string;
}) {
  if (pages <= 1) return null;
  return (
    <nav className="row spread" aria-label={label}>
      <span className="tiny">{page * size + 1}–{Math.min(total, (page + 1) * size)} of {total}</span>
      <div className="row">
        <button className="btn small" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
        <span className="tiny">Page {page + 1} of {pages}</span>
        <button className="btn small" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
      </div>
    </nav>
  );
}
