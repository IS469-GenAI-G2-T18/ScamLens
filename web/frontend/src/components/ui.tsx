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
export function usePoll(fn: () => void, ms: number, enabled = true) {
  const latest = useRef(fn);
  latest.current = fn;
  useEffect(() => {
    if (!enabled) return;
    latest.current();
    const id = setInterval(() => latest.current(), ms);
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
