import { Brain, Eye, Question, ShieldCheck, ShieldStar, ShieldWarning, Wrench } from "@phosphor-icons/react";
import { Fragment, ReactNode } from "react";
import { JobEvent } from "../api";
import { Note } from "./ui";

export const RISK = {
  likely_scam: { Icon: ShieldWarning, label: "Likely scam", kind: "critical" },
  unsure: { Icon: Question, label: "Unsure", kind: "warning" },
  likely_genuine: { Icon: ShieldCheck, label: "Likely genuine", kind: "good" },
} as const;

const TOOL_RISK: Record<string, { label: string; kind: string }> = {
  high: { label: "high risk", kind: "critical" },
  medium: { label: "medium risk", kind: "warning" },
  low: { label: "low risk", kind: "good" },
  unknown: { label: "unknown", kind: "" },
};

/** Tool summaries can hold [title](url). Only web links become links; everything else stays plain text. */
function withLinks(text: string): ReactNode {
  const parts = text.split(/(\[[^\]]+\]\([^)\s]+\))/g);
  return parts.map((part, i) => {
    const match = part.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
    return match ? <a key={i} href={match[2]} target="_blank" rel="noreferrer noopener">{match[1]}</a> : <Fragment key={i}>{part}</Fragment>;
  });
}

function ToolCard({ data }: { data: any }) { // eslint-disable-line @typescript-eslint/no-explicit-any
  const failed = !data.result?.ok;
  const risk = data.summary?.risk ? TOOL_RISK[data.summary.risk] : undefined;
  return (
    <div className={`tool-card ${failed ? "failed" : data.summary?.risk ? `risk-${data.summary.risk}` : ""}`}>
      <div className="row">
        <Wrench className="icon" size={16} aria-hidden />
        {data.id && <strong>{data.id}</strong>}
        <code>{data.name}</code>
        {failed && <span className="badge">could not run</span>}
        {risk && <span className={`badge ${risk.kind}`}>{risk.label}</span>}
        {data.cached && <span className="badge accent">reused earlier result</span>}
      </div>
      {failed ? (
        <p className="small muted">{data.result?.error ?? "unknown error"}</p>
      ) : (
        <>
          {data.summary && <div className="tool-headline">{data.summary.headline}</div>}
          {data.summary?.lines?.length > 0 && (
            <ul>{data.summary.lines.map((line: string, i: number) => <li key={i}>{withLinks(line)}</li>)}</ul>
          )}
          <details>
            <summary>Raw result</summary>
            <pre className="log">{JSON.stringify(data.result, null, 2)}</pre>
          </details>
        </>
      )}
    </div>
  );
}

/** One row per trace event worth reading. */
export function Timeline({ events }: { events: JobEvent[] }) {
  return (
    <div className="timeline">
      {events.map((ev, i) => {
        const d = ev.data;
        if (ev.type === "guardrail" && d.enabled) {
          if (!d.notes?.length && !d.masked?.length) return null;
          return (
            <div className="stack-xs" key={i}>
              {d.notes?.map((n: { id: string; text: string }) => (
                <div className="event-line" key={n.id}>
                  <ShieldStar className="icon" size={16} aria-hidden />
                  <div><strong>Harness [{n.id}]</strong> {n.text}</div>
                </div>
              ))}
              {d.masked?.length > 0 && (
                <div className="event-line">
                  <ShieldStar className="icon" size={16} aria-hidden />
                  <div>Masked personal data: {d.masked.join(", ")}</div>
                </div>
              )}
            </div>
          );
        }
        if (ev.type === "llm_call" && d.role === "investigator" && d.thought) {
          return (
            <div className="thought" key={i}>
              <Brain className="icon" size={16} weight="duotone" aria-hidden />
              <div><span className="ai-label">Agent</span><div>{d.thought.trim()}</div></div>
            </div>
          );
        }
        if (ev.type === "tool_call") return <ToolCard data={d} key={i} />;
        if (ev.type === "review") {
          return (
            <div className="event-line" key={i}>
              <Eye className="icon" size={16} aria-hidden />
              <div><strong>Reviewer:</strong> {d.approved ? "approved" : `sent back: ${(d.issues ?? []).join("; ")}`}</div>
            </div>
          );
        }
        if (ev.type === "error") return <Note kind="warning" key={i}>{d.where ?? "run"}: {d.error}</Note>;
        return null;
      })}
    </div>
  );
}
