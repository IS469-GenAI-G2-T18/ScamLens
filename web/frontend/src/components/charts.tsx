import { ReactNode } from "react";
import {
  Bar, BarChart, CartesianGrid, ErrorBar, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Rate, ScamMetrics } from "../api";
import { fixed, percent } from "./ui";

/** Fixed order, never cycled. Callers keep a series on the same slot whatever else is showing. */
const SERIES = Array.from({ length: 8 }, (_, i) => `var(--series-${i + 1})`);
export const seriesColor = (index: number) => SERIES[index % SERIES.length];

export interface SeriesDef {
  key: string;
  label: string;
  color: string;
}

export function ChartCard({ title, sub, children, table }: { title: string; sub?: ReactNode; children: ReactNode; table?: ReactNode }) {
  return (
    <div className="card chart-card">
      <h3>{title}</h3>
      {sub && <div className="chart-sub">{sub}</div>}
      {children}
      {table && (
        <details className="disclosure-body">
          <summary>Show as a table</summary>
          <div className="table-wrap">{table}</div>
        </details>
      )}
    </div>
  );
}

export function Legend({ series }: { series: SeriesDef[] }) {
  if (series.length < 2) return null;
  return (
    <div className="legend">
      {series.map((s) => (
        <span key={s.key}>
          <i style={{ background: s.color }} />
          {s.label}
        </span>
      ))}
    </div>
  );
}

function Tip({ active, payload, label, format, labelPrefix, details }: {
  active?: boolean;
  payload?: { dataKey: string; name: string; value: number; color: string; payload: Record<string, unknown> }[];
  label?: string | number;
  format: (v: number) => string;
  labelPrefix?: string;
  details?: (key: string, row: Record<string, unknown>) => string | null;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tip">
      <div className="tiny">{labelPrefix}{label}</div>
      {payload.filter((p) => p.value != null).map((p) => (
        <div className="tip-row" key={p.dataKey}>
          <i style={{ background: p.color }} />
          <strong>{format(p.value)}</strong> {p.name}
          {details?.(p.dataKey, p.payload) && <span className="tiny">{details(p.dataKey, p.payload)}</span>}
        </div>
      ))}
    </div>
  );
}

const axisProps = { tickLine: false, axisLine: { stroke: "var(--grid)" } };

/** A dashed vertical line at x, such as an epoch boundary. A label is optional, and drawn above the plot. */
export interface Marker { x: number; label?: string }

/** One y-scale per chart. Measures on a different scale get their own chart. */
export function Lines({ data, x, series, height = 240, format = (v) => fixed(v, 3), xPrefix = "Step ", logScale, markers = [] }: {
  data: Record<string, unknown>[]; x: string; series: (SeriesDef & { dots?: boolean })[]; height?: number;
  format?: (v: number) => string; xPrefix?: string; logScale?: boolean; markers?: Marker[];
}) {
  const labelled = markers.some((m) => m.label);
  return (
    <>
      <Legend series={series} />
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: labelled ? 20 : 6, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey={x} type="number" domain={["dataMin", "dataMax"]} {...axisProps} allowDecimals={false} />
          <YAxis width={56} domain={["auto", "auto"]} scale={logScale ? "log" : "auto"} tickFormatter={format} tickLine={false} axisLine={false} />
          <Tooltip content={<Tip format={format} labelPrefix={xPrefix} />} cursor={{ stroke: "var(--text-3)", strokeWidth: 1 }} />
          {markers.map((m) => (
            <ReferenceLine
              key={m.x} x={m.x} stroke="var(--text-3)" strokeDasharray="4 4" strokeWidth={1} ifOverflow="discard"
              label={m.label ? { value: m.label, position: "top", fill: "var(--text-3)", fontSize: 11 } : undefined}
            />
          ))}
          {series.map((s) => (
            <Line
              key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2} connectNulls isAnimationActive={false}
              strokeLinecap="round" strokeLinejoin="round"
              dot={s.dots ? { r: 4, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 } : false}
              activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2 }}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </>
  );
}

/** Short enough for its axis on one line, always keeping the system. The tooltip still shows the full name. */
const shortLabel = (label: string) => {
  const [model, system] = label.replace(/^[^ ]*\//, "").split(" · ");
  const name = model.length > 15 ? `${model.slice(0, 14)}…` : model;
  return system ? `${name} · ${system}` : name;
};

/**
 * Grouped or stacked bars. Horizontal suits long names such as model and system pairs.
 * Give a series errors=true, and each row its [below, above] under `${key}_err` and n under `${key}_n`.
 */
export function Bars({ data, x, series, height, format = (v) => String(+v.toFixed(2)), domain, stacked, horizontal, integer }: {
  data: Record<string, unknown>[]; x: string; series: (SeriesDef & { errors?: boolean })[]; height?: number;
  format?: (v: number) => string; domain?: [number, number]; stacked?: boolean; horizontal?: boolean;
  integer?: boolean; // counts: whole-number ticks only
}) {
  const details = (key: string, row: Record<string, unknown>) => {
    const err = row[`${key}_err`] as [number, number] | undefined;
    const value = row[key] as number | undefined;
    if (!err || value == null) return null;
    return `95% ${format(value - err[0])} to ${format(value + err[1])}, n=${row[`${key}_n`]}`;
  };
  const chartHeight = height ?? (horizontal ? 36 + data.length * (stacked ? 34 : 14 + series.length * 26) : 260);
  const end: [number, number, number, number] = horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0];
  const valueAxis = { type: "number" as const, domain, tickFormatter: format, tickLine: false, axisLine: false, allowDecimals: !integer };
  const categoryAxis = { type: "category" as const, dataKey: x, ...axisProps, interval: 0 };
  return (
    <>
      <Legend series={series} />
      <ResponsiveContainer width="100%" height={chartHeight}>
        <BarChart
          data={data} layout={horizontal ? "vertical" : "horizontal"} barGap={2} barCategoryGap="20%"
          margin={{ top: 6, right: 14, bottom: 0, left: 0 }}
        >
          <CartesianGrid horizontal={!horizontal} vertical={!!horizontal} stroke="var(--grid)" />
          {horizontal ? (
            <>
              <XAxis {...valueAxis} />
              <YAxis {...categoryAxis} width={132} tickFormatter={shortLabel} />
            </>
          ) : (
            <>
              <XAxis {...categoryAxis} tickFormatter={shortLabel} />
              <YAxis {...valueAxis} width={48} />
            </>
          )}
          <Tooltip content={<Tip format={format} details={details} />} cursor={{ fill: "var(--hover)" }} />
          {series.map((s, i) => (
            <Bar
              key={s.key} dataKey={s.key} name={s.label} fill={s.color} maxBarSize={24} isAnimationActive={false}
              stackId={stacked ? "all" : undefined}
              radius={stacked && i < series.length - 1 ? 0 : end}
              stroke={stacked ? "var(--surface)" : undefined} strokeWidth={stacked ? 1 : 0}
            >
              {s.errors && (
                <ErrorBar dataKey={`${s.key}_err`} direction={horizontal ? "x" : "y"} width={5} strokeWidth={1.5} stroke="var(--text-2)" />
              )}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </>
  );
}

/** Puts a rate in a chart row: value, whisker distances and n. */
export function rateFields(key: string, rate: Rate | undefined): Record<string, unknown> {
  if (!rate || rate.value == null) return {};
  return {
    [key]: rate.value,
    [`${key}_err`]: [rate.value - (rate.low ?? rate.value), (rate.high ?? rate.value) - rate.value],
    [`${key}_n`]: Number.isInteger(rate.n) ? rate.n : rate.n.toFixed(1),
  };
}

export function Confusion({ title, confusion, columns }: { title: string; confusion: Record<string, Record<string, number>>; columns: string[] }) {
  const rows = ["scam", "genuine"];
  const peak = Math.max(1, ...rows.flatMap((r) => columns.map((c) => confusion[r]?.[c] ?? 0)));
  return (
    <div>
      <div className="matrix-title">{title}</div>
      <div className="table-wrap">
        <table className="matrix">
          <thead>
            <tr>
              <th scope="col">actual ↓ / said →</th>
              {columns.map((c) => <th scope="col" key={c}>{c.replace("likely_", "")}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r}>
                <th scope="row">{r}</th>
                {columns.map((c) => {
                  const count = confusion[r]?.[c] ?? 0;
                  return (
                    <td key={c} style={{ background: `color-mix(in srgb, var(--series-1) ${Math.round((count / peak) * 55)}%, var(--surface-2))` }}>
                      {count}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Accuracy, precision and recall with intervals, and F1 without one because it isn't a simple rate. */
export function MetricsTable({ rows }: { rows: { label: string; metrics: ScamMetrics }[] }) {
  const cell = (r: Rate) => (
    <>
      {percent(r.value)}{" "}
      {r.low != null && <span className="tiny nowrap">({percent(r.low)} to {percent(r.high)})</span>}
    </>
  );
  return (
    <table className="data">
      <thead>
        <tr>
          <th>Model</th><th className="num">n</th><th className="num">Accuracy</th><th className="num">Precision</th>
          <th className="num">Recall</th><th className="num">F1</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ label, metrics: m }) => (
          <tr key={label}>
            <td>{label}</td><td className="num">{m.n}</td><td className="num">{cell(m.accuracy)}</td>
            <td className="num">{cell(m.precision)}</td><td className="num">{cell(m.recall)}</td>
            <td className="num">{fixed(m.f1)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
