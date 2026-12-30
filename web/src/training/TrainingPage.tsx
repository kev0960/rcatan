import { useEffect, useMemo, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import {
  getTrainingRun,
  listTrainingRuns,
  type MetricsTable,
  type RunConfig,
  type TrainingRun,
  type TrainingRunSummary,
} from "../api";

// Categorical palette (fixed order; color follows the entity, never its rank).
const SERIES_COLORS = [
  "#2a78d6",
  "#eb6834",
  "#1baf7a",
  "#eda100",
  "#e87ba4",
  "#008300",
  "#6250d6",
  "#e34948",
];

interface SeriesSpec {
  key: string;
  label: string;
  color: string;
}

interface ChartSpec {
  id: string;
  title: string;
  series: SeriesSpec[];
  percent?: boolean;
  yDomain?: [number | "auto", number | "auto"];
}

// ---------- formatting ----------

function formatTimestamp(ts: string): string {
  // "20261101-125508" -> "2026-11-01 12:55:08"
  const m = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$/.exec(ts);
  if (!m) return ts;
  return `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}`;
}

function formatValue(v: number, percent?: boolean): string {
  if (percent) return `${(v * 100).toFixed(1)}%`;
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(2);
}

/**
 * Settings tag from a run's config.json, in the style of the old log-name
 * tags: always network and advantage, other settings only when they differ
 * from the training defaults, e.g. "graph-gae0.95-b128-p2c1-lrlinear".
 */
function configTag(c: RunConfig): string {
  const parts: string[] = [];
  if (c.network) parts.push(c.network);
  if (c.network === "graph" && c.actor_layers !== undefined && c.actor_layers !== 3) {
    parts.push(`a${c.actor_layers}`);
  }
  if (c.advantage === "gae") parts.push(`gae${c.gae_lambda ?? ""}`);
  else if (c.advantage) parts.push(c.advantage);
  if (c.batch_size !== undefined && c.batch_size !== 64) parts.push(`b${c.batch_size}`);
  const defaultCritic = c.network === "ff" ? 4 : 2;
  if (
    (c.actor_passes !== undefined && c.actor_passes !== 4) ||
    (c.critic_passes !== undefined && c.critic_passes !== defaultCritic)
  ) {
    parts.push(`p${c.actor_passes ?? 4}c${c.critic_passes ?? defaultCritic}`);
  }
  if (c.lr_decay && c.lr_decay !== "constant") parts.push(`lr${c.lr_decay}`);
  return parts.join("-");
}

// ---------- chart specs ----------

/** Opponent name from a validation column, e.g. "win_rate_vs_75" -> "75". */
function opponentsOf(table: MetricsTable): string[] {
  const opps: string[] = [];
  for (const [c, values] of Object.entries(table)) {
    const m = /^win_rate_vs_(.+)$/.exec(c);
    if (m && values.some((v) => v !== null)) opps.push(m[1]);
  }
  return opps;
}

function opponentLabel(opp: string): string {
  if (/^\d+$/.test(opp)) return `vs ${opp}%`;
  if (opp === "baseline_2v2") return "2 vs 2 baseline";
  return `vs ${opp}`;
}

// Stable color per opponent so the same opponent is the same color in every
// chart and every run.
const KNOWN_OPPONENTS = ["random", "50", "75", "90", "baseline", "baseline_2v2"];
function opponentColor(opp: string, fallbackIndex: number): string {
  const i = KNOWN_OPPONENTS.indexOf(opp);
  return SERIES_COLORS[(i >= 0 ? i : KNOWN_OPPONENTS.length + fallbackIndex) % SERIES_COLORS.length];
}

function validationCharts(table: MetricsTable): ChartSpec[] {
  const opps = opponentsOf(table);
  const groups: { prefix: string; title: string; percent?: boolean; yDomain?: ChartSpec["yDomain"] }[] = [
    { prefix: "win_rate_vs_", title: "Win rate", percent: true, yDomain: [0, 1] },
    { prefix: "avg_vp_vs_", title: "Avg VP (agent)" },
    { prefix: "avg_opp_vp_vs_", title: "Avg VP (opponents)" },
    { prefix: "avg_steps_vs_", title: "Avg game length (steps)" },
  ];
  return groups
    .map((g) => ({
      id: `val-${g.prefix}`,
      title: g.title,
      percent: g.percent,
      yDomain: g.yDomain,
      series: opps
        .filter((o) => g.prefix + o in table)
        .map((o, i) => ({
          key: g.prefix + o,
          label: opponentLabel(o),
          color: opponentColor(o, i),
        })),
    }))
    .filter((c) => c.series.length > 0);
}

const PHASE_LABELS: Record<string, string> = {
  trade_initiation: "Can offer",
  trade_proposal: "Proposal",
  trade_response: "Response",
  trade_partner: "Partner",
  other: "Other",
};
const TRAIN_LABELS: Record<string, string> = {
  ...Object.fromEntries(Object.entries(PHASE_LABELS).flatMap(([phase, label]) => [
    [`${phase}_entropy`, label],
    [`${phase}_normalized_entropy`, label],
  ])),
  normalized_entropy: "All",
  trade_initiation_rate: "Initiated",
  trade_acceptance_rate: "Accepted",
  trade_completion_rate: "Completed",
  trade_offers_per_turn: "Offers",
  trade_completions_per_turn: "Completed",
  trade_steps_fraction: "Trade steps",
  trade_proposal_entropy_share: "Entropy from proposals",
};
const TRAIN_GROUPS: { title: string; keys: string[]; percent?: boolean; yDomain?: ChartSpec["yDomain"] }[] = [
  { title: "Loss", keys: ["loss", "actor_loss", "critic_loss"] },
  { title: "Entropy", keys: ["entropy"] },
  {
    title: "Entropy by decision (nats)",
    keys: Object.keys(PHASE_LABELS).map((phase) => `${phase}_entropy`),
  },
  {
    title: "Normalized entropy by decision",
    keys: [...Object.keys(PHASE_LABELS).map((phase) => `${phase}_normalized_entropy`), "normalized_entropy"],
    percent: true, yDomain: [0, 1],
  },
  {
    title: "Trade rates",
    keys: ["trade_initiation_rate", "trade_acceptance_rate", "trade_completion_rate"],
    percent: true, yDomain: [0, 1],
  },
  { title: "Trades per turn", keys: ["trade_offers_per_turn", "trade_completions_per_turn"] },
  {
    title: "Share of steps and entropy",
    keys: ["trade_steps_fraction", "trade_proposal_entropy_share"],
    percent: true, yDomain: [0, 1],
  },
  { title: "Non-trade decisions per update", keys: ["non_trade_steps"] },
  { title: "Return vs value (mean)", keys: ["return_mean", "value_mean"] },
  { title: "Return vs value (std)", keys: ["return_std", "value_std"] },
  { title: "Explained variance", keys: ["explained_var", "explained_var_mc"], yDomain: ["auto", 1] },
  { title: "Approx KL", keys: ["approx_kl"] },
  { title: "Clip fraction", keys: ["clip_frac"] },
];

function trainCharts(table: MetricsTable): ChartSpec[] {
  const used = new Set<string>(["iter"]);
  const charts: ChartSpec[] = [];
  for (const g of TRAIN_GROUPS) {
    const keys = g.keys.filter((k) => k in table);
    keys.forEach((k) => used.add(k));
    if (keys.length === 0) continue;
    charts.push({
      id: `train-${g.title}`,
      title: g.title,
      percent: g.percent,
      yDomain: g.yDomain,
      series: keys.map((k, i) => ({ key: k, label: TRAIN_LABELS[k] ?? k, color: SERIES_COLORS[i] })),
    });
  }
  // Any metric not covered above gets its own chart, so new columns show up
  // without code changes.
  for (const c of Object.keys(table)) {
    if (used.has(c)) continue;
    charts.push({
      id: `train-${c}`,
      title: c,
      series: [{ key: c, label: c, color: SERIES_COLORS[0] }],
    });
  }
  return charts;
}

/** Exponential moving average (TensorBoard-style, debiased), skipping nulls. */
function smooth(values: (number | null)[], weight: number): (number | null)[] {
  if (weight <= 0) return values;
  let last = 0;
  let n = 0;
  return values.map((v) => {
    if (v === null) return null;
    last = last * weight + (1 - weight) * v;
    n += 1;
    return last / (1 - Math.pow(weight, n));
  });
}

// ---------- components ----------

/** Height of a plot with its axes. The legend goes below it. */
const PLOT_HEIGHT = 200;

/** A box next to the cursor with the values at the hovered iteration. */
function tooltip(spec: ChartSpec): uPlot.Plugin {
  const box = document.createElement("div");
  box.className = "chart-tooltip";
  box.hidden = true;

  function line(text: string, color = ""): HTMLElement {
    const div = document.createElement("div");
    div.textContent = text;
    div.style.color = color;
    return div;
  }

  return {
    hooks: {
      init: (u) => u.over.append(box),
      setCursor: (u) => {
        const { idx, left = 0 } = u.cursor;
        box.hidden = true;
        if (idx === null || idx === undefined) return;
        box.hidden = false;
        const lines = [line(`iter ${u.data[0][idx]}`)];
        spec.series.forEach((s, i) => {
          const v = u.data[i + 1][idx];
          if (!u.series[i + 1].show || v === null || v === undefined) return;
          lines.push(line(`${s.label}: ${formatValue(v, spec.percent)}`, s.color));
        });
        box.replaceChildren(...lines);
        // On the side of the cursor with more room.
        const width = u.over.clientWidth;
        const onLeft = left > width / 2;
        box.style.left = onLeft ? "" : `${left + 12}px`;
        box.style.right = onLeft ? `${width - left + 12}px` : "";
      },
    },
  };
}

function plotOptions(spec: ChartSpec, width: number): uPlot.Options {
  const [low, high] = spec.yDomain ?? ["auto", "auto"];
  const axis: uPlot.Axis = {
    stroke: "#6a7280",
    font: "11px system-ui, sans-serif",
    ticks: { show: false },
  };
  return {
    width,
    height: PLOT_HEIGHT,
    // The right side fits half of an x label at the very end of the axis.
    padding: [10, 14, 0, 0],
    scales: {
      x: { time: false },
      y: {
        range: (_, min, max) => {
          // Nothing to fit: no values yet, or every line is hidden.
          if (min === null) return [null, null];
          const auto = uPlot.rangeNum(min, max, 0.1, true);
          return [low === "auto" ? auto[0] : low, high === "auto" ? auto[1] : high];
        },
      },
    },
    axes: [
      {
        ...axis,
        size: 28,
        grid: { show: false },
        border: { show: true, stroke: "#cfd6e0", width: 1 },
      },
      {
        ...axis,
        // As wide as the longest label needs, at about 6.5px per character.
        size: (_, labels) => 8 + 6.5 * Math.max(0, ...(labels ?? []).map((l) => l.length)),
        grid: { stroke: "#e6e8ec", width: 1 },
        values: (_, ticks) => ticks.map((v) => formatValue(v, spec.percent)),
      },
    ],
    series: [
      {},
      ...spec.series.map((s) => ({
        label: s.label,
        stroke: s.color,
        width: 2,
        points: { show: false },
      })),
    ],
    cursor: { y: false },
    // Click a name to hide or show its line.
    legend: { show: spec.series.length > 1, live: false },
    plugins: [tooltip(spec)],
  };
}

function MetricChart({
  spec,
  table,
  smoothing = 0,
}: {
  spec: ChartSpec;
  table: MetricsTable;
  smoothing?: number;
}) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot>(null);
  const lines = useMemo(
    () => spec.series.map((s) => smooth(table[s.key], smoothing)),
    [spec, table, smoothing],
  );
  const latest = lines.length === 1 ? lines[0].filter((v) => v !== null).at(-1) : undefined;

  useEffect(() => {
    const el = host.current!;
    const u = new uPlot(plotOptions(spec, el.clientWidth), undefined, el);
    plot.current = u;
    const resize = new ResizeObserver(() => {
      if (el.clientWidth !== u.width) u.setSize({ width: el.clientWidth, height: PLOT_HEIGHT });
    });
    resize.observe(el);
    return () => {
      resize.disconnect();
      u.destroy();
    };
  }, [spec]);

  // Runs after the effect above, so a new plot gets its data here too.
  useEffect(() => {
    plot.current?.setData([table.iter, ...lines] as uPlot.AlignedData);
  }, [table, lines]);

  return (
    <div className="chart-card">
      <div className="chart-title">
        <span>{spec.title}</span>
        {latest !== undefined && (
          <span className="chart-latest">latest {formatValue(latest, spec.percent)}</span>
        )}
      </div>
      <div className="chart-plot" ref={host} />
    </div>
  );
}

function LatestValidation({ table }: { table: MetricsTable }) {
  const opps = opponentsOf(table);
  if (opps.length === 0) return null;
  return (
    <div className="stat-row">
      <div className="stat">
        <div className="stat-label">validated at iter</div>
        <div className="stat-value">{table.iter.at(-1) ?? "—"}</div>
      </div>
      {opps.map((o) => {
        const v = table[`win_rate_vs_${o}`].at(-1);
        return (
          <div className="stat" key={o}>
            <div className="stat-label">win rate {opponentLabel(o)}</div>
            <div className="stat-value">
              {v === null || v === undefined ? "—" : formatValue(v, true)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function RunDetail({ run }: { run: TrainingRun }) {
  const [smoothing, setSmoothing] = useState(0.6);
  const valCharts = useMemo(() => validationCharts(run.validation), [run]);
  const trCharts = useMemo(() => trainCharts(run.train), [run]);

  return (
    <div className="run-detail">
      <h2>{run.name}</h2>
      <LatestValidation table={run.validation} />

      <section>
        <h3>Config</h3>
        {run.config === null ? (
          <p className="hint">No config.json for this run (trained before it was recorded).</p>
        ) : (
          <pre className="config-json">{run.config}</pre>
        )}
      </section>

      <section>
        <h3>Validation</h3>
        {valCharts.length === 0 ? (
          <p className="hint">No validation rows yet.</p>
        ) : (
          <div className="chart-grid">
            {valCharts.map((c) => (
              <MetricChart key={c.id} spec={c} table={run.validation} />
            ))}
          </div>
        )}
      </section>

      <section>
        <div className="section-head">
          <h3>Training</h3>
          {trCharts.length > 0 && (
            <label className="smoothing">
              smoothing
              <input
                type="range"
                min={0}
                max={0.99}
                step={0.01}
                value={smoothing}
                onChange={(e) => setSmoothing(Number(e.target.value))}
              />
              <span className="mono">{smoothing.toFixed(2)}</span>
            </label>
          )}
        </div>
        {trCharts.length === 0 ? (
          <p className="hint">No train-{run.name}.csv for this run.</p>
        ) : (
          <div className="chart-grid">
            {trCharts.map((c) => (
              <MetricChart key={c.id} spec={c} table={run.train} smoothing={smoothing} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

export default function TrainingPage() {
  const [runs, setRuns] = useState<TrainingRunSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [run, setRun] = useState<TrainingRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  function refreshList() {
    listTrainingRuns()
      .then((r) => {
        setRuns(r);
        setSelected((cur) => cur ?? r[0]?.name ?? null);
      })
      .catch((e) => setError(String(e)));
  }

  useEffect(refreshList, []);

  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getTrainingRun(selected)
      .then((r) => {
        if (!cancelled) setRun(r);
      })
      .catch((e) => {
        if (!cancelled) setError(String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected]);

  return (
    <div className="training-layout">
      <aside className="run-list">
        <div className="run-list-head">
          <h4>Training runs ({runs.length})</h4>
          <button onClick={refreshList} title="Rescan logs">
            ↻
          </button>
        </div>
        {runs.length === 0 && <p className="hint">No logs/validation-&lt;time&gt;.csv found.</p>}
        <ul>
          {runs.map((r) => (
            <li key={r.name}>
              <button
                className={r.name === selected ? "active" : ""}
                onClick={() => setSelected(r.name)}
              >
                <span className="run-time">{formatTimestamp(r.timestamp)}</span>
                <span className="run-meta">
                  {r.config && <span className="badge">{configTag(r.config)}</span>}
                  {r.tag && <span className="badge">{r.tag}</span>}
                  {!r.has_train && <span className="badge muted">no train log</span>}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <main className="run-main">
        {error && <div className="error">error: {error}</div>}
        {loading && !run && <p className="hint">loading…</p>}
        {run && <RunDetail key={run.name} run={run} />}
      </main>
    </div>
  );
}
