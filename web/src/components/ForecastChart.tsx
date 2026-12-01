import { useState } from "react";
import type { SimulatedPoint } from "../types";

type Props = {
  series: SimulatedPoint[];
  showActual: boolean;
  showPyTorch: boolean;
  showNaive: boolean;
};

const W = 920;
const H = 330;
const PAD = { top: 20, right: 20, bottom: 38, left: 60 };

function formatHour(iso: string): string {
  const d = new Date(iso);
  return `${d.toLocaleDateString("en-GB", { month: "short", day: "2-digit" })} ${String(
    d.getUTCHours(),
  ).padStart(2, "0")}:00`;
}

export function ForecastChart({ series, showActual, showPyTorch, showNaive }: Props) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (series.length === 0) return null;

  const allVals: number[] = [];
  for (const p of series) {
    allVals.push(p.lower90Mw, p.upper90Mw, p.scenarioMw);
    if (showActual) allVals.push(p.actualMw);
    if (showPyTorch) allVals.push(p.pytorchMw);
    if (showNaive) allVals.push(p.naiveMw);
  }
  const minVal = Math.floor((Math.min(...allVals) - 180) / 100) * 100;
  const maxVal = Math.ceil((Math.max(...allVals) + 180) / 100) * 100;
  const spanY = Math.max(100, maxVal - minVal);

  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top - PAD.bottom;
  const toX = (i: number) => PAD.left + (i / Math.max(1, series.length - 1)) * innerW;
  const toY = (v: number) => PAD.top + (1 - (v - minVal) / spanY) * innerH;

  const buildPath = (getter: (p: SimulatedPoint) => number) =>
    series.map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(getter(p)).toFixed(1)}`).join(" ");

  const bandPath =
    series.map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(p.upper90Mw).toFixed(1)}`).join(" ") +
    " " +
    [...series]
      .reverse()
      .map((p, ri) => {
        const i = series.length - 1 - ri;
        return `L${toX(i).toFixed(1)},${toY(p.lower90Mw).toFixed(1)}`;
      })
      .join(" ") +
    " Z";

  const yTicks = 5;
  const activePoint = hoverIdx !== null ? series[hoverIdx] : series[series.length - 1];
  const activeIdx = hoverIdx !== null ? hoverIdx : series.length - 1;

  return (
    <div className="relative">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
        <div className="flex flex-wrap items-center gap-4 text-zinc-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-xs bg-[#f95716]" /> LightGBM Scenario Forecast
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-3 rounded-xs bg-orange-500/20 ring-1 ring-orange-400/50" /> 90% Split Conformal Band
          </span>
          {showActual && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 bg-zinc-900" /> Actual NO1 Load
            </span>
          )}
          {showPyTorch && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 bg-[#0284c7]" /> PyTorch TemporalNet
            </span>
          )}
          {showNaive && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 border-b border-dashed border-zinc-400" /> Seasonal Naïve (t-168h)
            </span>
          )}
        </div>
        <span className="text-[11px] text-zinc-500">
          Hover chart to inspect hourly conformal bounds
        </span>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full select-none overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {Array.from({ length: yTicks + 1 }, (_, k) => {
          const val = minVal + (spanY * k) / yTicks;
          const y = toY(val);
          return (
            <g key={k}>
              <line x1={PAD.left} y1={y} x2={W - PAD.right} y2={y} stroke="#e4e4e7" strokeDasharray="3 3" />
              <text
                x={PAD.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-zinc-500 font-mono text-[10px]"
              >
                {Math.round(val)}
              </text>
            </g>
          );
        })}

        {series.map((p, i) => {
          if (i % 12 !== 0 && i !== series.length - 1) return null;
          const x = toX(i);
          return (
            <text
              key={p.timestamp}
              x={x}
              y={H - 12}
              textAnchor="middle"
              className="fill-zinc-500 font-mono text-[10px]"
            >
              {formatHour(p.timestamp).slice(7)}
            </text>
          );
        })}

        <path d={bandPath} fill="rgba(249, 87, 22, 0.14)" />

        {showNaive && (
          <path
            d={buildPath((p) => p.naiveMw)}
            fill="none"
            stroke="#a1a1aa"
            strokeWidth={1.5}
            strokeDasharray="4 4"
          />
        )}
        {showPyTorch && (
          <path
            d={buildPath((p) => p.pytorchMw)}
            fill="none"
            stroke="#0284c7"
            strokeWidth={2}
          />
        )}
        {showActual && (
          <path
            d={buildPath((p) => p.actualMw)}
            fill="none"
            stroke="#18181b"
            strokeWidth={1.8}
          />
        )}

        <path d={buildPath((p) => p.scenarioMw)} fill="none" stroke="#f95716" strokeWidth={2.5} />

        {series.map((p, i) =>
          p.severity !== "normal" ? (
            <circle
              key={p.timestamp}
              cx={toX(i)}
              cy={toY(p.scenarioMw)}
              r={p.severity === "critical" ? 5 : 3.8}
              fill={p.severity === "critical" ? "#dc2626" : "#f59e0b"}
              stroke="#ffffff"
              strokeWidth={1.5}
            />
          ) : null,
        )}

        <line
          x1={toX(activeIdx)}
          y1={PAD.top}
          x2={toX(activeIdx)}
          y2={H - PAD.bottom}
          stroke="#141417"
          strokeOpacity={0.25}
          strokeDasharray="3 3"
        />
        <circle
          cx={toX(activeIdx)}
          cy={toY(activePoint.scenarioMw)}
          r={4.5}
          fill="#f95716"
          stroke="#ffffff"
          strokeWidth={2}
        />

        {series.map((p, i) => {
          const bw = innerW / series.length;
          return (
            <rect
              key={p.timestamp}
              x={toX(i) - bw / 2}
              y={PAD.top}
              width={bw}
              height={innerH}
              fill="transparent"
              onMouseEnter={() => setHoverIdx(i)}
            />
          );
        })}
      </svg>

      <div className="mt-2 grid grid-cols-2 gap-2 rounded-xl border border-zinc-200 bg-[#141417] px-4 py-3 font-mono text-xs text-zinc-200 sm:grid-cols-5">
        <div>
          <span className="block text-[10px] text-zinc-400">TIMESTAMP (UTC)</span>
          <span className="font-semibold text-white">{formatHour(activePoint.timestamp)}</span>
        </div>
        <div>
          <span className="block text-[10px] text-zinc-400">SCENARIO FORECAST</span>
          <span className="font-semibold text-[#f95716]">{activePoint.scenarioMw} MW</span>
        </div>
        <div>
          <span className="block text-[10px] text-zinc-400">90% CONFORMAL BAND</span>
          <span>
            {activePoint.lower90Mw} – {activePoint.upper90Mw}
          </span>
        </div>
        <div>
          <span className="block text-[10px] text-zinc-400">TEMP / WIND</span>
          <span>
            {activePoint.tempC}°C · {activePoint.wind100m} m/s
          </span>
        </div>
        <div>
          <span className="block text-[10px] text-zinc-400">ANOMALY Z / EWMA</span>
          <span
            className={
              activePoint.severity === "critical"
                ? "font-semibold text-red-400"
                : activePoint.severity === "warning"
                  ? "font-semibold text-amber-300"
                  : "text-emerald-400"
            }
          >
            {activePoint.anomalyScore} ({activePoint.severity.toUpperCase()})
          </span>
        </div>
      </div>
    </div>
  );
}
