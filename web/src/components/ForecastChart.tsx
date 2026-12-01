import { useState } from "react";
import type { SimulatedPoint } from "../types";

type Props = {
  series: SimulatedPoint[];
  showActual: boolean;
  showPyTorch: boolean;
  showNaive: boolean;
};

const W = 900;
const H = 315;
const PAD = { top: 18, right: 18, bottom: 34, left: 56 };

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
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#e5ecea] pb-2.5 font-mono text-[11px] text-[#4c646b]">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5 font-medium text-[#14262b]">
            <span className="h-2.5 w-2.5 rounded-xs bg-[#0d6b63]" /> Scenario Forecast
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-3 rounded-xs bg-[#0d6b63]/18 ring-1 ring-[#0d6b63]/35" /> 90% Conformal Band
          </span>
          {showActual && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 bg-[#14262b]" /> Realized NO1 Load
            </span>
          )}
          {showPyTorch && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 bg-[#2b5d8c]" /> PyTorch TemporalNet
            </span>
          )}
          {showNaive && (
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3.5 border-b border-dashed border-[#85999f]" /> Seasonal Naïve (t-168h)
            </span>
          )}
        </div>
        <span className="text-[11px] text-[#647b82]">Move cursor over chart to sample hourly window</span>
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
              <line x1={PAD.left} y1={y} x2={W - PAD.right} y2={y} stroke="#dde5e3" strokeDasharray="3 3" />
              <text
                x={PAD.left - 8}
                y={y + 4}
                textAnchor="end"
                className="fill-[#647b82] font-mono text-[10px]"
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
              y={H - 10}
              textAnchor="middle"
              className="fill-[#647b82] font-mono text-[10px]"
            >
              {formatHour(p.timestamp).slice(7)}
            </text>
          );
        })}

        <path d={bandPath} fill="rgba(13, 107, 99, 0.13)" />

        {showNaive && (
          <path
            d={buildPath((p) => p.naiveMw)}
            fill="none"
            stroke="#8da0a6"
            strokeWidth={1.4}
            strokeDasharray="4 4"
          />
        )}
        {showPyTorch && (
          <path d={buildPath((p) => p.pytorchMw)} fill="none" stroke="#2b5d8c" strokeWidth={1.9} />
        )}
        {showActual && (
          <path d={buildPath((p) => p.actualMw)} fill="none" stroke="#14262b" strokeWidth={1.75} />
        )}

        <path d={buildPath((p) => p.scenarioMw)} fill="none" stroke="#0d6b63" strokeWidth={2.5} />

        {series.map((p, i) =>
          p.severity !== "normal" ? (
            <circle
              key={p.timestamp}
              cx={toX(i)}
              cy={toY(p.scenarioMw)}
              r={p.severity === "critical" ? 5 : 3.8}
              fill={p.severity === "critical" ? "#b84a27" : "#b7791f"}
              stroke="#fafcfb"
              strokeWidth={1.5}
            />
          ) : null,
        )}

        <line
          x1={toX(activeIdx)}
          y1={PAD.top}
          x2={toX(activeIdx)}
          y2={H - PAD.bottom}
          stroke="#0f2429"
          strokeOpacity={0.28}
          strokeDasharray="3 3"
        />
        <circle
          cx={toX(activeIdx)}
          cy={toY(activePoint.scenarioMw)}
          r={4.5}
          fill="#0d6b63"
          stroke="#fafcfb"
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

      <div className="mt-2 grid grid-cols-2 gap-3 rounded-md bg-[#0f2429] px-4 py-3 font-mono text-xs text-[#c7d5d2] tabular-nums sm:grid-cols-5">
        <div>
          <span className="block text-[10px] tracking-wider text-[#7f9aa0]">TIMESTAMP (UTC)</span>
          <span className="font-semibold text-white">{formatHour(activePoint.timestamp)}</span>
        </div>
        <div>
          <span className="block text-[10px] tracking-wider text-[#7f9aa0]">SCENARIO FORECAST</span>
          <span className="font-semibold text-[#55d6c6]">{activePoint.scenarioMw} MW</span>
        </div>
        <div>
          <span className="block text-[10px] tracking-wider text-[#7f9aa0]">90% CONFORMAL</span>
          <span>
            {activePoint.lower90Mw} – {activePoint.upper90Mw}
          </span>
        </div>
        <div>
          <span className="block text-[10px] tracking-wider text-[#7f9aa0]">TEMP / WIND</span>
          <span>
            {activePoint.tempC}°C · {activePoint.wind100m} m/s
          </span>
        </div>
        <div>
          <span className="block text-[10px] tracking-wider text-[#7f9aa0]">ANOMALY CHECK</span>
          <span
            className={
              activePoint.severity === "critical"
                ? "font-semibold text-[#f19070]"
                : activePoint.severity === "warning"
                  ? "font-semibold text-[#ecc573]"
                  : "text-[#67d5b5]"
            }
          >
            {activePoint.anomalyScore}σ ({activePoint.severity.toUpperCase()})
          </span>
        </div>
      </div>
    </div>
  );
}
