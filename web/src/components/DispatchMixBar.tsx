import type { SimulatedPoint } from "../types";

export function DispatchMixBar({ series }: { series: SimulatedPoint[] }) {
  if (series.length === 0) return null;

  const n = series.length;
  const avgLoad = series.reduce((s, p) => s + p.scenarioMw, 0) / n;
  const avgHydro = series.reduce((s, p) => s + p.hydroMw, 0) / n;
  const avgWind = series.reduce((s, p) => s + p.windMw, 0) / n;
  const avgSolar = series.reduce((s, p) => s + p.solarMw, 0) / n;

  const totalRenew = avgHydro + avgWind + avgSolar;
  const denom = Math.max(avgLoad, totalRenew, 1);

  const hydroPct = (avgHydro / denom) * 100;
  const windPct = (avgWind / denom) * 100;
  const solarPct = (avgSolar / denom) * 100;
  const reservePct = Math.max(0, 100 - hydroPct - windPct - solarPct);

  return (
    <div className="mt-4 rounded-md border border-[#d5dfdc] bg-[#f4f7f6] p-3.5">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] font-semibold tracking-wider text-[#3b555c] uppercase">
          Mean NO1 Renewable Dispatch Mix ({Math.round(avgLoad).toLocaleString()} MW Demand)
        </span>
        <span className="font-mono text-[11px] text-[#0d6b63] tabular-nums">
          {Math.min(100, (totalRenew / Math.max(1, avgLoad)) * 100).toFixed(1)}% Renewable Share
        </span>
      </div>

      <div className="flex h-3 w-full overflow-hidden rounded-xs bg-[#dce5e2]">
        <div
          className="h-full bg-[#0d6b63] transition-all duration-300"
          style={{ width: `${hydroPct}%` }}
          title={`Hydro: ${Math.round(avgHydro)} MW`}
        />
        <div
          className="h-full bg-[#2b5d8c] transition-all duration-300"
          style={{ width: `${windPct}%` }}
          title={`Wind: ${Math.round(avgWind)} MW`}
        />
        <div
          className="h-full bg-[#c68a28] transition-all duration-300"
          style={{ width: `${solarPct}%` }}
          title={`Solar: ${Math.round(avgSolar)} MW`}
        />
        {reservePct > 0.3 && (
          <div
            className="h-full bg-[#b8c6c2] transition-all duration-300"
            style={{ width: `${reservePct}%` }}
            title={`Net Import / Reserve: ${Math.round(Math.max(0, avgLoad - totalRenew))} MW`}
          />
        )}
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11px] text-[#354c52] tabular-nums">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#0d6b63]" />
          Hydro {Math.round(avgHydro).toLocaleString()} MW ({hydroPct.toFixed(1)}%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#2b5d8c]" />
          Wind {Math.round(avgWind).toLocaleString()} MW ({windPct.toFixed(1)}%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#c68a28]" />
          Solar {Math.round(avgSolar).toLocaleString()} MW ({solarPct.toFixed(1)}%)
        </span>
        {reservePct > 0.3 && (
          <span className="inline-flex items-center gap-1.5 text-[#7a4b2a]">
            <span className="h-2.5 w-2.5 rounded-xs bg-[#b8c6c2]" />
            Import / Reserve {Math.round(Math.max(0, avgLoad - totalRenew)).toLocaleString()} MW
          </span>
        )}
      </div>
    </div>
  );
}
