import type { DriverAttribution } from "../types";

export function AttributionChart({
  drivers,
  peakMw,
  timestamp,
}: {
  drivers: DriverAttribution[];
  peakMw: number;
  timestamp: string;
}) {
  const maxAbs = Math.max(100, ...drivers.map((d) => Math.abs(d.delta_mw)));

  return (
    <div className="flex h-full flex-col justify-between rounded-2xl border border-zinc-200 bg-white/90 p-5 shadow-xs">
      <div>
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="font-mono text-[11px] font-semibold tracking-wider text-[#f95716]">
              // PHYSICAL EXPLAINABILITY
            </span>
            <h3 className="font-display mt-1 text-lg font-bold text-zinc-950">
              Peak Hour Driver Attribution
            </h3>
          </div>
          <span className="rounded-md border border-zinc-200 bg-zinc-50 px-2 py-1 font-mono text-[11px] text-zinc-700">
            {peakMw} MW
          </span>
        </div>
        <p className="mt-1 font-mono text-[11px] text-zinc-500">
          Peak hour: {timestamp.slice(0, 16).replace("T", " ")} UTC
        </p>

        <div className="mt-5 space-y-3.5">
          {drivers.map((d) => {
            const pct = Math.min(100, (Math.abs(d.delta_mw) / maxAbs) * 100);
            const positive = d.delta_mw >= 0;
            return (
              <div key={d.driver}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-zinc-800">{d.driver}</span>
                  <span
                    className={`font-mono font-semibold ${
                      positive ? "text-[#f95716]" : "text-[#0284c7]"
                    }`}
                  >
                    {positive ? `+${d.delta_mw}` : d.delta_mw} MW
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-100">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      positive ? "bg-[#f95716]" : "bg-[#0284c7]"
                    }`}
                    style={{ width: `${Math.max(4, pct)}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <p className="mt-5 border-t border-zinc-100 pt-3 font-mono text-[11px] text-zinc-500">
        Exact additive feature decomposition mapped into 6 physical NO1 grid drivers (Orange: load surge · Blue: downward offset).
      </p>
    </div>
  );
}
