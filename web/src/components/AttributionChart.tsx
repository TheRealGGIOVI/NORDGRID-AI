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
  const maxAbs = Math.max(120, ...drivers.map((d) => Math.abs(d.delta_mw)));

  return (
    <div className="flex h-full flex-col justify-between rounded-md border border-[#d5dfdc] bg-[#fafcfb] p-5">
      <div>
        <div className="flex items-start justify-between gap-3 border-b border-[#e5ecea] pb-3">
          <div>
            <span className="font-mono text-[10px] font-semibold tracking-widest text-[#0d6b63] uppercase">
              Physical Explainability
            </span>
            <h3 className="mt-0.5 text-base font-bold text-[#14262b]">
              Peak Hour Driver Balance
            </h3>
          </div>
          <div className="text-right font-mono tabular-nums">
            <span className="block text-sm font-semibold text-[#14262b]">{peakMw} MW</span>
            <span className="text-[10px] text-[#647b82]">
              {timestamp.slice(0, 16).replace("T", " ")} UTC
            </span>
          </div>
        </div>

        <div className="mt-4 space-y-3">
          {drivers.map((d) => {
            const halfPct = Math.min(48, (Math.abs(d.delta_mw) / maxAbs) * 48);
            const positive = d.delta_mw >= 0;
            return (
              <div key={d.driver}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-[#243b42]">{d.driver}</span>
                  <span
                    className={`font-mono font-semibold tabular-nums ${
                      positive ? "text-[#b84a27]" : "text-[#2b5d8c]"
                    }`}
                  >
                    {positive ? `+${d.delta_mw}` : d.delta_mw} MW
                  </span>
                </div>
                <div className="relative h-2.5 w-full overflow-hidden rounded-xs bg-[#e8efed]">
                  <div
                    className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-[#9fb0ab]"
                    aria-hidden
                  />
                  {positive ? (
                    <div
                      className="absolute inset-y-0 left-1/2 rounded-r-xs bg-[#b84a27] transition-all duration-300"
                      style={{ width: `${Math.max(2, halfPct)}%` }}
                    />
                  ) : (
                    <div
                      className="absolute inset-y-0 right-1/2 rounded-l-xs bg-[#2b5d8c] transition-all duration-300"
                      style={{ width: `${Math.max(2, halfPct)}%` }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="mt-5 flex items-center justify-between border-t border-[#e5ecea] pt-3 font-mono text-[11px] text-[#5e757c]">
        <span>← Downward offset (Blue)</span>
        <span>0 MW baseline</span>
        <span>Load surge (Copper) →</span>
      </div>
    </div>
  );
}
