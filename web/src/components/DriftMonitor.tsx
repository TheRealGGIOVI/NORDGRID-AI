import { AlertTriangle, CheckCircle2 } from "lucide-react";
import type { NordgridArtifacts, PsiMetric } from "../types";

export function DriftMonitor({
  psiDrift,
  anomalyEval,
  totalAnomalies,
  maxScore,
}: {
  psiDrift: Record<"temp_c" | "wind_100m" | "load_mw", PsiMetric>;
  anomalyEval: NordgridArtifacts["anomaly_detection"]["evaluation"];
  totalAnomalies: number;
  maxScore: number;
}) {
  const rows: { key: string; label: string; metric: PsiMetric }[] = [
    { key: "temp_c", label: "Oslo Temperature (°C)", metric: psiDrift.temp_c },
    { key: "wind_100m", label: "Wind Speed 100m (m/s)", metric: psiDrift.wind_100m },
    { key: "load_mw", label: "Forecast Load (MW)", metric: psiDrift.load_mw },
  ];

  return (
    <div className="flex h-full flex-col justify-between rounded-md border border-[#d5dfdc] bg-[#fafcfb] p-5">
      <div>
        <div className="flex items-start justify-between gap-3 border-b border-[#e5ecea] pb-3">
          <div>
            <span className="font-mono text-[10px] font-semibold tracking-widest text-[#0d6b63] uppercase">
              Distribution &amp; Fault Telemetry
            </span>
            <h3 className="mt-0.5 text-base font-bold text-[#14262b]">
              Anomaly &amp; PSI Drift Gauges
            </h3>
          </div>
          <div className="flex items-center gap-3 font-mono text-[11px] text-[#4c646b] tabular-nums">
            <span>
              Recall <strong className="text-[#14262b]">{(anomalyEval.recall * 100).toFixed(0)}%</strong>
            </span>
            <span>
              F1 <strong className="text-[#0d6b63]">{(anomalyEval.f1 * 100).toFixed(0)}%</strong>
            </span>
          </div>
        </div>

        <div className="mt-4 space-y-3.5">
          {rows.map((r) => {
            const markerPct = Math.min(98, Math.max(2, (r.metric.psi / 0.4) * 100));
            const statusText =
              r.metric.status === "drift"
                ? "DRIFT"
                : r.metric.status === "moderate_shift"
                  ? "SHIFT"
                  : "STABLE";
            const statusCls =
              r.metric.status === "drift"
                ? "text-[#b84a27] border-[#e7c4b8] bg-[#faeee9]"
                : r.metric.status === "moderate_shift"
                  ? "text-[#9a6312] border-[#ebd9b3] bg-[#fbf5e8]"
                  : "text-[#0d6b63] border-[#bdd8d4] bg-[#ecf5f3]";

            return (
              <div key={r.key} className="rounded-xs border border-[#e3ebe8] bg-[#f4f7f6] px-3 py-2.5">
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="font-medium text-[#243b42]">{r.label}</span>
                  <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
                    <span className="text-[#4c646b]">PSI {r.metric.psi.toFixed(3)}</span>
                    <span className={`rounded-xs border px-1.5 py-0.5 text-[10px] font-semibold ${statusCls}`}>
                      {statusText}
                    </span>
                  </div>
                </div>
                <div className="relative h-2 w-full overflow-hidden rounded-xs bg-[#dfe8e5]">
                  <div className="absolute inset-y-0 left-0 w-[25%] bg-[#0d6b63]/20" />
                  <div className="absolute inset-y-0 left-[25%] w-[37.5%] bg-[#b7791f]/20" />
                  <div className="absolute inset-y-0 left-[62.5%] right-0 bg-[#b84a27]/20" />
                  <div
                    className="absolute top-0 bottom-0 w-1 -translate-x-1/2 bg-[#0f2429] transition-all duration-300"
                    style={{ left: `${markerPct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div
        className={`mt-4 flex items-center gap-2.5 rounded-md border px-3.5 py-2.5 text-xs ${
          totalAnomalies > 0
            ? "border-[#e4c4b9] bg-[#faeee9] text-[#6d2d18]"
            : "border-[#c4ded9] bg-[#eef6f4] text-[#0f4842]"
        }`}
      >
        {totalAnomalies > 0 ? (
          <AlertTriangle size={16} className="shrink-0 text-[#b84a27]" />
        ) : (
          <CheckCircle2 size={16} className="shrink-0 text-[#0d6b63]" />
        )}
        <div className="tabular-nums">
          <span className="font-semibold">
            {totalAnomalies > 0
              ? `${totalAnomalies} anomalous hours flagged in current window`
              : "Nominal grid envelope — zero structural faults flagged"}
          </span>
          <span className="block font-mono text-[11px] opacity-85">
            Peak Z / EWMA deviation: {maxScore}σ (thresholds: 4.0σ warn / 5.0σ crit)
          </span>
        </div>
      </div>
    </div>
  );
}
