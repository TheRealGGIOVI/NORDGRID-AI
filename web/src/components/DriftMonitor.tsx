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
    <div className="flex h-full flex-col justify-between rounded-2xl border border-zinc-200 bg-white/90 p-5 shadow-xs">
      <div>
        <span className="font-mono text-[11px] font-semibold tracking-wider text-[#f95716]">
          // PRODUCTION TELEMETRY &amp; PSI DRIFT
        </span>
        <h3 className="font-display mt-1 text-lg font-bold text-zinc-950">
          Anomaly &amp; Distribution Monitor
        </h3>

        <div className="mt-4 grid grid-cols-3 gap-2 rounded-xl border border-zinc-200 bg-zinc-50 p-3 font-mono text-xs">
          <div>
            <span className="block text-[10px] text-zinc-500">EVAL PRECISION</span>
            <span className="text-sm font-bold text-zinc-950">
              {(anomalyEval.precision * 100).toFixed(0)}%
            </span>
          </div>
          <div>
            <span className="block text-[10px] text-zinc-500">EVAL RECALL</span>
            <span className="text-sm font-bold text-zinc-950">
              {(anomalyEval.recall * 100).toFixed(0)}%
            </span>
          </div>
          <div>
            <span className="block text-[10px] text-zinc-500">EVAL F1</span>
            <span className="text-sm font-bold text-[#f95716]">
              {(anomalyEval.f1 * 100).toFixed(0)}%
            </span>
          </div>
        </div>

        <div className="mt-4 space-y-2.5">
          {rows.map((r) => {
            const badgeCls =
              r.metric.status === "drift"
                ? "border-red-200 bg-red-50 text-red-700"
                : r.metric.status === "moderate_shift"
                  ? "border-amber-200 bg-amber-50 text-amber-800"
                  : "border-emerald-200 bg-emerald-50 text-emerald-700";
            return (
              <div
                key={r.key}
                className="flex items-center justify-between rounded-lg border border-zinc-100 bg-zinc-50/70 px-3 py-2"
              >
                <span className="text-xs font-medium text-zinc-800">{r.label}</span>
                <div className="flex items-center gap-2 font-mono text-xs">
                  <span className="text-zinc-600">PSI {r.metric.psi.toFixed(3)}</span>
                  <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${badgeCls}`}>
                    {r.metric.status.replace("_", " ")}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div
        className={`mt-4 flex items-center gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs ${
          totalAnomalies > 0
            ? "border-orange-200 bg-orange-50 text-orange-900"
            : "border-emerald-200 bg-emerald-50 text-emerald-900"
        }`}
      >
        {totalAnomalies > 0 ? (
          <AlertTriangle size={16} className="shrink-0 text-[#f95716]" />
        ) : (
          <CheckCircle2 size={16} className="shrink-0 text-emerald-600" />
        )}
        <div>
          <span className="font-semibold">
            {totalAnomalies > 0
              ? `${totalAnomalies} anomalous hours flagged in current scenario`
              : "Grid operating within calibrated conformal bounds"}
          </span>
          <span className="block font-mono text-[11px] opacity-80">
            Peak residual/EWMA score: {maxScore}σ
          </span>
        </div>
      </div>
    </div>
  );
}
