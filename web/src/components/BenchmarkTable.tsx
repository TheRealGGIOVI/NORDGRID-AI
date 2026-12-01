import { Download } from "lucide-react";
import type { ModelBenchmark } from "../types";

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function BenchmarkTable({ benchmarks }: { benchmarks: ModelBenchmark[] }) {
  const bestMae = Math.min(...benchmarks.map((b) => b.mae_mw));

  const exportCsv = () => {
    const header = "model,mae_mw,rmse_mw,mape_pct,r2,conformal_coverage_90,interval_width_mw,inference_ms_per_1k";
    const rows = benchmarks.map(
      (b) =>
        `"${b.model}",${b.mae_mw},${b.rmse_mw},${b.mape_pct},${b.r2},${b.conformal_coverage_90},${b.interval_width_mw},${b.inference_ms_per_1k}`,
    );
    downloadTextFile("nordgrid_benchmarks.csv", [header, ...rows].join("\n"), "text/csv;charset=utf-8");
  };

  const exportJson = () => {
    downloadTextFile(
      "nordgrid_benchmarks.json",
      JSON.stringify(benchmarks, null, 2),
      "application/json",
    );
  };

  return (
    <div className="rounded-2xl border border-zinc-200 bg-white/90 p-5 shadow-xs">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="font-mono text-[11px] font-semibold tracking-wider text-[#f95716]">
            // EMPIRICAL WALK-FORWARD CV
          </span>
          <h3 className="font-display mt-1 text-lg font-bold text-zinc-950">
            Model Benchmark &amp; Conformal Calibration
          </h3>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 font-mono text-xs font-medium text-zinc-800 transition-colors hover:border-[#f95716] hover:text-[#f95716]"
          >
            <Download size={13} /> CSV
          </button>
          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 font-mono text-xs font-medium text-zinc-800 transition-colors hover:border-[#f95716] hover:text-[#f95716]"
          >
            <Download size={13} /> JSON
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-zinc-200 font-mono text-[11px] uppercase text-zinc-500">
              <th className="py-2.5 pr-4">Model</th>
              <th className="py-2.5 px-3">MAE (MW)</th>
              <th className="py-2.5 px-3">RMSE (MW)</th>
              <th className="py-2.5 px-3">MAPE</th>
              <th className="py-2.5 px-3">R²</th>
              <th className="py-2.5 px-3">Cov@90%</th>
              <th className="py-2.5 px-3">Band Width</th>
              <th className="py-2.5 pl-3 text-right">Infer / 1k rows</th>
            </tr>
          </thead>
          <tbody>
            {benchmarks.map((b) => {
              const isWinner = b.mae_mw === bestMae;
              return (
                <tr
                  key={b.model}
                  className={`border-b border-zinc-100 last:border-0 ${
                    isWinner ? "bg-orange-50/55" : ""
                  }`}
                >
                  <td className="py-3 pr-4 font-semibold text-zinc-950">
                    <div className="flex items-center gap-2">
                      {isWinner && (
                        <span className="h-2 w-2 rounded-full bg-[#f95716]" aria-hidden />
                      )}
                      {b.model}
                    </div>
                  </td>
                  <td className="py-3 px-3 font-mono font-semibold text-zinc-900">{b.mae_mw}</td>
                  <td className="py-3 px-3 font-mono text-zinc-700">{b.rmse_mw}</td>
                  <td className="py-3 px-3 font-mono text-zinc-700">{b.mape_pct}%</td>
                  <td className="py-3 px-3 font-mono text-zinc-700">{b.r2.toFixed(4)}</td>
                  <td className="py-3 px-3 font-mono text-emerald-700">
                    {(b.conformal_coverage_90 * 100).toFixed(1)}%
                  </td>
                  <td className="py-3 px-3 font-mono text-zinc-700">±{(b.interval_width_mw / 2).toFixed(0)} MW</td>
                  <td className="py-3 pl-3 text-right font-mono text-zinc-700">
                    {b.inference_ms_per_1k.toFixed(2)} ms
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
