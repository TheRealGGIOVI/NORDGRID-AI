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
  const worstMae = Math.max(...benchmarks.map((b) => b.mae_mw));

  const exportCsv = () => {
    const header =
      "model,mae_mw,rmse_mw,mape_pct,r2,conformal_coverage_90,interval_width_mw,inference_ms_per_1k";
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
    <div className="rounded-md border border-[#d5dfdc] bg-[#fafcfb] p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#e5ecea] pb-3">
        <div>
          <span className="font-mono text-[10px] font-semibold tracking-widest text-[#0d6b63] uppercase">
            3-Fold Expanding-Window Walk-Forward CV
          </span>
          <h3 className="mt-0.5 text-base font-bold text-[#14262b]">
            Empirical Model Leaderboard &amp; Conformal Uncertainty
          </h3>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#c8d5d1] bg-white px-3 py-1.5 font-mono text-xs font-medium text-[#14262b] transition-colors hover:border-[#0d6b63] hover:text-[#0d6b63]"
          >
            <Download size={13} /> Export CSV
          </button>
          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#c8d5d1] bg-white px-3 py-1.5 font-mono text-xs font-medium text-[#14262b] transition-colors hover:border-[#0d6b63] hover:text-[#0d6b63]"
          >
            <Download size={13} /> JSON
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[680px] border-collapse text-left text-sm tabular-nums">
          <thead>
            <tr className="border-b border-[#d5dfdc] font-mono text-[10px] uppercase tracking-wider text-[#647b82]">
              <th className="py-2 pr-4">Model Architecture</th>
              <th className="py-2 px-3">MAE (MW)</th>
              <th className="py-2 px-3 w-36">Relative Error</th>
              <th className="py-2 px-3">RMSE</th>
              <th className="py-2 px-3">MAPE</th>
              <th className="py-2 px-3">R²</th>
              <th className="py-2 px-3">Cov@90%</th>
              <th className="py-2 pl-3 text-right">Infer / 1k</th>
            </tr>
          </thead>
          <tbody>
            {benchmarks.map((b, idx) => {
              const isWinner = b.mae_mw === bestMae;
              const barPct = Math.max(8, (b.mae_mw / Math.max(1, worstMae)) * 100);
              return (
                <tr
                  key={b.model}
                  className={`border-b border-[#ebf0ee] last:border-0 ${
                    isWinner ? "bg-[#eef6f4]" : ""
                  }`}
                >
                  <td className="py-3 pr-4 font-semibold text-[#14262b]">
                    <div className="flex items-center gap-2">
                      <span
                        className={`inline-flex h-5 w-5 items-center justify-center rounded-xs font-mono text-[10px] font-semibold ${
                          isWinner
                            ? "bg-[#0d6b63] text-white"
                            : "bg-[#e7eeec] text-[#4c646b]"
                        }`}
                      >
                        {idx + 1}
                      </span>
                      <span>{b.model}</span>
                    </div>
                  </td>
                  <td className="py-3 px-3 font-mono font-semibold text-[#14262b]">
                    {b.mae_mw.toFixed(2)}
                  </td>
                  <td className="py-3 px-3">
                    <div className="h-2 w-full overflow-hidden rounded-xs bg-[#e3ebe8]">
                      <div
                        className={`h-full rounded-xs ${
                          isWinner ? "bg-[#0d6b63]" : idx < 3 ? "bg-[#2b5d8c]" : "bg-[#99abaa]"
                        }`}
                        style={{ width: `${barPct}%` }}
                      />
                    </div>
                  </td>
                  <td className="py-3 px-3 font-mono text-[#3b555c]">{b.rmse_mw.toFixed(1)}</td>
                  <td className="py-3 px-3 font-mono text-[#3b555c]">{b.mape_pct}%</td>
                  <td className="py-3 px-3 font-mono text-[#3b555c]">{b.r2.toFixed(4)}</td>
                  <td className="py-3 px-3 font-mono font-medium text-[#0d6b63]">
                    {(b.conformal_coverage_90 * 100).toFixed(1)}%
                  </td>
                  <td className="py-3 pl-3 text-right font-mono text-[#3b555c]">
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
