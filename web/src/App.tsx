import { useEffect, useMemo, useState } from "react";
import { Activity, Cpu, Github, RotateCcw, ShieldCheck, Sliders, Wind, Zap } from "lucide-react";
import { AttributionChart } from "./components/AttributionChart";
import { BenchmarkTable } from "./components/BenchmarkTable";
import { DriftMonitor } from "./components/DriftMonitor";
import { ForecastChart } from "./components/ForecastChart";
import { runScenarioSimulation, SCENARIO_PRESETS } from "./engine/simulator";
import type { NordgridArtifacts, ScenarioParams, ScenarioPreset } from "./types";

const DEFAULT_PARAMS: ScenarioParams = {
  preset: "normal",
  horizonHours: 72,
  tempDeltaC: 0,
  windMultiplier: 1.0,
  solarMultiplier: 1.0,
  loadShockMw: 0,
};

export default function App() {
  const [artifacts, setArtifacts] = useState<NordgridArtifacts | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [params, setParams] = useState<ScenarioParams>(DEFAULT_PARAMS);
  const [showActual, setShowActual] = useState(true);
  const [showPyTorch, setShowPyTorch] = useState(true);
  const [showNaive, setShowNaive] = useState(false);

  useEffect(() => {
    fetch("/nordgrid_artifacts.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<NordgridArtifacts>;
      })
      .then(setArtifacts)
      .catch((err) => setError(String(err)));
  }, []);

  const sim = useMemo(
    () => (artifacts ? runScenarioSimulation(artifacts, params) : null),
    [artifacts, params],
  );

  const applyPreset = (preset: ScenarioPreset) => {
    const p = SCENARIO_PRESETS[preset];
    setParams((prev) => ({
      ...prev,
      preset,
      tempDeltaC: p.tempDeltaC,
      windMultiplier: p.windMultiplier,
      solarMultiplier: p.solarMultiplier,
      loadShockMw: p.loadShockMw,
    }));
  };

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6 font-mono text-sm text-red-700">
        Failed to load NORDGRID AI artifacts: {error}
      </div>
    );
  }

  if (!artifacts || !sim) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6 font-mono text-sm text-zinc-600">
        Bootstrapping Norwegian NO1 Grid Telemetry...
      </div>
    );
  }

  const bestModel = artifacts.walk_forward_benchmarks[0];

  return (
    <div className="min-h-screen pb-16">
      <div className="grid-bg" aria-hidden />

      <header className="sticky top-0 z-30 border-t-2 border-t-[#f95716] border-b border-zinc-200 bg-white/85 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="inline-flex h-7 w-7 items-center justify-center rounded-md bg-[#141417] font-mono text-xs font-bold text-[#f95716]">
              NG
            </span>
            <span className="font-display text-sm font-bold tracking-tight text-zinc-950 sm:text-base">
              NORDGRID AI
            </span>
            <span className="hidden rounded-full border border-sky-200 bg-sky-50 px-2.5 py-0.5 font-mono text-[11px] font-medium text-sky-800 sm:inline-block">
              ZONE NO1 · OSLO · {artifacts.dataset.rows.toLocaleString()}H ERA5
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href="https://github.com/TheRealGGIOVI/NORDGRID-AI"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 font-mono text-xs font-medium text-zinc-800 transition-colors hover:border-[#f95716] hover:text-[#f95716]"
            >
              <Github size={14} /> Source
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 pt-7 sm:px-6">
        <section className="flex flex-col justify-between gap-5 lg:flex-row lg:items-end">
          <div>
            <span className="inline-flex items-center gap-2 rounded-full border border-orange-200 bg-orange-50 px-3 py-1 font-mono text-xs font-medium text-orange-800">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              STRICT CAUSAL 24H-AHEAD ML + PYTORCH + SPLIT CONFORMAL
            </span>
            <h1 className="font-display mt-3 text-3xl font-bold tracking-tight text-zinc-950 sm:text-4xl">
              Norwegian Grid Forecasting &amp; Stress Lab<span className="text-[#f95716]">.</span>
            </h1>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-zinc-600">
              Trained on real 2023–2024 hourly Oslo meteorology ({artifacts.dataset.source}) paired with calibrated
              NO1 electric-heating load &amp; renewable mix telemetry. Toggle climate stress scenarios below to inspect
              90% Split Conformal intervals, physical driver attributions, and live PSI feature drift.
            </p>
          </div>
        </section>

        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-2xl border border-zinc-200 bg-white/90 p-4 shadow-xs">
            <div className="flex items-center justify-between text-xs text-zinc-500">
              <span className="font-mono">BEST CV MAE ({bestModel.model})</span>
              <Cpu size={15} className="text-[#f95716]" />
            </div>
            <div className="font-display mt-2 text-2xl font-bold text-zinc-950">
              {bestModel.mae_mw} MW
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-emerald-700">
              R² {bestModel.r2.toFixed(4)} · MAPE {bestModel.mape_pct}%
            </div>
          </div>

          <div className="rounded-2xl border border-zinc-200 bg-white/90 p-4 shadow-xs">
            <div className="flex items-center justify-between text-xs text-zinc-500">
              <span className="font-mono">SCENARIO PEAK LOAD</span>
              <Zap size={15} className="text-[#f95716]" />
            </div>
            <div className="font-display mt-2 text-2xl font-bold text-zinc-950">
              {sim.peakForecastMw.toLocaleString()} MW
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
              ±{artifacts.conformal.q_hat_lgbm_mw} MW Conformal 90%
            </div>
          </div>

          <div className="rounded-2xl border border-zinc-200 bg-white/90 p-4 shadow-xs">
            <div className="flex items-center justify-between text-xs text-zinc-500">
              <span className="font-mono">RENEWABLE COVERAGE</span>
              <Wind size={15} className="text-[#0284c7]" />
            </div>
            <div className="font-display mt-2 text-2xl font-bold text-zinc-950">
              {sim.avgRenewableSharePct}%
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-sky-700">
              Hydro + Wind + Solar NO1 dispatch
            </div>
          </div>

          <div className="rounded-2xl border border-zinc-200 bg-white/90 p-4 shadow-xs">
            <div className="flex items-center justify-between text-xs text-zinc-500">
              <span className="font-mono">CONFORMAL COVERAGE</span>
              <ShieldCheck size={15} className="text-emerald-600" />
            </div>
            <div className="font-display mt-2 text-2xl font-bold text-zinc-950">
              {(bestModel.conformal_coverage_90 * 100).toFixed(1)}%
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
              Target 90.0% (alpha = 0.10)
            </div>
          </div>
        </section>

        <section className="rounded-2xl border border-zinc-200 bg-white/95 p-5 shadow-xs">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-4">
            <div className="flex items-center gap-2">
              <Sliders size={16} className="text-[#f95716]" />
              <span className="font-display text-sm font-bold text-zinc-950">
                Nordic Stress-Test Controls
              </span>
            </div>

            <div className="flex flex-wrap gap-2">
              {(Object.keys(SCENARIO_PRESETS) as ScenarioPreset[]).map((key) => {
                const p = SCENARIO_PRESETS[key];
                const active = params.preset === key;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => applyPreset(key)}
                    className={`rounded-lg px-3 py-1.5 font-mono text-xs font-semibold transition-all ${
                      active
                        ? "bg-[#f95716] text-white shadow-sm"
                        : "border border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-orange-300 hover:bg-orange-50"
                    }`}
                  >
                    {p.label}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => applyPreset("normal")}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-200 px-2.5 py-1.5 font-mono text-xs text-zinc-600 hover:bg-zinc-100"
              >
                <RotateCcw size={12} /> Reset
              </button>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block rounded-xl border border-zinc-100 bg-zinc-50/80 p-3">
              <div className="flex justify-between font-mono text-xs">
                <span className="text-zinc-600">Temp Shift (Δ°C)</span>
                <span className="font-bold text-[#f95716]">
                  {params.tempDeltaC > 0 ? `+${params.tempDeltaC}` : params.tempDeltaC}°C
                </span>
              </div>
              <input
                type="range"
                min={-25}
                max={18}
                step={1}
                value={params.tempDeltaC}
                onChange={(e) =>
                  setParams((p) => ({ ...p, tempDeltaC: Number(e.target.value) }))
                }
                className="mt-2 w-full accent-[#f95716]"
              />
            </label>

            <label className="block rounded-xl border border-zinc-100 bg-zinc-50/80 p-3">
              <div className="flex justify-between font-mono text-xs">
                <span className="text-zinc-600">Wind Scale</span>
                <span className="font-bold text-[#0284c7]">{params.windMultiplier.toFixed(2)}×</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={2.2}
                step={0.05}
                value={params.windMultiplier}
                onChange={(e) =>
                  setParams((p) => ({ ...p, windMultiplier: Number(e.target.value) }))
                }
                className="mt-2 w-full accent-[#0284c7]"
              />
            </label>

            <label className="block rounded-xl border border-zinc-100 bg-zinc-50/80 p-3">
              <div className="flex justify-between font-mono text-xs">
                <span className="text-zinc-600">Grid Load Shock</span>
                <span className="font-bold text-zinc-900">
                  {params.loadShockMw > 0 ? `+${params.loadShockMw}` : params.loadShockMw} MW
                </span>
              </div>
              <input
                type="range"
                min={-900}
                max={900}
                step={20}
                value={params.loadShockMw}
                onChange={(e) =>
                  setParams((p) => ({ ...p, loadShockMw: Number(e.target.value) }))
                }
                className="mt-2 w-full accent-[#f95716]"
              />
            </label>

            <div className="flex flex-col justify-between rounded-xl border border-zinc-100 bg-zinc-50/80 p-3 font-mono text-xs">
              <span className="text-zinc-600">Chart Overlays ({params.horizonHours}h)</span>
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setParams((p) => ({ ...p, horizonHours: p.horizonHours === 72 ? 48 : 72 }))}
                  className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-semibold"
                >
                  {params.horizonHours}h window
                </button>
                <button
                  type="button"
                  onClick={() => setShowActual((v) => !v)}
                  className={`rounded border px-2 py-1 text-[11px] font-semibold ${
                    showActual ? "border-zinc-900 bg-zinc-900 text-white" : "border-zinc-200 bg-white text-zinc-500"
                  }`}
                >
                  Actual
                </button>
                <button
                  type="button"
                  onClick={() => setShowPyTorch((v) => !v)}
                  className={`rounded border px-2 py-1 text-[11px] font-semibold ${
                    showPyTorch ? "border-[#0284c7] bg-[#0284c7] text-white" : "border-zinc-200 bg-white text-zinc-500"
                  }`}
                >
                  PyTorch
                </button>
                <button
                  type="button"
                  onClick={() => setShowNaive((v) => !v)}
                  className={`rounded border px-2 py-1 text-[11px] font-semibold ${
                    showNaive ? "border-zinc-600 bg-zinc-700 text-white" : "border-zinc-200 bg-white text-zinc-500"
                  }`}
                >
                  Naïve
                </button>
              </div>
            </div>
          </div>

          <div className="mt-5">
            <ForecastChart
              series={sim.series}
              showActual={showActual}
              showPyTorch={showPyTorch}
              showNaive={showNaive}
            />
          </div>
        </section>

        <section className="grid gap-5 lg:grid-cols-2">
          <AttributionChart
            drivers={sim.peakDrivers}
            peakMw={sim.peakForecastMw}
            timestamp={sim.peakTimestamp}
          />
          <DriftMonitor
            psiDrift={sim.psiDrift}
            anomalyEval={artifacts.anomaly_detection.evaluation}
            totalAnomalies={sim.totalAnomalies}
            maxScore={sim.maxAnomalyScore}
          />
        </section>

        <BenchmarkTable benchmarks={artifacts.walk_forward_benchmarks} />

        <footer className="flex flex-col items-start justify-between gap-3 rounded-2xl border border-zinc-200 bg-white/80 px-5 py-4 font-mono text-xs text-zinc-500 sm:flex-row sm:items-center">
          <span className="inline-flex items-center gap-2">
            <Activity size={14} className="text-[#f95716]" />
            NORDGRID AI · Strict Causal Day-Ahead ML, PyTorch TemporalNet, Split Conformal 90% &amp; PSI Drift
          </span>
          <span>Giovanni Giove (TheRealGGIOVI) · NO1 Oslo</span>
        </footer>
      </main>
    </div>
  );
}
