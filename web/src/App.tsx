import { useEffect, useMemo, useState } from "react";
import { Github, RotateCcw } from "lucide-react";
import { AttributionChart } from "./components/AttributionChart";
import { BenchmarkTable } from "./components/BenchmarkTable";
import { DispatchMixBar } from "./components/DispatchMixBar";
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

const PRESET_DESCRIPTIONS: Record<ScenarioPreset, string> = {
  normal: "Observed ERA5 weather & baseline dispatch",
  arctic_cold_snap: "-18°C cold wave driving non-linear heating load",
  wind_drought: "Calm North Sea trough cutting wind to 20%",
  grid_fault: "+680 MW substation step fault triggering Z/EWMA",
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
      <div className="flex min-h-screen items-center justify-center p-6 font-mono text-sm text-[#b84a27]">
        Failed to load NORDGRID AI artifacts: {error}
      </div>
    );
  }

  if (!artifacts || !sim) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6 font-mono text-sm text-[#4c646b]">
        Loading NO1 Oslo Grid Dispatch Workstation...
      </div>
    );
  }

  const bestModel = artifacts.walk_forward_benchmarks[0];

  return (
    <div className="min-h-screen pb-14">
      <header className="sticky top-0 z-30 border-b border-[#1d3940] bg-[#0f2429] text-white">
        <div className="mx-auto flex h-13 max-w-[1400px] items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <svg viewBox="0 0 28 28" className="h-6 w-6 shrink-0" aria-hidden>
              <rect width="28" height="28" rx="4" fill="#17343b" />
              <path
                d="M3 16h4l2.5-7 4 11 3.5-8 2.5 4H25"
                fill="none"
                stroke="#3dd6c3"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <div className="flex items-baseline gap-2.5">
              <span className="text-sm font-bold tracking-tight text-white sm:text-base">
                NORDGRID AI
              </span>
              <span className="hidden font-mono text-[11px] text-[#8db2b9] sm:inline">
                NO1 OSLO DISPATCH WORKSTATION
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 font-mono text-xs">
            <span className="hidden items-center gap-2 rounded-sm border border-[#24444c] bg-[#153137] px-2.5 py-1 text-[11px] text-[#9ec4c1] md:inline-flex">
              <span className="h-1.5 w-1.5 rounded-full bg-[#3dd6c3]" />
              ERA5 {artifacts.dataset.rows.toLocaleString()}H · 90% CONFORMAL
            </span>
            <a
              href="https://github.com/TheRealGGIOVI/NORDGRID-AI"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-sm border border-[#2b4d55] bg-[#163239] px-3 py-1.5 text-[11px] font-medium text-[#d7e6e4] transition-colors hover:border-[#3dd6c3] hover:text-white"
            >
              <Github size={13} /> Repository
            </a>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-[1400px] px-4 pt-6 sm:px-6">
        <div className="mb-5 flex flex-col justify-between gap-3 border-b border-[#d5dfdc] pb-4 lg:flex-row lg:items-end">
          <div>
            <h1 className="text-2xl font-extrabold tracking-tight text-[#0f2429] sm:text-3xl">
              Norwegian Grid Load Forecasting &amp; Stress Simulator
            </h1>
            <p className="mt-1 max-w-3xl text-sm text-[#4a6268]">
              Strict causal 24h-ahead ML &amp; PyTorch TemporalNet system calibrated for Zone NO1 (Oslo). Adjust
              climate stress presets on the left console to inspect conformal uncertainty, physical drivers, and
              distribution drift.
            </p>
          </div>
          <span className="shrink-0 font-mono text-[11px] text-[#5c757b]">
            Source: {artifacts.dataset.source} (2023–2024)
          </span>
        </div>

        <div className="grid items-start gap-5 lg:grid-cols-[310px_1fr]">
          {/* Left Operator Control Console */}
          <aside className="space-y-5 rounded-md border border-[#d5dfdc] bg-[#fafcfb] p-4 lg:sticky lg:top-18">
            <div className="flex items-center justify-between border-b border-[#e5ecea] pb-2.5">
              <span className="font-mono text-[11px] font-semibold tracking-wider text-[#0f2429] uppercase">
                Dispatch Stress Console
              </span>
              <button
                type="button"
                onClick={() => applyPreset("normal")}
                className="inline-flex items-center gap-1 rounded-xs border border-[#cfd9d6] bg-white px-2 py-1 font-mono text-[11px] text-[#354c52] transition-colors hover:border-[#0d6b63] hover:text-[#0d6b63]"
              >
                <RotateCcw size={11} /> Reset
              </button>
            </div>

            <div>
              <span className="mb-2 block font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                1. Operating Scenario
              </span>
              <div className="divide-y divide-[#e5ecea] overflow-hidden rounded-sm border border-[#d5dfdc] bg-white">
                {(Object.keys(SCENARIO_PRESETS) as ScenarioPreset[]).map((key) => {
                  const p = SCENARIO_PRESETS[key];
                  const active = params.preset === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => applyPreset(key)}
                      className={`block w-full border-l-[3px] px-3 py-2.5 text-left transition-colors ${
                        active
                          ? "border-l-[#0d6b63] bg-[#eef6f4]"
                          : "border-l-transparent hover:bg-[#f4f7f6]"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span
                          className={`text-xs font-bold ${
                            active ? "text-[#0d6b63]" : "text-[#14262b]"
                          }`}
                        >
                          {p.label}
                        </span>
                        <span className="font-mono text-[10px] text-[#647b82]">{p.badge}</span>
                      </div>
                      <span className="mt-0.5 block text-[11px] text-[#5c757b]">
                        {PRESET_DESCRIPTIONS[key]}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="space-y-4">
              <span className="block font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                2. Fine Parameters
              </span>

              <label className="block">
                <div className="mb-1.5 flex justify-between font-mono text-xs tabular-nums">
                  <span className="text-[#354c52]">Temp Shift (Δ°C)</span>
                  <span className="font-semibold text-[#0d6b63]">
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
                  className="nordic-slider"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-[#7a8f95]">
                  <span>-25°C</span>
                  <span>0</span>
                  <span>+18°C</span>
                </div>
              </label>

              <label className="block">
                <div className="mb-1.5 flex justify-between font-mono text-xs tabular-nums">
                  <span className="text-[#354c52]">Wind Power Scale</span>
                  <span className="font-semibold text-[#2b5d8c]">{params.windMultiplier.toFixed(2)}×</span>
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
                  className="nordic-slider"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-[#7a8f95]">
                  <span>0.1× Calm</span>
                  <span>1.0×</span>
                  <span>2.2× Gale</span>
                </div>
              </label>

              <label className="block">
                <div className="mb-1.5 flex justify-between font-mono text-xs tabular-nums">
                  <span className="text-[#354c52]">Grid Load Shock</span>
                  <span className="font-semibold text-[#b84a27]">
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
                  className="nordic-slider"
                />
                <div className="mt-1 flex justify-between font-mono text-[10px] text-[#7a8f95]">
                  <span>-900 MW</span>
                  <span>0</span>
                  <span>+900 MW</span>
                </div>
              </label>
            </div>

            <div className="border-t border-[#e5ecea] pt-3.5">
              <span className="mb-2 block font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                3. Telemetry Horizon &amp; Layers
              </span>

              <div className="mb-3 grid grid-cols-2 gap-1 rounded-sm border border-[#d5dfdc] bg-[#eef2f1] p-1 font-mono text-xs">
                {([48, 72] as const).map((hrs) => (
                  <button
                    key={hrs}
                    type="button"
                    onClick={() => setParams((p) => ({ ...p, horizonHours: hrs }))}
                    className={`rounded-xs py-1 font-semibold transition-colors ${
                      params.horizonHours === hrs
                        ? "bg-[#0f2429] text-white"
                        : "text-[#4c646b] hover:text-[#14262b]"
                    }`}
                  >
                    {hrs}h Window
                  </button>
                ))}
              </div>

              <div className="space-y-1.5 font-mono text-xs">
                {[
                  {
                    label: "Realized NO1 Load",
                    checked: showActual,
                    toggle: () => setShowActual((v) => !v),
                    swatch: "bg-[#14262b]",
                  },
                  {
                    label: "PyTorch TemporalNet",
                    checked: showPyTorch,
                    toggle: () => setShowPyTorch((v) => !v),
                    swatch: "bg-[#2b5d8c]",
                  },
                  {
                    label: "Seasonal Naïve (t-168h)",
                    checked: showNaive,
                    toggle: () => setShowNaive((v) => !v),
                    swatch: "bg-[#8da0a6]",
                  },
                ].map((opt) => (
                  <button
                    key={opt.label}
                    type="button"
                    onClick={opt.toggle}
                    className="flex w-full items-center justify-between rounded-xs border border-[#e3ebe8] bg-white px-2.5 py-1.5 text-left transition-colors hover:border-[#bfd0cc]"
                  >
                    <span className="inline-flex items-center gap-2 text-[#243b42]">
                      <span className={`h-2 w-2 rounded-xs ${opt.swatch}`} />
                      {opt.label}
                    </span>
                    <span
                      className={`rounded-xs px-1.5 py-0.5 text-[10px] font-semibold ${
                        opt.checked
                          ? "bg-[#0d6b63] text-white"
                          : "bg-[#e7eeec] text-[#647b82]"
                      }`}
                    >
                      {opt.checked ? "ON" : "OFF"}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </aside>

          {/* Right Main Telemetry & Analytics Area */}
          <main className="space-y-5">
            {/* Editorial 4-Metric Strip */}
            <section className="grid grid-cols-2 divide-y divide-[#d5dfdc] rounded-md border border-[#d5dfdc] bg-[#fafcfb] sm:grid-cols-4 sm:divide-x sm:divide-y-0">
              <div className="p-4">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                  Best CV MAE
                </span>
                <div className="mt-1 text-2xl font-extrabold text-[#0f2429] tabular-nums">
                  {bestModel.mae_mw} <span className="text-sm font-semibold text-[#5c757b]">MW</span>
                </div>
                <span className="font-mono text-[11px] text-[#0d6b63]">
                  {bestModel.model} (R² {bestModel.r2.toFixed(4)})
                </span>
              </div>

              <div className="p-4">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                  Scenario Peak Load
                </span>
                <div className="mt-1 text-2xl font-extrabold text-[#0f2429] tabular-nums">
                  {sim.peakForecastMw.toLocaleString()}{" "}
                  <span className="text-sm font-semibold text-[#5c757b]">MW</span>
                </div>
                <span className="font-mono text-[11px] text-[#5c757b]">
                  ±{artifacts.conformal.q_hat_lgbm_mw} MW Conformal 90%
                </span>
              </div>

              <div className="p-4">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                  Renewable Share
                </span>
                <div className="mt-1 text-2xl font-extrabold text-[#0d6b63] tabular-nums">
                  {sim.avgRenewableSharePct}%
                </div>
                <span className="font-mono text-[11px] text-[#2b5d8c]">
                  Hydro · Wind · Solar NO1
                </span>
              </div>

              <div className="p-4">
                <span className="font-mono text-[10px] font-semibold tracking-wider text-[#647b82] uppercase">
                  Empirical Coverage
                </span>
                <div className="mt-1 text-2xl font-extrabold text-[#0f2429] tabular-nums">
                  {(bestModel.conformal_coverage_90 * 100).toFixed(1)}%
                </div>
                <span className="font-mono text-[11px] text-[#5c757b]">
                  Target 90.0% (alpha = 0.10)
                </span>
              </div>
            </section>

            {/* Primary Forecast & Dispatch Panel */}
            <section className="rounded-md border border-[#d5dfdc] bg-[#fafcfb] p-5">
              <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <span className="font-mono text-[10px] font-semibold tracking-widest text-[#0d6b63] uppercase">
                    Day-Ahead Telemetry &amp; Uncertainty Band
                  </span>
                  <h2 className="text-lg font-bold text-[#0f2429]">
                    NO1 Load Forecast vs. Realized Dispatch ({params.horizonHours}h)
                  </h2>
                </div>
                <span className="font-mono text-[11px] text-[#647b82]">
                  {SCENARIO_PRESETS[params.preset].label}
                </span>
              </div>

              <ForecastChart
                series={sim.series}
                showActual={showActual}
                showPyTorch={showPyTorch}
                showNaive={showNaive}
              />

              <DispatchMixBar series={sim.series} />
            </section>

            {/* Explainability + Drift Side by Side */}
            <section className="grid gap-5 xl:grid-cols-2">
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

            {/* Empirical Walk-Forward Benchmark Leaderboard */}
            <BenchmarkTable benchmarks={artifacts.walk_forward_benchmarks} />

            <footer className="flex flex-col items-start justify-between gap-2 border-t border-[#d5dfdc] pt-4 font-mono text-[11px] text-[#5c757b] sm:flex-row sm:items-center">
              <span>
                NORDGRID AI · PyTorch TemporalNet · LightGBM · Split Conformal · Z-Score/EWMA · PSI Drift
              </span>
              <span>Giovanni Giove (TheRealGGIOVI) · NO1 Oslo Telemetry</span>
            </footer>
          </main>
        </div>
      </div>
    </div>
  );
}
