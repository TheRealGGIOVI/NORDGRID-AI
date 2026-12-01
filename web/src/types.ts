export type ModelBenchmark = {
  model: string;
  mae_mw: number;
  rmse_mw: number;
  mape_pct: number;
  r2: number;
  conformal_coverage_90: number;
  interval_width_mw: number;
  inference_ms_per_1k: number;
};

export type DriverAttribution = {
  driver: string;
  delta_mw: number;
};

export type TelemetryPoint = {
  timestamp: string;
  temp_c: number;
  wind_100m: number;
  solar_wm2: number;
  is_holiday: number;
  actual_mw: number;
  hydro_mw: number;
  wind_mw: number;
  solar_mw: number;
  naive_mw: number;
  ridge_mw: number;
  lgbm_mw: number;
  pytorch_mw: number;
  lower_90_mw: number;
  upper_90_mw: number;
  anomaly_score: number;
  is_anomaly_label: number;
  features: Record<string, number>;
};

export type PsiMetric = {
  psi: number;
  status: "stable" | "moderate_shift" | "drift";
};

export type NordgridArtifacts = {
  project: string;
  dataset: {
    zone: string;
    source: string;
    rows: number;
    start: string;
    end: string;
    anomaly_hours: number;
    mean_load_mw: number;
  };
  walk_forward_benchmarks: ModelBenchmark[];
  conformal: {
    alpha: number;
    target_coverage: number;
    q_hat_lgbm_mw: number;
    q_hat_pytorch_mw: number;
    q_hat_ridge_mw: number;
  };
  anomaly_detection: {
    residual_std_mw: number;
    ewma_std_mw?: number;
    warning_z: number;
    critical_z: number;
    ewma_z?: number;
    evaluation: {
      precision: number;
      recall: number;
      f1: number;
      tp: number;
      fp: number;
      fn: number;
    };
  };
  drift_monitor: {
    window_psi: Record<"temp_c" | "wind_100m" | "load_mw", PsiMetric>;
    reference_deciles: Record<"temp_c" | "wind_100m" | "load_mw", number[]>;
  };
  explainability: {
    global_gain_importance: Record<string, number>;
    sample_peak_attribution: {
      timestamp: string;
      base_mw: number;
      predicted_mw: number;
      drivers: DriverAttribution[];
    };
    ridge_weights: {
      features: string[];
      means: number[];
      scales: number[];
      coefs: number[];
      intercept: number;
    };
  };
  telemetry_168h: TelemetryPoint[];
};

export type ScenarioPreset = "normal" | "arctic_cold_snap" | "wind_drought" | "grid_fault";

export type ScenarioParams = {
  preset: ScenarioPreset;
  horizonHours: 48 | 72;
  tempDeltaC: number;
  windMultiplier: number;
  solarMultiplier: number;
  loadShockMw: number;
};

export type SimulatedPoint = {
  timestamp: string;
  tempC: number;
  wind100m: number;
  actualMw: number;
  lgbmMw: number;
  pytorchMw: number;
  ridgeMw: number;
  naiveMw: number;
  scenarioMw: number;
  lower90Mw: number;
  upper90Mw: number;
  hydroMw: number;
  windMw: number;
  solarMw: number;
  anomalyScore: number;
  severity: "normal" | "warning" | "critical";
};

export type SimulationResult = {
  series: SimulatedPoint[];
  peakForecastMw: number;
  avgRenewableSharePct: number;
  totalAnomalies: number;
  maxAnomalyScore: number;
  peakDrivers: DriverAttribution[];
  psiDrift: Record<"temp_c" | "wind_100m" | "load_mw", PsiMetric>;
  peakTimestamp: string;
};
