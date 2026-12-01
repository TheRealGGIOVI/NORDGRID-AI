import type {
  DriverAttribution,
  NordgridArtifacts,
  PsiMetric,
  ScenarioParams,
  ScenarioPreset,
  SimulatedPoint,
  SimulationResult,
} from "../types";

export const SCENARIO_PRESETS: Record<
  ScenarioPreset,
  {
    label: string;
    badge: string;
    tempDeltaC: number;
    windMultiplier: number;
    solarMultiplier: number;
    loadShockMw: number;
  }
> = {
  normal: {
    label: "Nominal NO1",
    badge: "Live Baseline",
    tempDeltaC: 0,
    windMultiplier: 1.0,
    solarMultiplier: 1.0,
    loadShockMw: 0,
  },
  arctic_cold_snap: {
    label: "Arctic Cold Snap (-18°C)",
    badge: "Thermal Surge",
    tempDeltaC: -18,
    windMultiplier: 0.75,
    solarMultiplier: 0.8,
    loadShockMw: 120,
  },
  wind_drought: {
    label: "Nordic Wind Drought",
    badge: "Supply Squeeze",
    tempDeltaC: -2,
    windMultiplier: 0.2,
    solarMultiplier: 0.9,
    loadShockMw: 0,
  },
  grid_fault: {
    label: "Substation Surge Fault",
    badge: "EWMA + Z-Alert",
    tempDeltaC: 0,
    windMultiplier: 1.0,
    solarMultiplier: 1.0,
    loadShockMw: 680,
  },
};

const PHYSICAL_GROUPS: [string, string[]][] = [
  ["Thermal Demand (HDD & Freeze)", ["temp_c", "hdd", "deep_freeze", "temp_roll24_mean"]],
  [
    "Grid Load Momentum (Lags)",
    ["load_lag_24h", "load_lag_168h", "load_roll24_mean_lag24", "load_roll24_std_lag24"],
  ],
  ["Diurnal Peak Schedule", ["hour_sin", "hour_cos"]],
  [
    "Calendar & Norwegian Holidays",
    ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"],
  ],
  ["Wind Generation & Chill", ["wind_100m", "wind_power_proxy"]],
  ["Solar Offset", ["solar_wm2"]],
];

function predictWithContribs(
  weights: NordgridArtifacts["explainability"]["ridge_weights"],
  features: Record<string, number>,
): { value: number; contribs: Record<string, number> } {
  const contribs: Record<string, number> = {};
  let total = weights.intercept;
  for (let i = 0; i < weights.features.length; i++) {
    const col = weights.features[i];
    const scale = Math.abs(weights.scales[i]) > 1e-9 ? weights.scales[i] : 1;
    const z = ((features[col] ?? 0) - weights.means[i]) / scale;
    const c = z * weights.coefs[i];
    contribs[col] = c;
    total += c;
  }
  return { value: total, contribs };
}

function groupAttributions(contribs: Record<string, number>): DriverAttribution[] {
  return PHYSICAL_GROUPS.map(([driver, cols]) => ({
    driver,
    delta_mw: Number(cols.reduce((acc, c) => acc + (contribs[c] ?? 0), 0).toFixed(1)),
  })).sort((a, b) => Math.abs(b.delta_mw) - Math.abs(a.delta_mw));
}

function computePsiFromDeciles(deciles: number[], actual: number[]): PsiMetric {
  if (deciles.length < 3 || actual.length === 0) return { psi: 0, status: "stable" };
  const nBins = deciles.length - 1;
  const counts = new Array<number>(nBins).fill(0);
  for (const val of actual) {
    let bin = nBins - 1;
    for (let b = 0; b < nBins; b++) {
      if (val <= deciles[b + 1] || b === nBins - 1) {
        bin = b;
        break;
      }
    }
    counts[bin] += 1;
  }
  const eps = 1e-4;
  const expPct = 1 / nBins;
  let psi = 0;
  for (const c of counts) {
    const actPct = Math.max(eps, c / actual.length);
    psi += (actPct - expPct) * Math.log(actPct / expPct);
  }
  const rounded = Number(Math.max(0, psi).toFixed(4));
  const status = rounded >= 0.25 ? "drift" : rounded >= 0.1 ? "moderate_shift" : "stable";
  return { psi: rounded, status };
}

export function runScenarioSimulation(
  artifacts: NordgridArtifacts,
  params: ScenarioParams,
): SimulationResult {
  const slice = artifacts.telemetry_168h.slice(-params.horizonHours);
  const weights = artifacts.explainability.ridge_weights;
  const q90 = artifacts.conformal.q_hat_lgbm_mw;
  const sigma = artifacts.anomaly_detection.residual_std_mw;
  const ewmaLambda = 0.28;
  const ewmaSigma = artifacts.anomaly_detection.ewma_std_mw ?? sigma * 0.72;
  const ewmaZThresh = artifacts.anomaly_detection.ewma_z ?? 4.2;

  let ewma = 0;
  let peakIdx = 0;
  let peakForecastMw = -Infinity;
  let peakContribs: Record<string, number> = {};
  let totalAnomalies = 0;
  let maxAnomalyScore = 0;
  let renewableSum = 0;
  let loadSum = 0;

  const series: SimulatedPoint[] = slice.map((row, idx) => {
    const baseOut = predictWithContribs(weights, row.features);
    const tNew = row.temp_c + params.tempDeltaC;
    const wNew = Math.max(0.2, row.wind_100m * params.windMultiplier);
    const sNew = Math.max(0, row.solar_wm2 * params.solarMultiplier);

    const scFeat: Record<string, number> = { ...row.features };
    scFeat.temp_c = tNew;
    scFeat.hdd = Math.max(0, 17 - tNew);
    scFeat.deep_freeze = tNew < -5 ? Math.pow(-5 - tNew, 1.25) : 0;
    scFeat.temp_roll24_mean =
      (row.features.temp_roll24_mean ?? tNew) + params.tempDeltaC * Math.min(1, (idx + 6) / 24);
    scFeat.wind_100m = wNew;
    const windNorm = Math.min(1, Math.max(0, (wNew - 3) / 11));
    scFeat.wind_power_proxy = wNew > 25 ? 0 : Math.pow(windNorm, 2.4);
    scFeat.solar_wm2 = sNew;

    const scOut = predictWithContribs(weights, scFeat);
    const deltaModel = scOut.value - baseOut.value;
    const shock =
      params.preset === "grid_fault" && !(idx >= 18 && idx <= 30) ? 0 : params.loadShockMw;
    const scenarioMw = Number(Math.max(1800, row.lgbm_mw + deltaModel + shock).toFixed(1));

    const windMw = wNew > 25 ? 0 : 740 * Math.pow(windNorm, 2.4);
    const solarMw = 260 * (sNew / 800);
    const hydroMw = Math.max(1400, Math.min(scenarioMw * 0.98, (scenarioMw - windMw - solarMw) * 0.94));

    const resid = row.actual_mw + shock - row.lgbm_mw;
    const zPoint = Math.abs(resid) / sigma;
    ewma = ewmaLambda * resid + (1 - ewmaLambda) * ewma;
    const zEwma = Math.abs(ewma) / ewmaSigma;
    const score = Number(Math.max(zPoint, zEwma).toFixed(2));

    let severity: SimulatedPoint["severity"] = "normal";
    if (zPoint >= artifacts.anomaly_detection.critical_z) {
      severity = "critical";
    } else if (zPoint >= artifacts.anomaly_detection.warning_z || zEwma >= ewmaZThresh) {
      severity = "warning";
    }

    if (severity !== "normal") totalAnomalies += 1;
    if (score > maxAnomalyScore) maxAnomalyScore = score;

    if (scenarioMw > peakForecastMw) {
      peakForecastMw = scenarioMw;
      peakIdx = idx;
      peakContribs = scOut.contribs;
    }

    renewableSum += windMw + solarMw + hydroMw;
    loadSum += scenarioMw;

    return {
      timestamp: row.timestamp,
      tempC: Number(tNew.toFixed(1)),
      wind100m: Number(wNew.toFixed(1)),
      actualMw: row.actual_mw,
      lgbmMw: row.lgbm_mw,
      pytorchMw: row.pytorch_mw,
      ridgeMw: row.ridge_mw,
      naiveMw: row.naive_mw,
      scenarioMw,
      lower90Mw: Number((scenarioMw - q90).toFixed(1)),
      upper90Mw: Number((scenarioMw + q90).toFixed(1)),
      hydroMw: Number(hydroMw.toFixed(1)),
      windMw: Number(windMw.toFixed(1)),
      solarMw: Number(solarMw.toFixed(1)),
      anomalyScore: score,
      severity,
    };
  });

  const psiDrift = {
    temp_c: computePsiFromDeciles(
      artifacts.drift_monitor.reference_deciles.temp_c,
      series.map((p) => p.tempC),
    ),
    wind_100m: computePsiFromDeciles(
      artifacts.drift_monitor.reference_deciles.wind_100m,
      series.map((p) => p.wind100m),
    ),
    load_mw: computePsiFromDeciles(
      artifacts.drift_monitor.reference_deciles.load_mw,
      series.map((p) => p.scenarioMw),
    ),
  };

  return {
    series,
    peakForecastMw: Number(peakForecastMw.toFixed(1)),
    avgRenewableSharePct: Number(Math.min(100, (renewableSum / Math.max(1, loadSum)) * 100).toFixed(1)),
    totalAnomalies,
    maxAnomalyScore: Number(maxAnomalyScore.toFixed(2)),
    peakDrivers: groupAttributions(peakContribs),
    psiDrift,
    peakTimestamp: series[peakIdx]?.timestamp ?? "",
  };
}
