"""Funções compartilhadas: imputação, outliers por intervenção, origens móveis, métricas e testes.

Portado do notebook de análise, sem gráficos. Importado por preparar_serie.py, univariado.py e exogenas.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import kruskal, rankdata, wilcoxon
from scipy.stats import norm as normal_distribution
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents



# --- Imputação por suavização de Kalman (Basic Structural Model, sem sazonalidade) ---

def fit_llt_kalman(y, maxiter=2000):
    """Imputa valores ausentes com Kalman/BSM, sem sazonalidade por se tratar de dados anuais."""
    y = pd.Series(y, index=y.index, dtype="float64").asfreq("YS")
    attempts = [("lbfgs", maxiter), ("powell", maxiter)]
    attempt_log = []
    selected_result = None

    for attempt, (optimizer, optimizer_maxiter) in enumerate(attempts, start=1):
        model = UnobservedComponents(y, level="local linear trend", seasonal=None, use_exact_diffuse=True)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = model.fit(method=optimizer, maxiter=optimizer_maxiter, disp=False)

        converged = bool(result.mle_retvals.get("converged", True))
        finite = bool(np.isfinite(result.params).all() and np.isfinite(result.llf))

        attempt_log.append({
            "attempt": attempt, "optimizer": optimizer, "converged": converged,
            "finite": finite, "warning_count": len(caught),
        })

        if converged and finite:
            selected_result = result
            break


    prediction = selected_result.get_prediction(start=0, end=len(y) - 1, information_set="smoothed", signal_only=True)
    smoothed_signal = pd.Series(np.asarray(prediction.predicted_mean, dtype="float64"), index=y.index, name="smoothed_signal")
    y_imputed = y.where(y.notna(), smoothed_signal).rename("y_imputed")

    diagnostics = {
        **attempt_log[-1], "nobs": len(y), "observed_count": int(y.notna().sum()),
        "imputed_count": int(y.isna().sum()), "llf": float(selected_result.llf),
        "aic": float(selected_result.aic), "bic": float(selected_result.bic),
    }

    return y_imputed, smoothed_signal, selected_result, diagnostics


# --- Detector iterativo de outliers por intervenção (AO, LS e TC), lógica do tsoutliers::tso ---

# Funções auxiliares para detectar e corrigir intervenções atípicas

OUTLIER_TYPES = ("AO", "LS", "TC")
OUTLIER_DELTA = 0.7
OUTLIER_MAX_ITERATIONS = 10
AUXILIARY_ORDERS = [(p, d, q) for d in (0, 1) for p in range(4) for q in range(4)]


def tso_critical_value(n):
    if n <= 50:
        return 3.0
    if n >= 450:
        return 4.0
    return round(3 + 0.0025 * (n - 50), 2)


def intervention_effect(n, index, kind, delta=0.7):
    effect = np.zeros(n, dtype="float64")
    if kind == "AO":
        effect[index] = 1.0
    elif kind == "LS":
        effect[index:] = 1.0
    elif kind == "TC":
        effect[index:] = delta ** np.arange(n - index)
    else:
        raise ValueError(f"Tipo desconhecido: {kind}")
    return effect


def intervention_matrix(n, interventions):
    if not interventions:
        return None

    return pd.DataFrame({
        item["name"]: intervention_effect(n, item["index"], item["type"], item["delta"])
        for item in interventions
    })


def fit_auxiliary_order(y, order, exog=None, maxiter=400):

    trend = "c" if order[1] == 0 else "n"
    attempts = []

    for attempt, method in enumerate(("lbfgs", "powell"), start=1):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = SARIMAX(
                    np.asarray(y, dtype="float64"), exog=exog, order=order,
                    seasonal_order=(0, 0, 0, 0), trend=trend,
                    simple_differencing=True, enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                result = model.fit(method=method, maxiter=maxiter, disp=False)

            converged = bool(result.mle_retvals.get("converged", True))
            finite = bool(np.isfinite(result.params).all() and np.isfinite(result.bic))

            attempts.append({"attempt": attempt, "optimizer": method, "converged": converged, "finite": finite})
            if converged and finite:
                return result, attempts

        except Exception as exc:
            attempts.append({"attempt": attempt, "optimizer": method, "converged": False, "finite": False, "error": str(exc)})
    return None, attempts


def select_auxiliary_arima(y, exog=None, orders=AUXILIARY_ORDERS):
    records, fitted = [], []

    for order in orders:
        result, attempts = fit_auxiliary_order(y, order, exog=exog)
        records.extend({"order": str(order), **item} for item in attempts)
        if result is not None:
            fitted.append((float(result.bic), order, result))

    if not fitted:
        raise RuntimeError("Nenhum ARIMA auxiliar convergiu.")
    bic, order, result = min(fitted, key=lambda item: item[0])

    return order, result, bic, records


def candidate_score(result, order, effect):

    transformed = np.diff(effect, n=order[1]) if order[1] else effect.copy()
    params = pd.Series(np.asarray(result.params), index=result.param_names)

    ar_filter = np.r_[1.0, [-params.get(f"ar.L{i}", 0.0) for i in range(1, order[0] + 1)]]
    ma_filter = np.r_[1.0, [params.get(f"ma.L{i}", 0.0) for i in range(1, order[2] + 1)]]

    filtered = lfilter(ar_filter, ma_filter, transformed)
    residuals = np.asarray(result.resid, dtype="float64")
    size = min(len(filtered), len(residuals))
    burn = max(order[0], order[2], 1)

    filtered, residuals = filtered[:size][burn:], residuals[:size][burn:]
    valid = np.isfinite(filtered) & np.isfinite(residuals)
    filtered, residuals = filtered[valid], residuals[valid]
    denominator = float(filtered @ filtered)

    sigma = float(1.483 * np.median(np.abs(residuals - np.median(residuals))))
    if denominator <= 1e-12 or not np.isfinite(sigma) or sigma <= 1e-12:
        return np.nan, np.nan

    coefficient = float((filtered @ residuals) / denominator)
    return coefficient, float(coefficient * np.sqrt(denominator) / sigma)


def best_intervention(result, order, n, occupied, delta=0.7):

    candidates = []

    for index in range(n):
        if index in occupied:
            continue
        same_date = []

        for kind in OUTLIER_TYPES:
            coefficient, tstat = candidate_score(result, order, intervention_effect(n, index, kind, delta))
            if np.isfinite(tstat):
                same_date.append({"type": kind, "index": index, "screening_coefficient": coefficient, "screening_tstat": tstat})
        if same_date:
            candidates.append(max(same_date, key=lambda item: abs(item["screening_tstat"])))

    return max(candidates, key=lambda item: abs(item["screening_tstat"])) if candidates else None


def joint_statistics(result, order, y, interventions):

    if not interventions:
        return []

    params = pd.Series(np.asarray(result.params), index=result.param_names)
    ar_filter = np.r_[1.0, [-params.get(f"ar.L{i}", 0.0) for i in range(1, order[0] + 1)]]
    ma_filter = np.r_[1.0, [params.get(f"ma.L{i}", 0.0) for i in range(1, order[2] + 1)]]

    effects = intervention_matrix(len(y), interventions)
    y_values = np.asarray(y, dtype="float64")
    y_diff = np.diff(y_values, n=order[1]) if order[1] else y_values
    y_filtered = lfilter(ar_filter, ma_filter, y_diff)
    columns = []

    if order[1] == 0:
        columns.append(lfilter(ar_filter, ma_filter, np.ones(len(y))))

    for name in effects:
        values = effects[name].to_numpy()
        values = np.diff(values, n=order[1]) if order[1] else values
        columns.append(lfilter(ar_filter, ma_filter, values))

    design = np.column_stack(columns)
    burn = max(order[0], order[2], 1)

    y_filtered, design = y_filtered[burn:], design[burn:]
    valid = np.isfinite(y_filtered) & np.isfinite(design).all(axis=1)
    y_filtered, design = y_filtered[valid], design[valid]

    beta = np.linalg.lstsq(design, y_filtered, rcond=None)[0]
    residuals = y_filtered - design @ beta
    sigma = float(1.483 * np.median(np.abs(residuals - np.median(residuals))))
    covariance = sigma ** 2 * np.linalg.pinv(design.T @ design)

    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    offset = 1 if order[1] == 0 else 0

    return [{**item, "coefficient": float(beta[offset + index]), "tstat": float(beta[offset + index] / errors[offset + index])} for index, item in enumerate(interventions)]


def detect_iterative_interventions(y, delta=0.7, max_iterations=10, orders=AUXILIARY_ORDERS):
    y = pd.Series(y, index=y.index, dtype="float64")
    if y.isna().any() or not np.isfinite(y).all():
        raise ValueError("A deteccao exige uma serie imputada e finita.")
    n, cval = len(y), tso_critical_value(len(y))
    interventions, selection_log, arima_log = [], [], []
    stop_reason = "max_iterations"

    order, result, bic, trials = select_auxiliary_arima(y, orders=orders)
    arima_log.extend({"stage": "selection", "iteration": 0, **item} for item in trials)

    for iteration in range(1, max_iterations + 1):
        exog = intervention_matrix(n, interventions)
        result, trials = fit_auxiliary_order(y, order, exog=exog)
        if result is None:
            raise RuntimeError(f"ARIMA auxiliar {order} nao convergiu no reajuste.")
        bic = float(result.bic)
        arima_log.extend({"stage": "screening", "iteration": iteration, **item} for item in trials)
        candidate = best_intervention(result, order, n, {item["index"] for item in interventions}, delta)
        if candidate is None or abs(candidate["screening_tstat"]) <= cval:
            stop_reason = "no_significant_candidate"
            break
        candidate.update({"name": f"outlier_{len(interventions) + 1:02d}", "delta": delta, "detected_iteration": iteration, "screening_order": str(order), "screening_bic": bic, "cval": cval})
        interventions.append(candidate)
        selection_log.append(candidate.copy())

    discarded = []
    while interventions:
        exog = intervention_matrix(n, interventions)
        result, trials = fit_auxiliary_order(y, order, exog=exog)

        if result is None:
            raise RuntimeError(f"ARIMA auxiliar {order} nao convergiu no reajuste.")

        bic = float(result.bic)
        arima_log.extend({"stage": "joint", "iteration": len(discarded) + 1, **item} for item in trials)
        joint = joint_statistics(result, order, y, interventions)
        weakest = min(joint, key=lambda item: abs(item["tstat"]) if np.isfinite(item["tstat"]) else -np.inf)

        if np.isfinite(weakest["tstat"]) and abs(weakest["tstat"]) > cval:
            interventions = joint
            break

        discarded.append(weakest)
        interventions = [item for item in interventions if item["name"] != weakest["name"]]

    exog = intervention_matrix(n, interventions)
    result, trials = fit_auxiliary_order(y, order, exog=exog)

    if result is None:
        raise RuntimeError(f"ARIMA auxiliar {order} nao convergiu no ajuste final.")

    bic = float(result.bic)
    arima_log.extend({"stage": "final", "iteration": 1, **item} for item in trials)
    interventions = joint_statistics(result, order, y, interventions) if interventions else []
    effects = np.zeros(n, dtype="float64")

    for item in interventions:
        effects += item["coefficient"] * intervention_effect(n, item["index"], item["type"], delta)

    adjusted = pd.Series(y.to_numpy() - effects, index=y.index, name="y_adjusted")
    outliers = pd.DataFrame(interventions)

    if not outliers.empty:
        outliers["date"] = y.index[outliers["index"].astype(int)]
        outliers["position"] = outliers["index"].astype(int) + 1
        outliers = outliers.sort_values("index").reset_index(drop=True)

    diagnostics = {
        "nobs": n, "cval": cval, "delta": delta, "max_iterations": max_iterations,
        "detected_count": len(selection_log), "retained_count": len(interventions),
        "discarded_count": len(discarded), "stop_reason": stop_reason,
        "final_order": str(order), "final_bic": float(bic),
        "converged": bool(result.mle_retvals.get("converged", True)),
    }

    return {
        "adjusted": adjusted, "effects": pd.Series(effects, index=y.index, name="outlier_effect"),
        "outliers": outliers, "diagnostics": diagnostics,
        "selection_log": pd.DataFrame(selection_log), "discarded": pd.DataFrame(discarded),
        "arima_log": pd.DataFrame(arima_log), "result": result,
    }


# --- Origens móveis (rolling-origin com janela expansiva) ---

# Cria as origens de avaliação com janela de treino expansiva


def build_expanding_origins(index, max_horizon=18, min_horizon=2):
    index = pd.DatetimeIndex(index)
    n_total = len(index)
    first_train_size = n_total - max_horizon
    last_train_size = n_total - min_horizon
    origin_records = []
    position_records = []

    for origin_id, train_size in enumerate(
        range(first_train_size, last_train_size + 1), start=1):

        forecast_length = n_total - train_size
        test_dates = index[train_size:]
        origin_records.append({
            "origin": origin_id,
            "train_size": train_size,
            "train_start": index[0],
            "train_end": index[train_size - 1],
            "forecast_length": forecast_length,
            "forecast_start": test_dates[0],
            "forecast_end": test_dates[-1],
        })

        for lead, target_date in enumerate(test_dates, start=1):
            position_records.append({
                "origin": origin_id,
                "train_size": train_size,
                "forecast_length": forecast_length,
                "lead": lead,
                "target_date": target_date,
            })

    return pd.DataFrame(origin_records), pd.DataFrame(position_records)


# --- Métricas e avaliação por origem ---

def mape_per_origin(origin_positions, y_pred_col="y_pred"):
    eligible = origin_positions.loc[origin_positions["eligible_mape"]].dropna(subset=[y_pred_col])
    if eligible.empty:
        return np.nan
    pct_error = (eligible["y_raw"] - eligible[y_pred_col]).abs() / eligible["y_raw"].abs()
    return float(pct_error.mean() * 100)


MIN_VALID_INTERNAL_ORIGINS = 5


def evaluate_internal_config(forecast_fn, series, origins_df, positions_df, min_valid_origins=MIN_VALID_INTERNAL_ORIGINS, max_retries=1):
    """Avalia uma configuração em cada origem interna e resume MdMAPE e MAE."""
    all_positions = []
    origin_mapes = []
    for origin_row in origins_df.itertuples(index=False):
        train = series.iloc[: origin_row.train_size]
        horizon = origin_row.forecast_length
        forecasts = None
        for _ in range(max_retries + 1):
            try:
                candidate = forecast_fn(train, horizon)
                if len(candidate) == horizon and np.all(np.isfinite(candidate)):
                    forecasts = candidate
                    break
            except Exception:
                forecasts = None
        origin_positions = positions_df.loc[positions_df["origin"] == origin_row.origin].sort_values("lead").copy()
        origin_positions["y_pred"] = np.nan if forecasts is None else np.asarray(forecasts, dtype="float64")
        all_positions.append(origin_positions)
        origin_mapes.append(mape_per_origin(origin_positions))

    predictions_df = pd.concat(all_positions, ignore_index=True)
    valid_mapes = [m for m in origin_mapes if np.isfinite(m)]
    mdmape = float(np.median(valid_mapes)) if len(valid_mapes) >= min_valid_origins else np.inf
    eligible_all = predictions_df.loc[predictions_df["eligible_mae_rmse"]].dropna(subset=["y_pred"])
    mae = float((eligible_all["y_raw"] - eligible_all["y_pred"]).abs().mean()) if not eligible_all.empty else np.inf
    return {"mdmape": mdmape, "mae": mae, "valid_origins": len(valid_mapes), "predictions": predictions_df}


def error_by_lead(predictions_df):
    eligible = predictions_df.loc[predictions_df["eligible_mape"]].dropna(subset=["y_pred"])
    pct_error = (eligible["y_raw"] - eligible["y_pred"]).abs() / eligible["y_raw"].abs() * 100
    grouped = eligible.assign(pct_error=pct_error).groupby("lead")
    return pd.DataFrame({"mape": grouped["pct_error"].mean(), "n_origens": grouped["pct_error"].size()})


def origin_error_table(predictions_by_model):
    rows = []
    for model_name, frame in predictions_by_model.items():
        for origin, group in frame.groupby("origin"):
            eligible = group.loc[group["eligible_mape"]].dropna(subset=["y_pred"])
            if eligible.empty:
                continue
            ape = (eligible["y_raw"] - eligible["y_pred"]).abs() / eligible["y_raw"].abs() * 100
            rows.append({"model": model_name, "origin": int(origin), "mape": float(ape.mean())})
    return pd.DataFrame(rows)


def dunn_bonferroni(errors):
    groups = list(errors["model"].drop_duplicates())
    values = errors["mape"].to_numpy(float)
    ranks = rankdata(values)
    n = len(values)
    _, counts = np.unique(values, return_counts=True)
    tie = 1 - np.sum(counts ** 3 - counts) / (n ** 3 - n) if n > 1 else 1
    ranked = errors.copy()
    ranked["rank"] = ranks
    rows = []
    m = len(groups) * (len(groups) - 1) // 2
    for i, left in enumerate(groups):
        for right in groups[i + 1:]:
            a = ranked.loc[ranked["model"].eq(left), "rank"]
            b = ranked.loc[ranked["model"].eq(right), "rank"]
            variance = n * (n + 1) / 12 * tie * (1 / len(a) + 1 / len(b))
            z = (a.mean() - b.mean()) / np.sqrt(variance)
            p = 2 * normal_distribution.sf(abs(z))
            rows.append({"model_a": left, "model_b": right, "z": float(z), "p_raw": float(p), "p_bonferroni": float(min(1, p * m))})
    return pd.DataFrame(rows)


def compare_models_statistically(predictions_by_model):
    errors = origin_error_table(predictions_by_model)
    grouped = [g["mape"].to_numpy() for _, g in errors.groupby("model")]
    kw = kruskal(*grouped)
    pivot = errors.pivot(index="origin", columns="model", values="mape")
    paired = []
    models_list = list(pivot.columns)
    for i, left in enumerate(models_list):
        for right in models_list[i + 1:]:
            pair = pivot[[left, right]].dropna()
            if len(pair) < 2 or np.allclose(pair[left], pair[right]):
                stat, pval = np.nan, np.nan
            else:
                stat, pval = wilcoxon(pair[left], pair[right])
            paired.append({"model_a": left, "model_b": right, "n_origens": len(pair), "wilcoxon_statistic": stat, "wilcoxon_p": pval})
    return {
        "origin_errors": errors,
        "kruskal_wallis": {"statistic": float(kw.statistic), "p_value": float(kw.pvalue)},
        "dunn_bonferroni": dunn_bonferroni(errors),
        "wilcoxon_paired_sensitivity": pd.DataFrame(paired),
    }


def summarize_external_predictions(predictions_df, min_valid_origins, naive_mae_decision):
    origin_mapes = [mape_per_origin(group) for _, group in predictions_df.groupby("origin")]
    valid_mapes = [m for m in origin_mapes if np.isfinite(m)]
    mdmape = float(np.median(valid_mapes)) if len(valid_mapes) >= min_valid_origins else np.inf

    eligible_all = predictions_df.loc[predictions_df["eligible_mae_rmse"]].dropna(subset=["y_pred"])
    if eligible_all.empty:
        return {"mdmape": mdmape, "mae": np.inf, "rmse": np.inf, "mae_mediano_origem": np.inf,
                "rmse_mediano_origem": np.inf, "mase": np.inf, "smape": np.inf, "origens_validas": len(valid_mapes)}

    errors = eligible_all["y_raw"] - eligible_all["y_pred"]
    mae = float(errors.abs().mean())
    rmse = float(np.sqrt((errors ** 2).mean()))
    mae_by_origin = eligible_all.assign(err=errors.abs()).groupby("origin")["err"].mean()
    rmse_by_origin = eligible_all.assign(sq=errors ** 2).groupby("origin")["sq"].mean().pow(0.5)
    smape_vals = 2 * errors.abs() / (eligible_all["y_raw"].abs() + eligible_all["y_pred"].abs())

    return {
        "mdmape": mdmape,
        "mae": mae,
        "rmse": rmse,
        "mae_mediano_origem": float(mae_by_origin.median()),
        "rmse_mediano_origem": float(rmse_by_origin.median()),
        "mase": mae / naive_mae_decision if naive_mae_decision > 0 else np.inf,
        "smape": float(smape_vals.mean() * 100),
        "origens_validas": len(valid_mapes),
    }


# --- Estacionariedade (ADF e KPSS) ---

MAX_REGULAR_DIFFERENCE = 2
STATIONARITY_ALPHA = 0.05


def apply_differences(series, d=0):
    transformed = series.astype("float64").copy()
    for _ in range(d):
        transformed = transformed.diff().dropna()
    return transformed


def stationarity_tests(series, label):
    values = pd.Series(series).dropna().astype("float64")
    result = {"label": label, "nobs": len(values)}

    try:
        adf_stat, adf_p, adf_lags, adf_nobs, _, _ = adfuller(values, autolag="AIC", regression="c")
        result.update(adf_stat=adf_stat, adf_p=adf_p, adf_lags=adf_lags, adf_nobs=adf_nobs)
    except Exception as exc:
        result.update(adf_stat=np.nan, adf_p=np.nan, adf_lags=np.nan, adf_nobs=np.nan, adf_error=str(exc))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_p, kpss_lags, _ = kpss(values, regression="c", nlags="auto")
        result.update(kpss_stat=kpss_stat, kpss_p=kpss_p, kpss_lags=kpss_lags)
    except Exception as exc:
        result.update(kpss_stat=np.nan, kpss_p=np.nan, kpss_lags=np.nan, kpss_error=str(exc))

    result["adf_rejects_unit_root"] = bool(np.isfinite(result["adf_p"]) and result["adf_p"] <= STATIONARITY_ALPHA)
    result["kpss_does_not_reject_stationarity"] = bool(np.isfinite(result["kpss_p"]) and result["kpss_p"] > STATIONARITY_ALPHA)
    result["stationary_consensus"] = result["adf_rejects_unit_root"] and result["kpss_does_not_reject_stationarity"]

    if len(values) > 2:
        result["acf1"] = float(values.autocorr(lag=1))
        result["variance"] = float(values.var(ddof=1))
    else:
        result["acf1"], result["variance"] = np.nan, np.nan
    result["overdifference_warning"] = bool(np.isfinite(result["acf1"]) and result["acf1"] < -0.50)
    return result

