"""Braço univariado: diagnósticos, ajuste interno de hiperparâmetros e backtest externo com origem móvel.

Sete modelos (Naive, ETS, ARIMA, KNN, NNAR, LSTM e N-HiTS) sobre a série de rendimento de milho de Rio Verde.
As decisões (estacionariedade, defasagens, ordem do ARIMA, hiperparâmetros) usam só os 39 primeiros anos,
a janela de treino da primeira origem externa. Depois, a configuração fica fixa e só os coeficientes são
reestimados em cada uma das 13 origens externas (horizontes de 13 a 1 ano).

Uso: python univariado.py   (depois de preparar_serie.py). Grava resultados/univ_*.csv e univ_diagnosticos.json.
"""

from __future__ import annotations

import contextlib
import json
import warnings
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf, pacf

from base import (
    MAX_REGULAR_DIFFERENCE, apply_differences, build_expanding_origins,
    compare_models_statistically, error_by_lead, evaluate_internal_config, fit_auxiliary_order,
    stationarity_tests, summarize_external_predictions,
)
from modelos import (
    NETWORK_SEEDS, congelados, make_ets_forecast_fn, make_knn_forecast_fn, make_lstm_forecast_fn, make_nhits_forecast_fn,
    make_nnar_forecast_fn, na_diferenca,
)

RAIZ = Path(__file__).parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"

MAX_HORIZON, MIN_HORIZON = 13, 1            # backtest externo: 13 origens
INTERNAL_MAX_HORIZON, INTERNAL_MIN_HORIZON = 6, 1  # ajuste interno: 6 origens
ETS_CANDIDATES = [
    {"trend": None, "damped_trend": False, "label": "nível (SES)"},
    {"trend": "add", "damped_trend": False, "label": "nível + tendência"},
    {"trend": "add", "damped_trend": True, "label": "nível + tendência amortecida"},
]
KNN_GRID = [{"k": k, "weights": w} for k in (1, 2, 3, 5, 7, 9) for w in ("uniform", "distance")]
LAGS_GRID = [(1,), (1, 2), (1, 2, 3)]  # defasagens candidatas, até onde 39 pontos sustentam
NNAR_HIDDEN_GRID = (1, 2, 3)
LSTM_LR_GRID = (1e-2, 1e-3, 1e-4)
NHITS_LR_GRID = (1e-2, 1e-3, 1e-4)


def com_posicoes(origins, positions, serie):
    """Anexa o valor observado (y_raw) e as flags de elegibilidade às posições origem-horizonte."""
    base_y = serie.reset_index()[["date", "y_raw"]].assign(eligible_mae_rmse=True, eligible_mape=True)
    return positions.merge(base_y, left_on="target_date", right_on="date", how="left", validate="many_to_one").drop(columns="date")


def diagnosticos(decisao: pd.Series) -> dict:
    """Estacionariedade, defasagens (ACF/PACF), ETS por AIC, ARIMA por AICc e Ljung-Box, na série de decisão."""
    diag: dict = {}
    grade = []
    series_d = {}
    for d in range(MAX_REGULAR_DIFFERENCE + 1):
        t = apply_differences(decisao, d=d)
        series_d[d] = t
        grade.append({**stationarity_tests(t, f"d={d}"), "d": d, "observations_lost": len(decisao) - len(t)})
    grade = pd.DataFrame(grade)
    grade.to_csv(RESULTADOS / "univ_estacionariedade.csv", index=False)
    ok = grade[grade["stationary_consensus"]]
    if not ok.empty:
        sem_aviso = ok[~ok["overdifference_warning"]]
        escolhido = (sem_aviso if not sem_aviso.empty else ok).sort_values(["observations_lost", "d"]).iloc[0]
        d_sel = int(escolhido["d"])
    else:
        d_sel = int(grade.sort_values(["observations_lost", "d"]).iloc[0]["d"])
    diag["diferenciacao_d"] = d_sel

    s = series_d[d_sel]
    max_lag = max(1, min(15, len(s) // 3))
    pac = pacf(s, nlags=max_lag, method="ywm")
    ac = acf(s, nlags=max_lag, fft=False)
    limite = 1.96 / np.sqrt(len(s))
    sig_pacf = [k for k in range(1, max_lag + 1) if abs(pac[k]) > limite]
    sig_acf = [k for k in range(1, max_lag + 1) if abs(ac[k]) > limite]
    ranking = sorted(sig_pacf, key=lambda k: abs(pac[k]), reverse=True)
    diag["lags_acf_significativos"] = sig_acf
    diag["lags_pacf_significativos"] = sig_pacf
    diag["lags_candidatos"] = sorted(set([1] + ranking[:4]))

    serie39 = decisao.asfreq("YS")
    ets = []
    for c in ETS_CANDIDATES:
        f = ExponentialSmoothing(serie39, trend=c["trend"], damped_trend=c["damped_trend"], seasonal=None, initialization_method="estimated").fit(optimized=True)
        ets.append({"label": c["label"], "aic": float(f.aic), "aicc": float(f.aicc), "bic": float(f.bic), "sse": float(f.sse), "_fit": f})
    melhor = min(ets, key=lambda r: r["aic"])
    diag["ets_aic"] = [{k: v for k, v in r.items() if k != "_fit"} for r in ets]
    diag["ets_aic_escolhido"] = melhor["label"]
    ets_fit = melhor["_fit"]

    trace = StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(trace):
            auto = pm.auto_arima(
                serie39.to_numpy(dtype="float64"), start_p=0, start_q=0, max_p=3, max_q=3, max_d=1,
                seasonal=False, stationary=False, information_criterion="aicc", stepwise=True,
                suppress_warnings=True, error_action="ignore", trace=True,
            )
    order = tuple(int(x) for x in auto.order)
    diag["arima_ordem"] = list(order)
    res, _ = fit_auxiliary_order(serie39, order, exog=None)
    if res is None:
        raise RuntimeError(f"ARIMA{order} não convergiu")
    diag["arima_aicc"] = float(res.aicc)
    fitted = np.asarray(res.fittedvalues, dtype="float64")
    datas = serie39.index[-len(fitted):]
    nivel = pd.Series(fitted, index=datas) if order[1] == 0 else pd.Series(serie39.shift(1).loc[datas].to_numpy() + fitted, index=datas)
    resid = (serie39.loc[nivel.index] - nivel)
    lag_lb = max(1, min(10, len(resid) // 4))
    lb = acorr_ljungbox(resid, lags=[lag_lb], return_df=True)
    diag["ljung_box"] = {"lag": lag_lb, "estatistica": float(lb["lb_stat"].iloc[0]), "p_valor": float(lb["lb_pvalue"].iloc[0])}
    diag["mae_dentro_da_amostra"] = {
        "Naive": float(serie39.diff().dropna().abs().mean()),
        "ETS (AIC)": float((serie39 - ets_fit.fittedvalues).abs().mean()),
        f"ARIMA{order}": float(resid.abs().mean()),
    }
    return diag


def ajuste_interno(decisao: pd.Series, serie: pd.DataFrame, d: int) -> dict:
    """Escolhe representação, defasagens e hiperparâmetros de cada modelo por MdMAPE (MAE desempata) em 6 origens internas.

    Só a janela de decisão (39 anos) entra aqui. Duas rodadas: uma grade grossa e um refinamento local em volta do
    vencedor (taxa de aprendizado, número de neurônios), para o ótimo não ficar preso na borda da grade.
    """
    serie39 = decisao.asfreq("YS")
    origens, pos_raw = build_expanding_origins(serie39.index, max_horizon=INTERNAL_MAX_HORIZON, min_horizon=INTERNAL_MIN_HORIZON)
    posicoes = com_posicoes(origens, pos_raw, serie)
    rep = na_diferenca if d == 1 else (lambda f: f)

    def avaliar(nome, candidatos, fabrica, rodada):
        linhas = []
        for c in candidatos:
            m = evaluate_internal_config(fabrica(c), serie39, origens, posicoes)
            linhas.append({**{k: (",".join(map(str, v)) if isinstance(v, tuple) else v) for k, v in c.items()},
                           "mdmape": m["mdmape"], "mae": m["mae"], "origens_validas": m["valid_origins"], "rodada": rodada})
            print(f"  {nome} r{rodada} {c}: MdMAPE={m['mdmape']:.2f}", flush=True)
        return linhas

    def finalizar(nome, linhas):
        df = pd.DataFrame(linhas).sort_values(["mdmape", "mae"]).reset_index(drop=True)
        df.to_csv(RESULTADOS / f"univ_ajuste_{nome}.csv", index=False)
        return df.iloc[0]

    def lags_de(v):
        return [int(x) for x in str(v).split(",")]

    cfg = {}
    ets = avaliar("ets", ETS_CANDIDATES, lambda c: make_ets_forecast_fn(c["trend"], c["damped_trend"]), 1)
    melhor = finalizar("ets", ets)
    cfg["ETS"] = {"trend": None if pd.isna(melhor["trend"]) else melhor["trend"], "damped_trend": bool(melhor["damped_trend"])}

    knn = avaliar("knn", [{"lags": l, **c} for l in LAGS_GRID for c in KNN_GRID],
                  lambda c: rep(make_knn_forecast_fn(c["k"], c["weights"], lags=list(c["lags"]))), 1)
    melhor = finalizar("knn", knn)
    cfg["KNN"] = {"k": int(melhor["k"]), "weights": melhor["weights"], "lags": lags_de(melhor["lags"])}

    fab_nnar = lambda c: rep(make_nnar_forecast_fn(c["hidden_size"], lags=list(c["lags"])))
    nnar = avaliar("nnar", [{"lags": l, "hidden_size": h} for l in LAGS_GRID for h in NNAR_HIDDEN_GRID], fab_nnar, 1)
    melhor = finalizar("nnar", nnar)
    if int(melhor["hidden_size"]) == max(NNAR_HIDDEN_GRID):  # ótimo na borda: abre a vizinhança
        nnar += avaliar("nnar", [{"lags": tuple(lags_de(melhor["lags"])), "hidden_size": h} for h in (4, 5)], fab_nnar, 2)
        melhor = finalizar("nnar", nnar)
    cfg["NNAR"] = {"hidden_size": int(melhor["hidden_size"]), "lags": lags_de(melhor["lags"])}

    fab_lstm = lambda c: rep(make_lstm_forecast_fn(c["learning_rate"], c["window"]))
    lstm = avaliar("lstm", [{"window": w, "learning_rate": lr} for w in (1, 2, 3) for lr in LSTM_LR_GRID], fab_lstm, 1)
    melhor = finalizar("lstm", lstm)
    lstm += avaliar("lstm", [{"window": int(melhor["window"]), "learning_rate": lr} for lr in (melhor["learning_rate"] * 3, melhor["learning_rate"] / 3)], fab_lstm, 2)
    melhor = finalizar("lstm", lstm)
    cfg["LSTM"] = {"learning_rate": float(melhor["learning_rate"]), "window": int(melhor["window"])}

    fab_nhits = lambda c: rep(make_nhits_forecast_fn(c["input_size"], c["learning_rate"]))
    nhits = avaliar("nhits", [{"input_size": i, "learning_rate": lr} for i in (1, 2, 3) for lr in NHITS_LR_GRID], fab_nhits, 1)
    melhor = finalizar("nhits", nhits)
    nhits += avaliar("nhits", [{"input_size": int(melhor["input_size"]), "learning_rate": lr} for lr in (melhor["learning_rate"] * 3, melhor["learning_rate"] / 3)], fab_nhits, 2)
    melhor = finalizar("nhits", nhits)
    cfg["N-HiTS"] = {"input_size": int(melhor["input_size"]), "learning_rate": float(melhor["learning_rate"])}
    return cfg


def backtest_externo(serie: pd.DataFrame, fns: dict, origens, posicoes) -> dict:
    """Reajusta cada modelo em cada origem externa; um modelo só entra no ranking se todas as origens forem válidas."""
    previsoes = {}
    for nome, fn in fns.items():
        print(f"backtest externo: {nome}", flush=True)
        todas = []
        for o in origens.itertuples(index=False):
            treino = serie["y_raw"].iloc[: o.train_size].asfreq("YS")
            h = o.forecast_length
            prev = None
            for _ in range(2):  # uma nova tentativa em caso de falha numérica
                try:
                    cand = fn(treino, h)
                    if len(cand) == h and np.all(np.isfinite(cand)):
                        prev = cand
                        break
                except Exception:  # noqa: BLE001
                    prev = None
            p = posicoes.loc[posicoes["origin"] == o.origin].sort_values("lead").copy()
            p["y_pred"] = np.nan if prev is None else np.asarray(prev, dtype="float64")
            todas.append(p)
        previsoes[nome] = pd.concat(todas, ignore_index=True)
    return previsoes


def main() -> None:
    warnings.filterwarnings("ignore")
    RESULTADOS.mkdir(exist_ok=True)
    serie = pd.read_csv(DADOS / "serie_rendimento.csv", index_col="date", parse_dates=True)
    origens, pos_raw = build_expanding_origins(serie.index, max_horizon=MAX_HORIZON, min_horizon=MIN_HORIZON)
    posicoes = com_posicoes(origens, pos_raw, serie)
    origens.to_csv(RESULTADOS / "univ_origens.csv", index=False)

    n_decisao = int(origens.loc[origens["origin"] == 1, "train_size"].iloc[0])
    decisao = serie["y_raw"].iloc[:n_decisao]
    print(f"série de decisão: {decisao.index.min():%Y} a {decisao.index.max():%Y} ({len(decisao)} anos)")

    diag = diagnosticos(decisao)
    print("diagnósticos:", json.dumps(diag, ensure_ascii=False)[:600])
    d = diag["diferenciacao_d"]
    diag["representacao_modelos_de_aprendizado"] = "diferença anual" if d == 1 else "nível"
    cfg = ajuste_interno(decisao, serie, d)
    diag["configuracoes_congeladas"] = cfg
    fns = congelados(diag)
    previsoes = backtest_externo(serie, fns, origens, posicoes)
    pd.concat({m: p for m, p in previsoes.items()}, names=["modelo"]).reset_index(level=0).to_csv(RESULTADOS / "univ_previsoes_externas.csv", index=False)

    naive_mae = diag["mae_dentro_da_amostra"]["Naive"]
    ranking = pd.DataFrame({m: summarize_external_predictions(p, len(origens), naive_mae) for m, p in previsoes.items()}).T
    ranking["elegivel_ranking_principal"] = ranking["origens_validas"] >= len(origens)
    ranking = ranking.sort_values(["elegivel_ranking_principal", "mdmape"], ascending=[False, True])
    ranking.to_csv(RESULTADOS / "univ_ranking.csv")
    print(ranking.round(4).to_string())

    por_lead = pd.concat({m: error_by_lead(p) for m, p in previsoes.items()}, names=["modelo"])
    por_lead.to_csv(RESULTADOS / "univ_erro_por_horizonte.csv")

    est = compare_models_statistically(previsoes)
    est["origin_errors"].to_csv(RESULTADOS / "univ_erro_por_origem.csv", index=False)
    est["dunn_bonferroni"].to_csv(RESULTADOS / "univ_dunn_bonferroni.csv", index=False)
    est["wilcoxon_paired_sensitivity"].to_csv(RESULTADOS / "univ_wilcoxon.csv", index=False)
    diag["kruskal_wallis"] = est["kruskal_wallis"]
    diag["sementes_redes"] = list(NETWORK_SEEDS)
    (RESULTADOS / "univ_diagnosticos.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Kruskal-Wallis:", est["kruskal_wallis"])
    print("pronto, resultados em", RESULTADOS)


if __name__ == "__main__":
    main()
