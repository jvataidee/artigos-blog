"""AutoHybTS como eixo do projeto: o procedimento inteiro refeito em cada origem, nos mesmos alvos dos outros modelos.

Protocolo (horizonte de 1 ano, 7 origens por camada, o número da regra de aceite calibrada da biblioteca):
1. `selado`: busca e seleção com 1974 a 2012 e teste selado de 2013 a 2025, com o campeão de 2012 congelado.
2. `rolante`: para cada ano de origem (2011 a 2025), busca, seleção e reajuste só com as safras até a origem, e previsão
   de 1 e de 2 anos à frente. O de 2 anos é o que se tem em setembro, porque a PAM da última safra ainda não saiu.
   Roda com todas as famílias e só com modelos individuais (ablação).
3. `exogenas`: série desde 1985 (início da NASA POWER), com e sem clima e ENSO de abril e maio, conhecidos no fim de maio
   (defasagem 0), com a escolha de variáveis e a regra de aceite da própria biblioteca.

Uso: python autohybts_projeto.py [selado|aninhada|rolante|exogenas|fixo] [--origens 2012]   (grava resultados/ahp_*.csv)
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd
from autohybts import AutoHybridExperiment

RAIZ = Path(__file__).parent
DADOS, RESULTADOS = RAIZ / "dados", RAIZ / "resultados"
SEMENTE, TESTE = 42, 13
LAGS = ["linear", "ridge_regression", "lasso_regression", "knn", "svm", "random_forest", "extra_trees_regressor", "mlp"]
BASES = ["naive", "random_walk_drift", "historic_average", "window_average", "arima", "exponential_smoothing", *LAGS]
CORRETORES = ["linear", "knn", "svm", "random_forest", "exponential_smoothing_sequence"]
TODAS = ("standalone", "residual", "multistage", "decomposition", "combination", "ensemble")
GRADES = {m: [{"lags": n} for n in (1, 2, 3)] for m in LAGS} | {
    "exponential_smoothing": [{"trend": True}, {"trend": True, "damped": True}, {"trend": False}],
    "window_average": [{"window": 3}, {"window": 5}]}
RV = 5218805


def experimento(teste: int, fold: int | str = 7, **extra) -> AutoHybridExperiment:
    return AutoHybridExperiment(fh=1, session_id=SEMENTE, test_size=teste, fold=fold, variant="A", seasonal_period=1, budget="medium",
                                base_models=BASES, base_params=GRADES, correctors=CORRETORES, residual_windows=[1, 2, 3], alphas=[0.5, 1.0],
                                differencing="auto", differencing_test="kpss", n_jobs=1, **extra)


def serie() -> pd.Series:
    return pd.read_csv(DADOS / "serie_rendimento.csv", index_col="date", parse_dates=True)["y_raw"].asfreq("YS")


def duas_previsoes(exp, candidato) -> tuple[float, float]:
    v = valores(exp.predict_model(exp.finalize_model(candidato), fh=2))
    return v[0], v[1]


def valores(resultado) -> list[float]:
    p = resultado.predictions
    col = p.select_dtypes("number").columns[-1] if isinstance(p, pd.DataFrame) else None
    return [float(v) for v in (p[col] if col else p)]


def selado(y: pd.Series) -> None:
    exp = experimento(TESTE).fit(y)
    print("origens por camada:", exp.fold_, "| séries de desenvolvimento:", len(exp.history_), flush=True)
    res = exp.compare_models(include=TODAS)
    res.leaderboard.to_csv(RESULTADOS / "ahp_selado_ranking.csv", index=False)
    res.decisions.to_csv(RESULTADOS / "ahp_selado_decisoes.csv", index=False)
    r = res.leaderboard
    est = r.groupby("strategy").agg(candidatas=("name", "size"), avaliadas=("MASE", "count"), melhor=("MASE", "min"), mediana=("MASE", "median"))
    est.to_csv(RESULTADOS / "ahp_selado_estrategias.csv")
    print(est.round(3), "\ncampeão:", res.best.label, flush=True)
    ref = exp.get_standalone_reference("lowest_select_error")
    linhas = []
    for nome, c in (("campeao", res.best), ("referencia individual", ref)):
        if nome != "campeao" and c.candidate_id == res.best.candidate_id:
            continue
        ext = exp.evaluate_external(exp.finalize_model(c))
        ext.predictions.to_csv(RESULTADOS / f"ahp_selado_previsoes_{nome.split()[0]}.csv")
        linhas.append({"papel": nome, "modelo": c.label, **ext.metrics.iloc[0].drop(labels=["model"], errors="ignore").to_dict()})
    pd.DataFrame(linhas).to_csv(RESULTADOS / "ahp_selado_teste.csv", index=False)
    print(pd.DataFrame(linhas).to_string(), flush=True)


def aninhada(y: pd.Series) -> None:
    nest = experimento(TESTE).fit(y).nested_cross_validate(outer_folds=5, include=TODAS)
    nest.summary.to_csv(RESULTADOS / "ahp_selado_aninhada.csv")
    print(nest.summary.round(3), flush=True)


def rolante(y: pd.Series, origens) -> None:
    for nome, include in (("todas", TODAS), ("individuais", ("standalone",))):
        for o in origens:
            arq = RESULTADOS / f"ahp_rolante_{nome}_{o}.csv"
            if arq.exists():
                continue
            t = time.time()
            exp = experimento(0).fit(y.loc[: f"{o}-01-01"])
            res = exp.compare_models(include=include)
            p1, p2 = duas_previsoes(exp, res.best)
            dec, lb = res.decisions, res.leaderboard
            res.leaderboard.to_csv(RESULTADOS / f"ahp_ranking_{nome}_{o}.csv", index=False)
            pd.DataFrame([{"origem": o, "campeao": res.best.label, "familia": res.best.family, "h1": p1, "h2": p2,
                           "desafiantes": len(dec), "aceitos": int(dec["accepted"].sum()), "candidatas": len(lb), "avaliadas": int(lb["MASE"].notna().sum()),
                           "residuais": int((lb["strategy"].str.startswith("residual") & lb["MASE"].notna()).sum()), "segundos": time.time() - t}]).to_csv(arq, index=False)
            print(f"{nome} origem {o}: {res.best.label[:70]} h1={p1:.2f} h2={p2:.2f} ({time.time() - t:.0f} s)", flush=True)


def fixo(y: pd.Series) -> None:
    """Controles da MLP escolhida em 2012, sem nova busca, em cinco sementes (o ETS com tendência entra como referência).

    - trajetória: os 13 anos de uma vez, a partir de 2012 (o protocolo do teste selado);
    - um passo, pesos de 2012: cada safra é revelada depois da previsão, sem reajuste;
    - um passo, reajustada: mesma configuração, reajustada a cada ano.
    """
    conf = {"mlp": {"lags": 3, "differencing": "auto", "differencing_test": "kpss"}, "exponential_smoothing": {"trend": True}}
    comum = {"fh": 1, "fold": 7, "seasonal_period": 1, "differencing": "auto", "differencing_test": "kpss"}
    obs = y.set_axis(y.index.year)
    linhas = []
    for nome, kw in conf.items():
        for semente in (42, 7, 11, 29, 47) if nome == "mlp" else (42,):
            for modo, variante in (("trajetória de 2012", "A"), ("um passo, pesos de 2012", "B")):
                e = AutoHybridExperiment(session_id=semente, test_size=TESTE, variant=variante, **comum).fit(y)
                ext = e.evaluate_external(e.finalize_model(e.create_model(nome, **kw).candidate))
                linhas.append({"modelo": nome, "modo": modo, "semente": semente, "mae": float(ext.metrics["MAE"].iloc[0])})
            prev = {}
            for o in range(2012, 2025):
                e = AutoHybridExperiment(session_id=semente, test_size=0, **comum).fit(y.loc[: f"{o}-01-01"])
                prev[o + 1] = valores(e.predict_model(e.finalize_model(e.create_model(nome, **kw).candidate), fh=1))[0]
            linhas.append({"modelo": nome, "modo": "um passo, reajustado", "semente": semente, "mae": float((pd.Series(prev) - obs.loc[list(prev)]).abs().mean())})
            pd.DataFrame(linhas).to_csv(RESULTADOS / "ahp_fixo.csv", index=False)
            print(linhas[-3:], flush=True)


def matriz_clima() -> pd.DataFrame:
    d = pd.read_csv(DADOS / "power" / f"{RV}.csv")
    d = d[d["mes"].isin((4, 5)) & (d["dias"] >= 28)]
    soma, media = ["chuva", "dias_secos", "dias_quentes"], ["tmed", "tmax", "umidade", "radiacao"]
    t = d.groupby("ano").agg({**{c: "sum" for c in soma}, **{c: "mean" for c in media}, "mes": "count"})
    t = t[t["mes"] == 2].drop(columns="mes")
    oni = pd.read_csv(DADOS / "oni.csv").pivot(index="ano", columns="trimestre", values="oni")[["DJF", "FMA"]].add_prefix("oni_")
    t = t.join(oni).loc[1985:2026]
    t.index = pd.to_datetime([f"{a}-01-01" for a in t.index])
    return t.asfreq("YS")


def exogenas(y: pd.Series, origens) -> None:
    X = matriz_clima()
    y = y.loc["1985":]
    base = ("standalone", "residual", "combination", "ensemble")
    for nome in ("sem", "com"):
        for o in origens:
            arq = RESULTADOS / f"ahp_exog_{nome}_{o}.csv"
            if o < 2012 or arq.exists():
                continue
            t, hist = time.time(), y.loc[: f"{o}-01-01"]
            if nome == "com":
                exp = experimento(0, fold="auto", exog_future=tuple(X.columns), exog_selection="auto").fit(hist, X.loc[: f"{o + 1}-01-01"])
                res = exp.compare_models(include=(*base, "exogenous"))
            else:
                exp = experimento(0, fold="auto").fit(hist)
                res = exp.compare_models(include=base)
            p = valores(exp.predict_model(exp.finalize_model(res.best), fh=1))[0]
            ex = res.decisions[res.decisions["family"] == "exogenous"]
            pd.DataFrame([{"origem": o, "campeao": res.best.label, "familia": res.best.family, "h1": p, "folds": exp.fold_,
                           "exog_desafiantes": len(ex), "exog_aceitas": int(ex["accepted"].sum()) if len(ex) else 0, "segundos": time.time() - t}]).to_csv(arq, index=False)
            print(f"{nome} origem {o}: {res.best.label[:70]} {p:.2f} ({time.time() - t:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=("selado", "aninhada", "rolante", "exogenas", "fixo"))
    ap.add_argument("--origens", type=int, nargs="*", default=list(range(2011, 2026)))
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    y = serie()
    {"selado": lambda: selado(y), "aninhada": lambda: aninhada(y), "fixo": lambda: fixo(y), "rolante": lambda: rolante(y, a.origens), "exogenas": lambda: exogenas(y, a.origens)}[a.etapa]()


if __name__ == "__main__":
    main()
