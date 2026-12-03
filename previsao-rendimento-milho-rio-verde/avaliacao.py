"""Avaliação comum do projeto: todos os modelos nas mesmas 13 safras, uso real com dois passos e incerteza por ano.

- Um passo: AutoHybTS refeito em cada origem (todas as famílias e só individuais) e o teste selado, contra ETS, ARIMA,
  Naive, KNN e redes, com Wilcoxon pareado e Diebold-Mariano (correção de Harvey, Leybourne e Newbold) contra o ETS.
- Dois passos: a previsão de setembro quando a PAM da última safra ainda não foi publicada, para os mesmos modelos.
- Maio com dois passos: a tendência e os coeficientes do painel param em alvo - 2, para NDVI, chuva e correção média.
- *Bootstrap* por blocos de ano (as safras do mesmo ano são correlacionadas entre municípios).

Uso: python avaliacao.py   (depois de autohybts_projeto.py, univariado.py e exogenas.py)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from exogenas import GRUPOS, INICIO_TREINO, RV, clima, contexto, erros, modelo, ndvi
from modelos import make_ets_forecast_fn
from painel import painel

RAIZ = Path(__file__).parent
DADOS, RESULTADOS = RAIZ / "dados", RAIZ / "resultados"
ANOS = range(2013, 2026)
REPETICOES, SEMENTE = 5000, 42


def dm_hln(a: np.ndarray, b: np.ndarray, h: int) -> float:
    """Diebold-Mariano sobre erros absolutos, com a correção de amostra pequena de Harvey, Leybourne e Newbold."""
    d = a - b
    n = len(d)
    c = d - d.mean()
    var = (c @ c + 2 * sum(c[k:] @ c[:-k] for k in range(1, h))) / n
    if var <= 0:
        return np.nan
    dm = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(2 * stats.t.sf(abs(dm), n - 1))


def medidas(tab: pd.DataFrame, obs: pd.Series, ref: str, h: int) -> pd.DataFrame:
    ae = tab.sub(obs, axis=0).abs()
    out = []
    for m in tab:
        e = tab[m] - obs
        out.append({"modelo": m, "mae": ae[m].mean(), "rmse": np.sqrt((e**2).mean()), "mdape": (ae[m] / obs).median() * 100, "vies": e.mean(),
                    "ganha_do_naive": int((ae[m] < ae["Naive"]).sum()), "ganha_da_ref": int((ae[m] < ae[ref]).sum()),
                    "p_wilcoxon_ref": stats.wilcoxon(ae[m], ae[ref]).pvalue if m != ref else np.nan,
                    "p_dm_ref": dm_hln(ae[m].to_numpy(), ae[ref].to_numpy(), h) if m != ref else np.nan})
    return pd.DataFrame(out).sort_values("mae")


def boot(a: pd.Series, b: pd.Series, ano: pd.Series) -> tuple[float, float, float]:
    """Diferença média de erro (b - a), com intervalo de 95% por reamostragem de anos."""
    rng = np.random.default_rng(SEMENTE)
    g = pd.DataFrame({"d": b - a, "ano": ano}).groupby("ano")["d"]
    s, n = g.sum().to_numpy(), g.size().to_numpy()
    idx = rng.integers(0, len(s), (REPETICOES, len(s)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float((b - a).mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def autohybts(nome: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(f) for f in RESULTADOS.glob(f"ahp_rolante_{nome}_*.csv")]).sort_values("origem").set_index("origem")
    d.to_csv(RESULTADOS / f"ahp_rolante_{nome}.csv")
    return d


def previsoes(h: int) -> pd.DataFrame:
    p = pd.read_csv(RESULTADOS / "univ_previsoes_externas.csv")
    p["ano"] = pd.to_datetime(p["target_date"]).dt.year
    if h == 1:
        tab = p[p["lead"] == 1].pivot(index="ano", columns="modelo", values="y_pred")
    else:  # alvo 2013 não tem origem de dois passos no univariado (a primeira origem é 2012): começa em 2014
        tab = p[p["lead"] == 2].pivot(index="ano", columns="modelo", values="y_pred")
    for nome, rot in (("todas", "AutoHybTS"), ("individuais", "AutoHybTS, só individuais")):
        d = autohybts(nome)
        tab[rot] = pd.Series({o + h: v for o, v in d[f"h{h}"].items()})
    return tab


def realista() -> pd.DataFrame:
    """Maio com a PAM até alvo - 2: a tendência e os coeficientes param dois anos antes."""
    muns = painel()
    cfg = json.loads((RESULTADOS / "univ_diagnosticos.json").read_text(encoding="utf-8"))["configuracoes_congeladas"]["ETS"]
    ets = make_ets_forecast_fn(cfg["trend"], cfg["damped_trend"])
    y = pd.read_csv(DADOS / "sidra1612_co.csv")
    y = y[y["rend_kg_ha"] > 0].assign(rend=lambda d: d["rend_kg_ha"] / 1000).pivot(index="ano", columns="mun", values="rend").sort_index()
    linhas = []
    for m in muns:
        s = y[m].dropna()
        for alvo in range(INICIO_TREINO, 2026):
            hist = s.loc[: alvo - 2]
            if len(hist) >= 14 and alvo in s.index:
                f = ets(pd.Series(hist.to_numpy(), index=pd.date_range("1974", periods=len(hist), freq="YS")), 2)
                linhas.append({"mun": m, "ano": alvo, "observado": s[alvo], "tendencia": float(f[1])})
    d = pd.DataFrame(linhas)
    d["rel"] = d["observado"] / d["tendencia"] - 1
    base = d.merge(pd.concat([clima(m) for m in muns]), on=["mun", "ano"]).merge(contexto(), on="ano").merge(ndvi(), on=["mun", "ano"])
    base = base.dropna(subset=GRUPOS["todas"])
    val = pd.read_csv(RESULTADOS / "exog_validacao.csv").groupby("grupo").first()
    out = []
    for g in ("só a correção média", "NDVI", "chuva"):
        for alvo in ANOS:
            tr = base[(base["ano"] >= INICIO_TREINO) & (base["ano"] <= alvo - 2)]
            te = base[base["ano"] == alvo]
            m = modelo(val.loc[g, "modelo"], val.loc[g, "alfa"]).fit(tr[GRUPOS[g]], tr["rel"])
            out.append(te[["mun", "ano", "observado", "tendencia"]].assign(grupo=g, previsto=te["tendencia"] * (1 + m.predict(te[GRUPOS[g]]))))
    return pd.concat(out)


def main() -> None:
    warnings.filterwarnings("ignore")
    obs = pd.read_csv(DADOS / "serie_rendimento.csv").set_index("harvest_year")["y_original"]
    for h in (1, 2):
        tab = previsoes(h).loc[2013 if h == 1 else 2014 : 2025]
        tab.insert(0, "observado", obs.loc[tab.index])
        tab.to_csv(RESULTADOS / f"ahp_previsoes_h{h}.csv")
        r = medidas(tab.drop(columns="observado").dropna(axis=1), tab["observado"], "ETS", h)
        r.to_csv(RESULTADOS / f"ahp_comparacao_h{h}.csv", index=False)
        print(f"h = {h}, {len(tab)} safras\n", r.round(3).to_string(index=False), flush=True)
    r2 = realista()
    res = []
    for quem, w in (("Rio Verde", r2[r2["mun"] == RV]), ("painel", r2)):
        for g, q in w.groupby("grupo"):
            res.append({"conjunto": quem, "grupo": g, **erros(q)})
    res = pd.DataFrame(res)
    res.to_csv(RESULTADOS / "exog2_realista.csv", index=False)
    print(res.round(3).to_string(index=False))
    # incerteza do ganho no painel e em Rio Verde (um passo): reamostragem de anos
    p = pd.read_csv(RESULTADOS / "exog_previsoes_painel.csv")
    ic = []
    for quem, w in (("painel", p), ("Rio Verde", p[p["mun"] == RV])):
        for g in ("só a correção média", "NDVI", "chuva"):
            q = w[w["grupo"] == g]
            ic.append({"conjunto": quem, "grupo": g, **dict(zip(("ganho", "inf95", "sup95"), boot((q["observado"] - q["previsto"]).abs(), (q["observado"] - q["tendencia"]).abs(), q["ano"])))})
        n, c = w[w["grupo"] == "NDVI"].set_index(["mun", "ano"]), w[w["grupo"] == "chuva"].set_index(["mun", "ano"])
        a, b = (n["observado"] - n["previsto"]).abs(), (c["observado"] - c["previsto"]).abs().loc[n.index]
        ic.append({"conjunto": quem, "grupo": "NDVI contra chuva", **dict(zip(("ganho", "inf95", "sup95"), boot(a.reset_index(drop=True), b.reset_index(drop=True), n.reset_index()["ano"])))})
    ic = pd.DataFrame(ic)
    ic.to_csv(RESULTADOS / "exog_bootstrap.csv", index=False)
    print(ic.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
