"""Previsão do fim de maio: a tendência do ETS corrigida por variáveis externas.

- Tendência: o ETS congelado pelo `univariado.py`, reajustado em cada alvo só com as safras anteriores.
- Alvo: desvio relativo da safra (observado / tendência - 1).
- Clima de abril e maio (florescimento da safrinha), como anomalia contra os 15 anos anteriores: chuva, dias secos,
  temperatura média e máxima, dias quentes, umidade e radiação. ENSO: ONI de dezembro a fevereiro e de fevereiro a abril.
  NDVI do MODIS (ndvi.py): abril e maio, sobre a segunda safra, como anomalia. Dólar: variação da média de janeiro a abril contra o ano anterior. Pandemia: indicador das safras de 2020 e 2021.
- Coeficientes: estimados no painel de municípios de safrinha do Centro-Oeste, só com safras de 2003 até o ano
  anterior ao alvo.
- Escolha: grupo de variáveis e modelo saem da validação interna (2008 a 2012, painel inteiro). O teste é 2013 a 2025, e no fim sai a previsão de 2026.

Uso: python exogenas.py   (depois de baixar_exogenas.py, baixar_ndvi.py, ndvi.py e univariado.py)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modelos import make_ets_forecast_fn
from painel import RV, painel

RAIZ = Path(__file__).parent
DADOS, RESULTADOS = RAIZ / "dados", RAIZ / "resultados"
INICIO_TREINO, VALIDACAO, TESTE = 2003, range(2008, 2013), range(2013, 2026)
MESES, JANELA = (4, 5), 15
NIVEL, ERROS_MINIMOS = (0.10, 0.90), 5

GRUPOS = {
    "só a correção média": ["chuva"],  # sem usar a variável: só o desvio médio do painel, para separar o ganho das exógenas
    "chuva": ["chuva", "dias_secos"],
    "temperatura": ["tmed", "tmax", "dias_quentes"],
    "umidade e radiação": ["umidade", "radiacao"],
    "El Niño e La Niña": ["oni_djf", "oni_fma"],
    "dólar": ["dolar_var"],
    "pandemia": ["pandemia"],
}
GRUPOS["clima"] = GRUPOS["chuva"] + GRUPOS["temperatura"] + GRUPOS["umidade e radiação"]
GRUPOS["clima e ENSO"] = GRUPOS["clima"] + GRUPOS["El Niño e La Niña"]
GRUPOS["NDVI"] = ["ndvi_abr", "ndvi_mai"]
GRUPOS["clima e NDVI"] = GRUPOS["clima"] + GRUPOS["NDVI"]
GRUPOS["todas"] = GRUPOS["clima e ENSO"] + GRUPOS["dólar"] + GRUPOS["pandemia"] + GRUPOS["NDVI"]
ALFAS = (1.0, 30.0, 300.0)


def clima(m: int) -> pd.DataFrame:
    d = pd.read_csv(DADOS / "power" / f"{m}.csv")
    d = d[d["mes"].isin(MESES) & (d["dias"] >= 28)]
    soma, media = ["chuva", "dias_secos", "dias_quentes"], ["tmed", "tmax", "umidade", "radiacao"]
    t = d.groupby("ano").agg({**{c: "sum" for c in soma}, **{c: "mean" for c in media}, "mes": "count"})
    t = t[t["mes"] == len(MESES)].drop(columns="mes")
    anom = t - t.shift(1).rolling(JANELA, min_periods=JANELA).mean()
    return anom.assign(mun=m, chuva_mm=t["chuva"], tmax_c=t["tmax"]).reset_index()


def contexto() -> pd.DataFrame:
    o = pd.read_csv(DADOS / "oni.csv").pivot(index="ano", columns="trimestre", values="oni")
    d = pd.read_csv(DADOS / "dolar_diario.csv", parse_dates=["data"]).set_index("data")["dolar_venda"]
    dolar = pd.Series({a: d.loc[f"{a}-01-01":f"{a}-04-30"].mean() for a in range(1995, 2027)})
    x = pd.DataFrame({"oni_djf": o["DJF"], "oni_fma": o["FMA"], "dolar_var": dolar.pct_change()})
    x["pandemia"] = x.index.isin((2020, 2021)).astype(float)
    return x.rename_axis("ano").reset_index()


def ndvi() -> pd.DataFrame:
    return pd.read_csv(DADOS / "ndvi_municipio.csv")[["mun", "ano", "ndvi_abr", "ndvi_mai"]]


def tendencias(muns: list[int], ets) -> pd.DataFrame:
    y = pd.read_csv(DADOS / "sidra1612_co.csv")
    y = y[y["rend_kg_ha"] > 0].assign(rend=lambda d: d["rend_kg_ha"] / 1000).pivot(index="ano", columns="mun", values="rend").sort_index()
    linhas = []
    for m in muns:
        s = y[m].dropna()
        for alvo in range(INICIO_TREINO, 2026):
            hist = s.loc[: alvo - 1]
            if len(hist) < 15 or alvo not in s.index:
                continue
            h = pd.Series(hist.to_numpy(), index=pd.date_range("1974", periods=len(hist), freq="YS"))
            linhas.append({"mun": m, "ano": alvo, "observado": s[alvo], "tendencia": float(ets(h, 1)[0])})
    d = pd.DataFrame(linhas)
    return d.assign(rel=d["observado"] / d["tendencia"] - 1)


def modelo(nome: str, alfa: float):
    if nome == "media":
        return DummyRegressor()
    if nome == "floresta":
        return RandomForestRegressor(400, min_samples_leaf=10, max_features=0.5, random_state=42, n_jobs=4)
    return make_pipeline(StandardScaler(), Ridge(alpha=alfa))


def prever(base: pd.DataFrame, alvos, cols: list[str], nome: str, alfa: float) -> pd.DataFrame:
    """Cada safra de `alvos` é prevista com o painel das safras anteriores."""
    out = []
    for alvo in alvos:
        treino = base[(base["ano"] >= INICIO_TREINO) & (base["ano"] < alvo)]
        teste = base[base["ano"] == alvo]
        m = modelo(nome, alfa).fit(treino[cols], treino["rel"])
        out.append(teste[["mun", "ano", "observado", "tendencia"]].assign(previsto=teste["tendencia"] * (1 + m.predict(teste[cols]))))
    return pd.concat(out)


def erros(p: pd.DataFrame) -> dict:
    ae, ae0 = (p["observado"] - p["previsto"]).abs(), (p["observado"] - p["tendencia"]).abs()
    return {"n": len(p), "mae": ae.mean(), "mae_tendencia": ae0.mean(), "mdape": (ae / p["observado"]).median() * 100}


def main() -> None:
    warnings.filterwarnings("ignore")
    muns = painel()
    cfg = json.loads((RESULTADOS / "univ_diagnosticos.json").read_text(encoding="utf-8"))["configuracoes_congeladas"]["ETS"]
    ets = make_ets_forecast_fn(cfg["trend"], cfg["damped_trend"])
    tend = tendencias(muns, ets)
    base = tend.merge(pd.concat([clima(m) for m in muns]), on=["mun", "ano"]).merge(contexto(), on="ano").merge(ndvi(), on=["mun", "ano"])
    base = base.dropna(subset=GRUPOS["todas"])
    base.to_csv(RESULTADOS / "exog_base.csv", index=False)
    print("painel:", base["mun"].nunique(), "municípios,", len(base), "safras, Rio Verde:", (base["mun"] == RV).sum())

    # validação interna, sem tocar no teste
    cfgs = [("só a correção média", "media", 0.0)] + [(g, "ridge", a) for g in GRUPOS if g != "só a correção média" for a in ALFAS] + [(g, "floresta", 0.0) for g in ("clima", "clima e ENSO", "clima e NDVI", "todas")]
    val = pd.DataFrame([{"grupo": g, "modelo": n, "alfa": a, **erros(prever(base, VALIDACAO, GRUPOS[g], n, a))} for g, n, a in cfgs]).sort_values("mae")
    val.to_csv(RESULTADOS / "exog_validacao.csv", index=False)
    print(val.round(3).to_string(index=False))

    # o melhor de cada grupo, pela validação, vai ao teste
    res, prevs = [], []
    for g in GRUPOS:
        v = val[val["grupo"] == g].iloc[0]
        p = prever(base, TESTE, GRUPOS[g], v["modelo"], v["alfa"]).assign(grupo=g)
        prevs.append(p)
        for quem, w in (("Rio Verde", p[p["mun"] == RV]), ("painel", p)):
            res.append({"grupo": g, "modelo": v["modelo"], "alfa": v["alfa"], "mae_validacao": v["mae"], "conjunto": quem, **erros(w)})
    res = pd.DataFrame(res)
    res.to_csv(RESULTADOS / "exog_teste.csv", index=False)
    prevs = pd.concat(prevs)
    prevs[prevs["mun"] == RV].to_csv(RESULTADOS / "exog_previsoes_rio_verde.csv", index=False)
    prevs.to_csv(RESULTADOS / "exog_previsoes_painel.csv", index=False)
    print(res.round(3).to_string(index=False))
    escolhido = val.iloc[0]
    print("escolhido na validação:", escolhido["grupo"], escolhido["modelo"], escolhido["alfa"])

    # o modelo escolhido na validação e o da chuva, com a faixa de 80% dos erros relativos em Rio Verde
    medidas = []
    for g in dict.fromkeys((escolhido["grupo"], "chuva", "NDVI")):
        v = val[val["grupo"] == g].iloc[0]
        p = prever(base, range(2008, 2026), GRUPOS[g], v["modelo"], v["alfa"])
        rv = p[p["mun"] == RV].set_index("ano")
        rv["erro_rel"] = rv["observado"] / rv["previsto"] - 1
        for alvo in rv.index[ERROS_MINIMOS:]:
            q = rv.loc[: alvo - 1, "erro_rel"].quantile(NIVEL).to_numpy()
            rv.loc[alvo, "inferior"], rv.loc[alvo, "superior"] = rv.loc[alvo, "previsto"] * (1 + q)
        rv.to_csv(RESULTADOS / f"exog_rio_verde_{g.replace(' ', '_')}.csv")
        t = rv.loc[list(TESTE)]
        ae, ae0 = (t["observado"] - t["previsto"]).abs(), (t["observado"] - t["tendencia"]).abs()
        medidas.append({"grupo": g, "mae": ae.mean(), "melhor_que_tendencia": int((ae < ae0).sum()), "wilcoxon_p": wilcoxon(ae, ae0).pvalue,
                        "corr_previsto": t["previsto"].corr(t["observado"]), "corr_tendencia": t["tendencia"].corr(t["observado"]),
                        "cobertura": ((t["observado"] >= t["inferior"]) & (t["observado"] <= t["superior"])).mean()})
        print(g)
        print(rv.round(2).to_string())
        # safra de 2026 em Rio Verde: tendência até 2025, clima de abril e maio de 2026 e coeficientes de 2003 a 2025
        x26 = clima(RV).merge(contexto(), on="ano").merge(ndvi(), on=["mun", "ano"]).query("ano == 2026")
        if len(x26) and x26[GRUPOS[g]].notna().all(axis=None):
            m = modelo(v["modelo"], v["alfa"]).fit(base[GRUPOS[g]], base["rel"])
            y = pd.read_csv(DADOS / "serie_rendimento.csv")["y_raw"]
            h = pd.Series(y.to_numpy(), index=pd.date_range("1974", periods=len(y), freq="YS"))
            tend26 = float(ets(h, 1)[0])
            ponto = tend26 * (1 + float(m.predict(x26[GRUPOS[g]])[0]))
            lo, hi = rv["erro_rel"].quantile(NIVEL)
            pd.DataFrame([{"safra": 2026, "grupo": g, "chuva_mm": float(x26["chuva_mm"].iloc[0]), "anomalia_mm": float(x26["chuva"].iloc[0]),
                           "tendencia": tend26, "previsao_t_ha": ponto, "inferior_80": ponto * (1 + lo), "superior_80": ponto * (1 + hi)}]) \
                .to_csv(RESULTADOS / f"exog_2026_{g.replace(' ', '_')}.csv", index=False)
    medidas = pd.DataFrame(medidas)
    medidas.to_csv(RESULTADOS / "exog_medidas_rio_verde.csv", index=False)
    print(medidas.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
