"""Simulação de uso real: a cada 30 de setembro, prevê a safra seguinte e entrega uma faixa de erro.

O modelo é o ETS com a configuração congelada pelo `univariado.py` (escolhida só na janela de decisão). A faixa de 80%
vem dos erros relativos (observado / previsto - 1) que o próprio modelo cometeu nos anos anteriores, então em cada
setembro só entra o que já era conhecido. Roda de 2013 a 2025 e termina com as safras de 2026 (um passo) e 2027 (dois passos).

Uso: python simulacao_operacional.py   (depois de preparar_serie.py e univariado.py)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from modelos import make_ets_forecast_fn

RAIZ = Path(__file__).parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"

ANOS_MINIMOS = 20          # o ETS só entra em operação com 20 safras de histórico
ERROS_MINIMOS = 10         # e a faixa só aparece com 10 erros anteriores
PRIMEIRO_ALVO_VALIDO = 2013
NIVEL = (0.10, 0.90)       # faixa central de 80%


def previsao_um_passo(ets, historico: pd.Series) -> float:
    serie = pd.Series(historico.to_numpy(), index=pd.date_range(str(historico.index[0]), periods=len(historico), freq="YS"))
    return float(ets(serie, 1)[0])


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = json.loads((RESULTADOS / "univ_diagnosticos.json").read_text(encoding="utf-8"))["configuracoes_congeladas"]["ETS"]
    ets = make_ets_forecast_fn(cfg["trend"], cfg["damped_trend"])

    serie = pd.read_csv(DADOS / "serie_rendimento.csv", index_col="harvest_year")["y_raw"]
    anos = serie.index.to_list()

    # previsão de um passo para cada safra com pelo menos ANOS_MINIMOS de histórico
    linhas = []
    for alvo in anos[ANOS_MINIMOS:]:
        hist = serie.loc[: alvo - 1]
        linhas.append({"ano": alvo, "observado": float(serie.loc[alvo]), "ets": previsao_um_passo(ets, hist), "naive": float(hist.iloc[-1])})
    prev = pd.DataFrame(linhas).set_index("ano")
    for m in ("ets", "naive"):
        prev[f"erro_rel_{m}"] = prev["observado"] / prev[m] - 1

    # faixa de 80% em setembro de (alvo - 1): só com os erros dos alvos anteriores
    faixa = []
    for alvo in prev.index:
        passado = prev.loc[prev.index < alvo]
        if alvo < PRIMEIRO_ALVO_VALIDO or len(passado) < ERROS_MINIMOS:
            continue
        for m in ("ets", "naive"):
            q_lo, q_hi = passado[f"erro_rel_{m}"].quantile(NIVEL)
            faixa.append({"ano": alvo, "modelo": m, "inferior": prev.loc[alvo, m] * (1 + q_lo), "superior": prev.loc[alvo, m] * (1 + q_hi)})
    faixa = pd.DataFrame(faixa).pivot(index="ano", columns="modelo", values=["inferior", "superior"])
    faixa.columns = [f"{a}_{m}" for a, m in faixa.columns]
    teste = prev.join(faixa, how="inner")
    for m in ("ets", "naive"):
        teste[f"dentro_{m}"] = (teste["observado"] >= teste[f"inferior_{m}"]) & (teste["observado"] <= teste[f"superior_{m}"])
    teste.to_csv(RESULTADOS / "simul_previsoes.csv")

    resumo = []
    for m in ("ets", "naive"):
        erro = (teste["observado"] - teste[m]).abs()
        resumo.append({
            "modelo": m, "anos": len(teste), "mae_t_ha": erro.mean(), "mdape_pct": float((erro / teste["observado"]).median() * 100),
            "vies_t_ha": float((teste[m] - teste["observado"]).mean()), "cobertura_80": float(teste[f"dentro_{m}"].mean()),
            "largura_media_t_ha": float((teste[f"superior_{m}"] - teste[f"inferior_{m}"]).mean()),
        })
    pd.DataFrame(resumo).to_csv(RESULTADOS / "simul_resumo.csv", index=False)

    # safras de 2026 e 2027: a de 2027 é de dois passos, porque a PAM de 2026 ainda não saiu, e a faixa usa erros de dois passos
    passos = []
    for alvo in anos[ANOS_MINIMOS + 1:]:
        hist = serie.loc[: alvo - 2]
        h = pd.Series(hist.to_numpy(), index=pd.date_range(str(hist.index[0]), periods=len(hist), freq="YS"))
        passos.append(serie.loc[alvo] / float(ets(h, 2)[1]) - 1)
    h = pd.Series(serie.to_numpy(), index=pd.date_range(str(serie.index[0]), periods=len(serie), freq="YS"))
    prox = ets(h, 2)
    linhas = []
    for k, (safra, erros_passados) in enumerate(((anos[-1] + 1, list(prev["erro_rel_ets"])), (anos[-1] + 2, passos))):
        q_lo, q_hi = pd.Series(erros_passados).quantile(NIVEL)
        linhas.append({"safra": safra, "passos": k + 1, "previsao_t_ha": float(prox[k]), "inferior_80": float(prox[k]) * (1 + q_lo),
                       "superior_80": float(prox[k]) * (1 + q_hi), "erros_usados": len(erros_passados)})
    pd.DataFrame(linhas).to_csv(RESULTADOS / "simul_proximas_safras.csv", index=False)
    print(pd.DataFrame(resumo).round(2).to_string(index=False))
    print(pd.read_csv(RESULTADOS / "simul_proximas_safras.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
