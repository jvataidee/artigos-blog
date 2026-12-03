"""Protocolo principal: previsão de 1 ano à frente em cada uma das treze origens (safras de 2013 a 2025).

Reaproveita as previsões do backtest externo (`univ_previsoes_externas.csv`) e fica só com o horizonte 1. Cada safra
é prevista por um modelo reajustado com tudo que se sabia no ano anterior, então os treze erros são de anos diferentes
e não se sobrepõem. Calcula MdAPE, MAPE, MAE, RMSE, viés e MASE, o teste de Friedman entre os modelos e o Wilcoxon de
cada modelo contra o Naive, pareado por safra.

Uso: python um_ano_a_frente.py   (depois de univariado.py)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

RAIZ = Path(__file__).parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"
ANO_CORTE = 2012


def main() -> None:
    serie = pd.read_csv(DADOS / "serie_rendimento.csv", index_col="harvest_year")["y_raw"]
    escala = serie.loc[:ANO_CORTE].diff().abs().mean()  # erro médio de um Naive de um passo na janela de decisão

    prev = pd.read_csv(RESULTADOS / "univ_previsoes_externas.csv", parse_dates=["target_date"])
    um = prev[prev["lead"] == 1].assign(ano=lambda d: d["target_date"].dt.year)
    um["erro"] = um["y_raw"] - um["y_pred"]
    um["ape"] = um["erro"].abs() / um["y_raw"] * 100

    tab = um.groupby("modelo").agg(
        mdape=("ape", "median"), mape=("ape", "mean"),
        mae=("erro", lambda x: x.abs().mean()), rmse=("erro", lambda x: np.sqrt((x**2).mean())),
        vies=("erro", lambda x: -x.mean()),
    )
    tab["mase"] = tab["mae"] / escala
    tab = tab.sort_values("mae")
    tab.to_csv(RESULTADOS / "um_ano_ranking.csv")
    um.pivot(index="ano", columns="modelo", values="erro").abs().to_csv(RESULTADOS / "um_ano_erro_por_ano.csv")

    absoluto = um.pivot(index="ano", columns="modelo", values="erro").abs()
    friedman = friedmanchisquare(*[absoluto[c] for c in absoluto.columns])
    contra_naive = pd.DataFrame([
        {"modelo": m, "anos_melhor_que_naive": int((absoluto[m] < absoluto["Naive"]).sum()), "wilcoxon_p": wilcoxon(absoluto[m], absoluto["Naive"]).pvalue}
        for m in absoluto.columns if m != "Naive"
    ]).sort_values("wilcoxon_p")
    contra_naive.to_csv(RESULTADOS / "um_ano_contra_naive.csv", index=False)

    print(tab.round(2).to_string())
    print(f"\nFriedman (erro absoluto, 13 safras): estatística {friedman.statistic:.2f}, p = {friedman.pvalue:.2f}")
    print(contra_naive.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
