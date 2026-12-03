"""Monta a série anual de rendimento de milho de Rio Verde (GO), em t/ha.

O estudo usa as 52 safras publicadas (1974 a 2025). A busca de outliers (AO, LS, TC) enxerga só a janela de decisão
(1974 a 2012), e o teste (2013 a 2025) fica como foi publicado.

Uso: python preparar_serie.py   (depois de baixar_dados.py)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from base import detect_iterative_interventions, fit_llt_kalman

RAIZ = Path(__file__).parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"
PRIMEIRO, ULTIMO, ANO_CORTE = 1974, 2025, 2012
OUTLIER_DELTA = 0.7
OUTLIER_MAX_ITERATIONS = 10


def main() -> None:
    RESULTADOS.mkdir(exist_ok=True)
    bruto = pd.read_csv(DADOS / "rendimento_sidra_1612.csv").rename(columns={"ano": "harvest_year"})
    bruto["y_original"] = bruto["rendimento_kg_ha"] / 1000
    bruto["date"] = pd.to_datetime(bruto["harvest_year"].astype(str), format="%Y")
    estudo = bruto[bruto["harvest_year"].between(PRIMEIRO, ULTIMO)].set_index("date")[["harvest_year", "y_original"]]
    assert list(estudo["harvest_year"]) == list(range(PRIMEIRO, ULTIMO + 1)) and (estudo["y_original"] > 0).all()

    decisao = estudo.loc[estudo["harvest_year"] <= ANO_CORTE, "y_original"].asfreq("YS")
    imputada, _, _, diag = fit_llt_kalman(decisao)
    res = detect_iterative_interventions(imputada, delta=OUTLIER_DELTA, max_iterations=OUTLIER_MAX_ITERATIONS)
    print(f"imputados: {diag['imputed_count']} | outliers mantidos: {res['diagnostics']['retained_count']}")

    estudo = estudo.assign(y_raw=estudo["y_original"])
    estudo.loc[estudo["harvest_year"] <= ANO_CORTE, "y_raw"] = res["adjusted"].to_numpy()
    estudo.to_csv(DADOS / "serie_rendimento.csv")
    print(f"estudo: {len(estudo)} safras, {PRIMEIRO} a {ULTIMO}")


if __name__ == "__main__":
    main()
