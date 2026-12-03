"""Municípios de safrinha do Centro-Oeste que entram no painel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DADOS = Path(__file__).parent / "dados"
RV = 5218805  # Rio Verde (GO)


def painel() -> list[int]:
    """Segunda safra com pelo menos 70% da produção e 5 mil ha de área média, ambos em 2003 a 2012, mais Rio Verde."""
    s = pd.read_csv(DADOS / "sidra839_co.csv")
    s = s[s["ano"].between(2003, 2012)]
    prod = s.pivot_table(index="mun", columns="produto", values="producao_t", aggfunc="sum")
    area = s.groupby(["mun", "ano"])["area_ha"].sum().groupby("mun").mean()
    parte = prod[114254] / prod.sum(axis=1)
    return sorted(set(parte.index[parte >= 0.7]) & set(area.index[area >= 5000]) | {RV})
