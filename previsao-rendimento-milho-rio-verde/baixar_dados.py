"""Baixa do SIDRA (IBGE) o rendimento médio anual do milho em Rio Verde (GO) e grava em dados/.

Fonte: Produção Agrícola Municipal (PAM), tabela 1612, variável 112 (rendimento médio da produção, em kg/ha),
produto 2711 (milho em grão, primeira e segunda safra juntas), de 1974 em diante.

Uso: python baixar_dados.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

DADOS = Path(__file__).parent / "dados"
URL = "https://apisidra.ibge.gov.br/values/t/1612/n6/5218805/v/112/p/all/c81/2711"


def main() -> None:
    DADOS.mkdir(exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 (URL fixa e pública)
        linhas = json.load(r)[1:]  # a primeira linha traz os nomes das colunas
    df = pd.DataFrame({"ano": [int(x["D3N"]) for x in linhas], "rendimento_kg_ha": [int(x["V"]) for x in linhas]})
    df.sort_values("ano").to_csv(DADOS / "rendimento_sidra_1612.csv", index=False)
    print(f"{len(df)} safras, {df['ano'].min()} a {df['ano'].max()}")


if __name__ == "__main__":
    main()
