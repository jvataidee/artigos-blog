"""Baixa as variáveis externas do estudo e grava em dados/.

- SIDRA (IBGE), municípios do Centro-Oeste: rendimento, produção e área do milho (tabela 1612) e produção e área por
  safra (tabela 839), que definem o painel de safrinha.
- NASA POWER, diário, no centroide de cada município do painel: chuva, temperatura média e máxima, umidade relativa e
  radiação solar, de 1985 em diante, agregados por mês.
- ONI (NOAA), índice de El Niño e La Niña.
- Dólar comercial, venda (Banco Central, SGS, série 1).

Uso: python baixar_exogenas.py   (retoma de onde parou: município já baixado não é baixado de novo)
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

from painel import painel

DADOS = Path(__file__).parent / "dados"
POWER_DIR = DADOS / "power"
SIDRA = "https://apisidra.ibge.gov.br/values/t/{t}/n6/in%20n2%205/v/{v}/p/all/c81/{c}"
MALHA = "https://servicodados.ibge.gov.br/api/v3/malhas/estados/{uf}?intrarregiao=municipio&formato=application/vnd.geo%2Bjson"
UFS = (50, 51, 52, 53)  # MS, MT, GO e DF
PARAMETROS = "PRECTOTCORR,T2M,T2M_MAX,RH2M,ALLSKY_SFC_SW_DWN"
POWER = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters={p}&community=AG"
         "&longitude={lon:.4f}&latitude={lat:.4f}&start=19850101&end=20261130&format=CSV")
URL_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
URL_BCB = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados?formato=json&dataInicial={i}&dataFinal={f}"
DIA_SECO_MM, DIA_QUENTE_C = 1.0, 33.0


def baixar(url: str, tentativas: int = 6) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for t in range(tentativas):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (URLs fixas e públicas)
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if t == tentativas - 1:
                raise
            time.sleep(8 * (t + 1))


def sidra(t: int, v: str, c: str) -> pd.DataFrame:
    # uma consulta por variável, porque o SIDRA limita a resposta a 50 mil valores
    d = pd.DataFrame([x for um in v.split(",") for x in json.loads(baixar(SIDRA.format(t=t, v=um, c=c)))[1:]])
    d["V"] = pd.to_numeric(d["V"], errors="coerce")  # "-" e "..." viram ausentes
    d["var"] = d["D2C"].map({"112": "rend_kg_ha", "214": "producao_t", "216": "area_ha"})
    return d.pivot_table(index=["D1C", "D3N", "D4C"], columns="var", values="V").reset_index() \
            .rename(columns={"D1C": "mun", "D3N": "ano", "D4C": "produto"}).astype({"mun": int, "ano": int, "produto": int})


def clima_mensal(lon: float, lat: float) -> pd.DataFrame:
    txt = baixar(POWER.format(p=PARAMETROS, lon=lon, lat=lat)).decode()
    d = pd.read_csv(io.StringIO(txt[txt.index("YEAR,"):])).replace(-999, float("nan"))
    data = pd.to_datetime(d["YEAR"].astype(str) + d["DOY"].astype(str).str.zfill(3), format="%Y%j")
    d = d.assign(ano=data.dt.year, mes=data.dt.month)
    d["seco"] = (d["PRECTOTCORR"] < DIA_SECO_MM).where(d["PRECTOTCORR"].notna())
    d["quente"] = (d["T2M_MAX"] >= DIA_QUENTE_C).where(d["T2M_MAX"].notna())
    return d.groupby(["ano", "mes"]).agg(
        chuva=("PRECTOTCORR", "sum"), tmed=("T2M", "mean"), tmax=("T2M_MAX", "mean"), umidade=("RH2M", "mean"),
        radiacao=("ALLSKY_SFC_SW_DWN", "mean"), dias_secos=("seco", "sum"), dias_quentes=("quente", "sum"),
        dias=("T2M", "count")).reset_index()


def main() -> None:
    POWER_DIR.mkdir(parents=True, exist_ok=True)
    sidra(1612, "112,214,216", "2711").to_csv(DADOS / "sidra1612_co.csv", index=False)
    sidra(839, "214,216", "114253,114254").to_csv(DADOS / "sidra839_co.csv", index=False)
    cent = []
    for uf in UFS:
        malha = json.loads(baixar(MALHA.format(uf=uf)))
        cent += [{"mun": int(f["properties"]["codarea"]), "lon": shape(f["geometry"]).centroid.x, "lat": shape(f["geometry"]).centroid.y}
                 for f in malha["features"]]
    cent = pd.DataFrame(cent).set_index("mun")
    cent.to_csv(DADOS / "centroides_co.csv")

    oni = pd.read_csv(io.BytesIO(baixar(URL_ONI)), sep=r"\s+").rename(columns={"SEAS": "trimestre", "YR": "ano", "ANOM": "oni"})
    oni[["ano", "trimestre", "oni"]].to_csv(DADOS / "oni.csv", index=False)
    partes = []
    for a in range(1995, 2030, 5):
        partes += json.loads(baixar(URL_BCB.format(i=f"01/01/{a}", f=f"31/12/{min(a + 4, 2026)}")))
    dolar = pd.DataFrame(partes)
    dolar["data"] = pd.to_datetime(dolar["data"], format="%d/%m/%Y")
    dolar["dolar_venda"] = dolar["valor"].astype(float)
    dolar.drop_duplicates("data").sort_values("data")[["data", "dolar_venda"]].to_csv(DADOS / "dolar_diario.csv", index=False)

    muns = painel()
    print("municípios no painel:", len(muns), flush=True)
    for i, m in enumerate(muns, 1):
        arq = POWER_DIR / f"{m}.csv"
        if not arq.exists():
            clima_mensal(cent.at[m, "lon"], cent.at[m, "lat"]).to_csv(arq, index=False)
            time.sleep(1)
        print(f"{i}/{len(muns)} {m}", flush=True)


if __name__ == "__main__":
    main()
