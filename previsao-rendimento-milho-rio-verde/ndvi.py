"""NDVI da segunda safra por município e safra, a partir dos vetores de baixar_ndvi.py. Grava dados/ndvi_municipio.csv.

Regras, fixadas antes de rodar qualquer modelo:
- Duplo cultivo em um ano agrícola: pico de NDVI no verão (dezembro a fevereiro) e outro em abril e maio, os dois de pelo
  menos 0,60, com um vale entre eles pelo menos 0,15 abaixo de cada pico.
- Máscara da safra t: pixels com duplo cultivo em pelo menos metade das três safras anteriores disponíveis. O próprio ano
  não entra, porque numa seca o verde some e o pixel sairia da conta justo no ano ruim. Com menos de 50 pixels, usa toda
  a lavoura de 2002 do município.
- Variáveis: NDVI médio de abril (composições dos dias 97 e 113) e de maio (dia 129), como anomalia contra a média das
  três safras anteriores, medida nos mesmos pixels. A referência é a mesma janela da máscara, porque nas safras mais antigas
  esses pixels ainda não eram duplo cultivo e a anomalia viraria a expansão da segunda safra.

Uso: python ndvi.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baixar_ndvi import DIAS, SAIDA

DADOS = Path(__file__).parent / "dados"
ANOS = range(2000, 2027)
VERAO, VALE, SAFRINHA = (337, 353, 1, 17, 33, 49), (33, 49, 65, 81, 97), (81, 97, 113, 129)
PICO_MINIMO, QUEDA_MINIMA = 0.60, 0.15
JANELA_MASCARA, PIXELS_MINIMOS, PRIMEIRO_ALVO = 3, 50, 2003


def carregar(tile: Path, n: int) -> dict[tuple[int, int], np.ndarray]:
    """(safra, dia) -> vetor de NDVI em float, NaN onde não há dado."""
    cubo = {}
    for ano in ANOS:
        for dia in DIAS:
            arq = tile / f"{ano - (dia > 300)}{dia:03d}.npy"
            v = np.load(arq).astype("float32") if arq.exists() else np.full(n, 255, "float32")
            cubo[ano, dia] = np.where(v == 255, np.nan, v / 100)
    return cubo


def duplo_cultivo(cubo: dict, ano: int) -> np.ndarray:
    def extremo(dias, fn):
        return fn(np.stack([cubo[ano, d] for d in dias]), axis=0)

    verao, vale, safrinha = extremo(VERAO, np.fmax.reduce), extremo(VALE, np.fmin.reduce), extremo(SAFRINHA, np.fmax.reduce)
    return (verao >= PICO_MINIMO) & (safrinha >= PICO_MINIMO) & (verao - vale >= QUEDA_MINIMA) & (safrinha - vale >= QUEDA_MINIMA)


def media(cubo: dict, ano: int, dias, px: np.ndarray) -> float:
    v = np.stack([cubo[ano, d][px] for d in dias])
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def main() -> None:
    partes: dict[int, list] = {}
    for arq in sorted(SAIDA.glob("pixels_*.npz")):
        p = np.load(arq)
        cubo = carregar(SAIDA / arq.stem.removeprefix("pixels_"), len(p["mun"]))
        duplo = {a: duplo_cultivo(cubo, a) for a in ANOS if a > 2000}
        for m in np.unique(p["mun"]):
            px = np.nonzero(p["mun"] == m)[0]
            partes.setdefault(int(m), []).append(({k: v[px] for k, v in cubo.items()}, {a: d[px] for a, d in duplo.items()}))
    linhas = []
    for m, blocos in partes.items():
        cubo = {k: np.concatenate([b[0][k] for b in blocos]) for k in blocos[0][0]}
        duplo = {a: np.concatenate([b[1][a] for b in blocos]) for a in blocos[0][1]}
        n = len(next(iter(cubo.values())))
        for alvo in range(PRIMEIRO_ALVO, ANOS[-1] + 1):
            antes = [duplo[a] for a in range(alvo - JANELA_MASCARA, alvo) if a in duplo]
            masc = np.nonzero(np.mean(antes, axis=0) >= 0.5)[0]
            reserva = len(masc) < PIXELS_MINIMOS
            px = np.arange(n) if reserva else masc
            linha = {"mun": m, "ano": alvo, "pixels_lavoura": n, "pixels": len(px), "reserva": reserva, "frac_duplo": float(duplo[alvo].mean())}
            for nome, dias in (("ndvi_abr", (97, 113)), ("ndvi_mai", (129,))):
                hist = [media(cubo, a, dias, px) for a in range(alvo - JANELA_MASCARA, alvo)]
                atual = media(cubo, alvo, dias, px)
                linha[f"{nome}_valor"], linha[nome] = atual, atual - float(np.nanmean(hist))
            linhas.append(linha)
    d = pd.DataFrame(linhas).sort_values(["mun", "ano"])
    d.to_csv(DADOS / "ndvi_municipio.csv", index=False)
    print(d["mun"].nunique(), "municípios,", len(d), "linhas, reserva em", int(d["reserva"].sum()), "| ausentes", int(d[["ndvi_abr", "ndvi_mai"]].isna().any(axis=1).sum()))
    print(d[d["mun"] == 5218805].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
