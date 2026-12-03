"""Baixa o NDVI do MODIS (MOD13Q1 v061, 250 m, 16 dias) dos municípios do painel e grava em dados/ndvi/.

- Fonte: catálogo público do Planetary Computer, sem conta.
- Só os pixels que já eram lavoura em 2002 (ESA CCI Land Cover, classes 10, 11 e 20), dentro do município. O mapa é
  anterior a todas as safras do painel, então não leva informação do futuro.
- Composições do ano agrícola de dezembro a 24 de maio (dias 337 e 353 do ano anterior e 1 a 129 do ano da colheita). A
  que começa no dia 145 fica fora, porque só é publicada em junho.
- Cada arquivo vira um vetor de um byte por pixel: NDVI x 100, e 255 onde a camada de qualidade não é boa (0) nem
  marginal (1).

Uso: python baixar_ndvi.py   (retoma de onde parou)
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from rasterio.windows import Window

from baixar_exogenas import MALHA, UFS, baixar
from painel import painel

DADOS = Path(__file__).parent / "dados"
SAIDA = DADOS / "ndvi"
API = "https://planetarycomputer.microsoft.com/api"
DIAS = (337, 353, 1, 17, 33, 49, 65, 81, 97, 113, 129)
PRIMEIRA, ULTIMA = 2000, 2026
CLASSES_LAVOURA = (10, 11, 20)
CAIXA = (-61.0, -24.5, -45.9, -8.0)
PARALELO = 8

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3",
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="120", GDAL_CACHEMAX="256")
_tokens: dict[str, tuple[float, str]] = {}


def api(caminho: str, corpo: dict | None = None) -> dict:
    for t in range(6):
        try:
            req = urllib.request.Request(API + caminho, json.dumps(corpo).encode() if corpo else None,
                                         {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 (URL fixa e pública)
                return json.load(r)
        except OSError:
            if t == 5:
                raise
            time.sleep(6 * (t + 1))
    raise RuntimeError("inalcançável")


def assinar(url: str) -> str:
    """Assinatura pública do Planetary Computer, por conta e contêiner (o token vale 15 minutos)."""
    conta, resto = url.removeprefix("https://").split(".blob.core.windows.net/")
    chave = f"{conta}/{resto.split('/')[0]}"
    venc, tok = _tokens.get(chave, (0.0, ""))
    if time.time() > venc:
        tok = api(f"/sas/v1/token/{chave}")["token"]
        _tokens[chave] = (time.time() + 600, tok)
    return f"/vsicurl/{url}?{tok}"


def itens() -> dict[tuple[str, str], dict]:
    """(tile, AAAADDD) -> URLs das camadas de NDVI e de qualidade."""
    achados: dict[tuple[str, str], dict] = {}
    for ano in range(PRIMEIRA, ULTIMA + 1):
        corpo = {"collections": ["modis-13Q1-061"], "bbox": CAIXA, "limit": 250,
                 "datetime": f"{ano - 1}-12-01T00:00:00Z/{ano}-05-26T00:00:00Z"}
        while corpo:
            r = api("/stac/v1/search", corpo)
            for f in r["features"]:
                prod, data, tile = f["id"].split(".")[:3]
                if prod != "MOD13Q1" or int(data[5:]) not in DIAS:
                    continue
                safra = int(data[1:5]) + (int(data[5:]) > 300)
                if not PRIMEIRA <= safra <= ULTIMA:
                    continue
                a = f["assets"]
                achados[(tile, data[1:])] = {"ndvi": a["250m_16_days_NDVI"]["href"], "q": a["250m_16_days_pixel_reliability"]["href"]}
            prox = [x for x in r.get("links", []) if x["rel"] == "next"]
            corpo = prox[0]["body"] if prox else None
    return achados


def lavoura_por_tile(tiles: dict[str, str]) -> dict[str, dict]:
    """Para cada tile, a janela e os índices dos pixels de lavoura de 2002 de cada município do painel."""
    cci = [f for f in api("/stac/v1/search", {"collections": ["esa-cci-lc"], "bbox": CAIXA, "limit": 20,
                                             "datetime": "2002-01-01T00:00:00Z/2002-12-31T00:00:00Z"})["features"]]
    alvo = set(painel())
    feicoes = [f for uf in UFS for f in json.loads(baixar(MALHA.format(uf=uf)))["features"] if int(f["properties"]["codarea"]) in alvo]
    saida = {}
    for tile, url in tiles.items():
        with rasterio.open(assinar(url)) as m:
            geo = [(transform_geom("EPSG:4326", m.crs, f["geometry"]), int(f["properties"]["codarea"])) for f in feicoes]
            mun = rasterize(geo, out_shape=m.shape, transform=m.transform, fill=0, dtype="int32")
            if not mun.any():
                continue
            cls = np.zeros(m.shape, "uint8")
            for f in cci:
                with rasterio.open(assinar(f["assets"]["lccs_class"]["href"])) as c, \
                        WarpedVRT(c, crs=m.crs, transform=m.transform, width=m.width, height=m.height, resampling=Resampling.nearest) as v:
                    cls = np.maximum(cls, np.where(mun > 0, v.read(1), 0).astype("uint8"))
        sel = np.isin(cls, CLASSES_LAVOURA) & (mun > 0)
        if not sel.any():
            continue
        lin, col = np.nonzero(sel)
        jan = Window(int(col.min()), int(lin.min()), int(col.max() - col.min() + 1), int(lin.max() - lin.min() + 1))
        saida[tile] = {"janela": jan, "lin": lin - jan.row_off, "col": col - jan.col_off, "mun": mun[lin, col]}
        np.savez_compressed(SAIDA / f"pixels_{tile}.npz", mun=mun[lin, col], lin=lin, col=col)
        print(f"{tile}: {len(lin)} pixels de lavoura, {len(set(mun[lin, col]))} municípios, janela {jan.width}x{jan.height}", flush=True)
    return saida


def baixar_um(tile: str, data: str, urls: dict, px: dict) -> str:
    destino = SAIDA / tile / f"{data}.npy"
    if destino.exists():
        return "pulado"
    for t in range(5):
        try:
            with rasterio.open(assinar(urls["ndvi"])) as d:
                ndvi = d.read(1, window=px["janela"])[px["lin"], px["col"]]
            with rasterio.open(assinar(urls["q"])) as d:
                q = d.read(1, window=px["janela"])[px["lin"], px["col"]]
            break
        except rasterio.errors.RasterioError:
            if t == 4:
                raise
            _tokens.clear()
            time.sleep(5 * (t + 1))
    valido = (ndvi > -2000) & np.isin(q, (0, 1))
    v = np.where(valido, np.clip(np.rint(ndvi / 100.0), 0, 100), 255).astype("uint8")
    tmp = destino.with_suffix(".tmp.npy")
    np.save(tmp, v)
    tmp.replace(destino)
    return "ok"


def main() -> None:
    limite = int(sys.argv[1]) if len(sys.argv) > 1 else None  # só para medir o tempo
    SAIDA.mkdir(parents=True, exist_ok=True)
    todos = itens()
    print(len(todos), "arquivos no catálogo,", sorted({t for t, _ in todos}), flush=True)
    px = lavoura_por_tile({t: todos[(t, d)]["ndvi"] for t, d in sorted(todos, reverse=True)})
    fila = [(t, d) for t, d in sorted(todos) if t in px]
    for t in px:
        (SAIDA / t).mkdir(exist_ok=True)
    print(len(fila), "arquivos a baixar", flush=True)
    ini, falhas = time.time(), []
    with ThreadPoolExecutor(PARALELO) as ex:
        fut = {ex.submit(baixar_um, t, d, todos[(t, d)], px[t]): (t, d) for t, d in fila[:limite]}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 (registra e segue, para retomar depois)
                falhas.append((*fut[f], str(e)[:120]))
            if i % 25 == 0:
                print(f"{i}/{len(fut)} em {time.time() - ini:.0f} s, {len(falhas)} falhas", flush=True)
    print("fim,", len(falhas), "falhas", falhas[:5], flush=True)


if __name__ == "__main__":
    main()
