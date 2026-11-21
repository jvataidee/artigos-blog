"""Serviço em lote: cada vídeo de drone da pasta de entrada vira uma contagem de animais, com o vídeo anotado para conferência.

Dois modos de contagem, escolhidos por variável de ambiente
    estoque  O rebanho fica à vista, parado ou andando devagar. A estimativa é o maior valor da mediana móvel de animais
             por quadro (a janela evita que um quadro isolado, com duplicata ou animal cortado, decida), e o máximo
             por quadro fica como limite superior.
    fluxo    O rebanho passa por uma linha. Como o drone também se move, o serviço estima o movimento da câmera pelo
             fundo e leva o centro de cada animal para uma referência fixa no chão, que é onde a linha vale. Cada
             animal conta uma vez por sentido, e o serviço repete a contagem com a linha deslocada para mostrar se
             o número é estável ou se depende de onde a linha foi posta.

O detector é um YOLO treinado para gado visto de cima, usado como veio, e um único rastreador dá o ID a cada animal.
Só contagens e metadados saem do contêiner, mais o vídeo anotado, se pedido.

Configuração por variáveis de ambiente (valores padrão entre parênteses)
    ENTRADA (/dados/entrada), SAIDA (/dados/saida), PESOS (/app/modelo.pt), MODO (estoque), CONF (0.25), IMGSZ (1280),
    MAX_DET (1000), RASTREADOR (bytetrack.yaml), PASSO (1, usa um quadro a cada PASSO), JANELA (50, quadros
    processados da mediana móvel), MIN_QUADROS (10), LINHA (auto, no modo fluxo, em pixels da referência do primeiro
    quadro processado; também aceita dois pontos, "x1,y1,x2,y2", para pôr a linha atravessada na direção em que o gado
    anda, e o sentido positivo é o da normal do vetor do primeiro ao segundo ponto girado 90 graus), SALVAR_VIDEO (1),
    REPROCESSAR (0), IDIOMA (pt, ou en para o texto desenhado no vídeo anotado)

Código de saída: 0 se todos os vídeos foram processados, 1 se algum falhou.
"""
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO, settings

ENTRADA = Path(os.getenv("ENTRADA", "/dados/entrada"))
SAIDA = Path(os.getenv("SAIDA", "/dados/saida"))
PESOS = os.getenv("PESOS", "/app/modelo.pt")
MODO = os.getenv("MODO", "estoque")
CONF = float(os.getenv("CONF", "0.25"))
IMGSZ = int(os.getenv("IMGSZ", "1280"))
MAX_DET = int(os.getenv("MAX_DET", "1000"))
RASTREADOR = os.getenv("RASTREADOR", "bytetrack.yaml")
PASSO = int(os.getenv("PASSO", "1"))
JANELA = int(os.getenv("JANELA", "50"))
MIN_QUADROS = int(os.getenv("MIN_QUADROS", "10"))
LINHA = os.getenv("LINHA", "auto")
ORIENTACAO_QUADROS = int(os.getenv("ORIENTACAO_QUADROS", "60"))  # quadros processados que orientam a linha (LINHA=auto)
SALVAR_VIDEO = os.getenv("SALVAR_VIDEO", "1") == "1"
REPROCESSAR = os.getenv("REPROCESSAR", "0") == "1"
IDIOMA = os.getenv("IDIOMA", "pt")  # só o texto desenhado no vídeo anotado, o JSON não muda
ROTULOS = {"pt": ("no quadro", "estimativa", "passaram", "orientando a linha"),
           "en": ("in frame", "estimate", "crossed", "orienting the line")}.get(IDIOMA, ("no quadro", "estimativa", "passaram", "orientando a linha"))
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DISPOSITIVO = 0 if torch.cuda.is_available() else "cpu"


def identificar_modelo():
    """SHA-256 do arquivo de pesos, conferido com o que o modelo.json ao lado declara (se ele existir)."""
    pesos = Path(PESOS)
    calculado = hashlib.sha256(pesos.read_bytes()).hexdigest()
    declarado = None
    ficha = pesos.with_name("modelo.json")
    if ficha.exists():
        declarado = json.loads(ficha.read_text(encoding="utf-8")).get("sha256")
        if declarado and declarado != calculado:
            raise SystemExit(f"o arquivo de pesos ({calculado}) não é o que o modelo.json declara ({declarado})")
    return {"arquivo": pesos.name, "sha256": calculado, "confere_com_modelo_json": None if declarado is None else True}
settings.update(sync=False)  # sem telemetria nem relatório de erros enviado ao Ultralytics
LARGURA_MOVIMENTO = 960  # o movimento da câmera é estimado numa versão reduzida do quadro
DESLOCAMENTOS_DA_LINHA = (-200, -100, 0, 100, 200)  # pixels da referência, para testar a estabilidade da contagem


MODELO = identificar_modelo()


def log(evento, **campos):
    """Uma linha de JSON por evento, para o coletor de logs do contêiner."""
    print(json.dumps({"evento": evento, **campos}, ensure_ascii=False), flush=True)


class MovimentoDaCamera:
    """Acumula a transformação de cada quadro para a referência do primeiro, usando só o fundo."""

    def __init__(self):
        self.anterior, self.acumulada, self.escala = None, np.eye(3), 1.0
        self.deslocamento = 0.0

    def atualizar(self, quadro, caixas):
        cinza = cv2.cvtColor(quadro, cv2.COLOR_BGR2GRAY)
        self.escala = LARGURA_MOVIMENTO / cinza.shape[1]
        cinza = cv2.resize(cinza, (LARGURA_MOVIMENTO, int(cinza.shape[0] * self.escala)))
        mascara = np.full(cinza.shape, 255, np.uint8)
        for x1, y1, x2, y2 in caixas:  # as caixas dos animais não entram, porque eles se movem em relação ao chão
            cv2.rectangle(mascara, (int(x1 * self.escala), int(y1 * self.escala)), (int(x2 * self.escala), int(y2 * self.escala)),
                          0, -1)
        if self.anterior is not None:
            pontos = cv2.goodFeaturesToTrack(self.anterior[0], 600, 0.01, 10, mask=self.anterior[1])
            if pontos is not None and len(pontos) >= 12:
                novos, ok, _ = cv2.calcOpticalFlowPyrLK(self.anterior[0], cinza, pontos, None)
                bons = ok.ravel() == 1
                if bons.sum() >= 12:
                    m, _ = cv2.estimateAffinePartial2D(pontos[bons], novos[bons], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if m is not None:
                        m3 = np.vstack([m, [0, 0, 1]])
                        s = np.diag([self.escala, self.escala, 1.0])  # do quadro cheio para o reduzido e de volta
                        m_cheio = np.linalg.inv(s) @ m3 @ s
                        self.acumulada = self.acumulada @ np.linalg.inv(m_cheio)
                        self.deslocamento += float(np.hypot(*(m_cheio[:2, 2])))
        self.anterior = (cinza, mascara)

    def para_referencia(self, x, y):
        p = self.acumulada @ np.array([x, y, 1.0])
        return float(p[0]), float(p[1])

    def da_referencia(self, x, y):
        p = np.linalg.inv(self.acumulada) @ np.array([x, y, 1.0])
        return float(p[0]), float(p[1])


def interpretar_linha(texto):
    """Devolve um ponto da linha e a normal unitária (o sentido positivo é o da normal), na referência fixa no chão.

    Aceita "x=200", "y=300" ou "x1,y1,x2,y2" (dois pontos). Com dois pontos, a normal é a do vetor do primeiro ao
    segundo girado 90 graus, então a linha pode ficar atravessada na direção em que o gado anda."""
    if "=" in texto:
        eixo, valor = texto.split("=")
        v = float(valor)
        a, b = ((v, 1.0), (v, 0.0)) if eixo.strip() == "x" else ((0.0, v), (1.0, v))
    else:
        x1, y1, x2, y2 = (float(t) for t in texto.split(","))
        a, b = (x1, y1), (x2, y2)
    a = np.array(a)
    d = (np.array(b) - a) / np.hypot(*(np.array(b) - a))
    return a, np.array([-d[1], d[0]])


def lado(p, a, n, deslocamento=0.0):
    """Distância com sinal do ponto à linha (deslocada `deslocamento` pixels ao longo da normal)."""
    return float(n @ (np.array(p) - a)) - deslocamento


def ids_que_cruzaram(trilhas, a, n, deslocamento=0.0):
    """IDs que cruzaram a linha, por sentido, a partir das posições na referência."""
    sentidos = {1: set(), -1: set()}
    for i, pontos in trilhas.items():
        for p, q in zip(pontos, pontos[1:]):
            sp, sq = lado(p, a, n, deslocamento), lado(q, a, n, deslocamento)
            if sp * sq < 0:
                sentidos[1 if sq > sp else -1].add(i)
    return sentidos


def cruzamentos(trilhas, a, n, deslocamento=0.0):
    sentidos = ids_que_cruzaram(trilhas, a, n, deslocamento)
    return len(sentidos[1]), len(sentidos[-1])


def orientar_linha(trilhas, centros):
    """LINHA=auto: a linha fica atravessada na direção em que os animais andam nas primeiras detecções.

    A direção é a mediana do deslocamento (na referência fixa no chão) dos IDs que já têm MIN_QUADROS quadros, o
    sentido positivo é o dessa direção e a linha passa pelo centro dos animais do último quadro de orientação."""
    desloc = [np.array(p[-1]) - np.array(p[0]) for p in trilhas.values() if len(p) >= MIN_QUADROS]
    if not desloc:
        raise RuntimeError("sem trilhas longas o bastante para orientar a linha, passe LINHA com dois pontos")
    d = np.median(desloc, axis=0)
    return np.median(np.array(centros), axis=0), d / np.hypot(*d)


def mediana_movel_maxima(serie, janela):
    """Maior mediana de `janela` quadros seguidos (ou a mediana da série toda, se ela for mais curta)."""
    if len(serie) <= janela:
        return statistics.median(serie) if serie else 0
    return max(statistics.median(serie[a:a + janela]) for a in range(len(serie) - janela + 1))


def processar(video):
    cap = cv2.VideoCapture(str(video))
    largura, altura = int(cap.get(3)), int(cap.get(4))
    fps, n_quadros = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    linha = None if LINHA == "auto" else interpretar_linha(LINHA)  # (ponto, normal), ou ainda por orientar
    escritor = None
    if SALVAR_VIDEO:
        escritor = cv2.VideoWriter(str(SAIDA / f"{video.stem}_{MODO}_anotado.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                   max(fps / PASSO, 1), (largura, altura))

    modelo = YOLO(PESOS)
    camera = MovimentoDaCamera()
    duracao, por_quadro = {}, []  # quadros processados em que cada ID apareceu, e animais por quadro
    trilhas = {}                  # posições de cada ID na referência (modo fluxo)
    passaram = {1: set(), -1: set()}  # IDs que cruzaram a linha, por sentido
    for r in modelo.track(source=str(video), tracker=RASTREADOR, stream=True, persist=True, conf=CONF, imgsz=IMGSZ,
                          max_det=MAX_DET, vid_stride=PASSO, verbose=False, device=DISPOSITIVO, quantize=16 if DISPOSITIVO != "cpu" else None):
        sem_id = r.boxes is None or r.boxes.id is None
        ids = [] if sem_id else r.boxes.id.int().tolist()
        caixas = [] if sem_id else r.boxes.xyxy.tolist()
        for i in ids:
            duracao[i] = duracao.get(i, 0) + 1
        por_quadro.append(len(ids))
        if MODO == "fluxo":
            camera.atualizar(r.orig_img, caixas)
            centros = []
            for i, (x1, y1, x2, y2) in zip(ids, caixas):
                p = camera.para_referencia((x1 + x2) / 2, (y1 + y2) / 2)
                centros.append(p)
                if linha is not None and i in trilhas:
                    antes, agora = lado(trilhas[i][-1], *linha), lado(p, *linha)
                    if antes * agora < 0:
                        passaram[1 if agora > antes else -1].add(i)
                trilhas.setdefault(i, []).append(p)
            if linha is None and len(por_quadro) >= ORIENTACAO_QUADROS and centros:
                linha = orientar_linha(trilhas, centros)  # fixa a linha e conta o que já cruzou nas trilhas
                passaram = ids_que_cruzaram(trilhas, *linha)
        if escritor is not None:
            k = largura / 1920  # traço e texto proporcionais à resolução, para o vídeo anotado ser legível em qualquer tamanho
            quadro = r.plot(labels=False, conf=False, line_width=max(2, round(4 * k)))
            if MODO == "fluxo" and linha is None:
                texto = f"{ROTULOS[0]}: {len(ids)}   {ROTULOS[3]}"
            elif MODO == "fluxo":
                ponto, normal = linha
                direcao = np.array([normal[1], -normal[0]])  # ao longo da linha
                a = camera.da_referencia(*(ponto - 8000 * direcao))
                b = camera.da_referencia(*(ponto + 8000 * direcao))
                cv2.line(quadro, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 255), max(3, round(8 * k)))
                texto = f"{ROTULOS[0]}: {len(ids)}   {ROTULOS[2]}: {len(passaram[1])} + {len(passaram[-1])}"
            else:
                texto = f"{ROTULOS[0]}: {len(ids)}   {ROTULOS[1]}: {mediana_movel_maxima(por_quadro, JANELA):.0f}"
            (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 2.2 * k, max(2, round(5 * k)))
            cv2.rectangle(quadro, (0, 0), (int(tw + 60 * k), int(th + 60 * k)), (46, 27, 16), -1)  # faixa escura atrás do número
            cv2.putText(quadro, texto, (int(30 * k), int(th + 30 * k)), cv2.FONT_HERSHEY_SIMPLEX, 2.2 * k, (255, 255, 255),
                        max(2, round(5 * k)))
            escritor.write(quadro)
    if escritor is not None:
        escritor.release()

    estimativa = mediana_movel_maxima(por_quadro, JANELA)
    contagem = {"modo": MODO, "ids_criados": len(duracao),
                "ids_com_duracao_minima": sum(1 for d in duracao.values() if d >= MIN_QUADROS),
                "maximo_num_quadro": max(por_quadro, default=0),
                "mediana_por_quadro": statistics.median(por_quadro) if por_quadro else 0,
                "contagens_por_quadro": por_quadro}
    if MODO == "fluxo":
        if linha is None:  # vídeo mais curto que a janela de orientação
            raise RuntimeError("vídeo curto demais para orientar a linha, reduza ORIENTACAO_QUADROS ou passe LINHA")
        ponto, normal = linha
        contagem.update({"linha": LINHA,
                         "linha_usada": {"ponto_na_referencia": [round(float(v), 1) for v in ponto],
                                         "direcao_do_sentido_positivo": [round(float(v), 3) for v in normal]},
                         "passaram_sentido_positivo": len(passaram[1]),
                         "passaram_sentido_negativo": len(passaram[-1]),
                         "sensibilidade_da_linha": {str(d): cruzamentos(trilhas, ponto, normal, d)
                                                    for d in DESLOCAMENTOS_DA_LINHA},
                         "movimento_da_camera_px": round(camera.deslocamento, 1)})
    else:
        contagem.update({"estimativa_animais": estimativa, "faixa": [estimativa, max(por_quadro, default=0)]})
    return {
        "video": video.name, "quadros": n_quadros, "quadros_processados": len(por_quadro), "fps": round(fps, 2),
        "largura": largura, "altura": altura,
        "parametros": {"pesos": Path(PESOS).name, "modo": MODO, "conf": CONF, "imgsz": IMGSZ, "max_det": MAX_DET,
                       "rastreador": RASTREADOR, "passo": PASSO, "janela": JANELA, "min_quadros": MIN_QUADROS},
        "versoes": {"ultralytics": ultralytics.__version__, "torch": torch.__version__, "numpy": np.__version__,
                    "opencv": cv2.__version__},
        "modelo": MODELO,
        "dispositivo": str(DISPOSITIVO),
        "contagem": contagem,
    }


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in ENTRADA.glob("*") if p.suffix.lower() in VIDEOS)
    log("inicio", videos=len(videos), modo=MODO, dispositivo=str(DISPOSITIVO), ultralytics=ultralytics.__version__)
    falhas = 0
    for video in videos:
        destino = SAIDA / f"{video.stem}_{MODO}.json"
        if destino.exists() and not REPROCESSAR:
            log("ignorado", video=video.name, motivo="saida ja existe")
            continue
        t0 = time.time()
        try:
            resultado = processar(video)
            resultado["segundos"] = round(time.time() - t0, 1)
            destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
            c = resultado["contagem"]
            resumo = {k: v for k, v in c.items() if k not in ("sensibilidade_da_linha", "contagens_por_quadro")}
            log("concluido", video=video.name, segundos=resultado["segundos"], **resumo)
        except Exception:  # noqa: BLE001 (um vídeo ruim não derruba o lote)
            falhas += 1
            log("falha", video=video.name, erro=traceback.format_exc(limit=3))
    log("fim", falhas=falhas)
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
