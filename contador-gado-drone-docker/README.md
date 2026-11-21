# Contador de gado em vídeo de drone, em Docker

Serviço de lote que conta animais em vídeos de drone com um detector de gado já treinado e o rastreador ByteTrack. Não há treino neste repositório. A análise e a escolha do modelo acontecem na máquina local, e a imagem Docker carrega só o modelo escolhido e o código de inferência.

## Modelo

O arquivo `.pt` não está no Git. Baixe o `best.pt` de https://huggingface.co/nsagatov1/cattle-detection-yolov8 (licença AGPL-3.0), salve como `modelos/atual/modelo.pt` e confira o SHA-256 registrado em `modelos/atual/modelo.json`.

## Reprodutibilidade

- A base da imagem é fixada por digest no `Dockerfile`.
- As dependências que o `pip` instala por cima da base estão em `requirements-servico.txt`, com hashes (`pip install --require-hashes --no-deps`). A lista direta fica em `requirements-servico.in`, e o lock foi gerado com `uv pip compile --no-deps --generate-hashes` sobre a lista completa instalada. Ficam sem fixar os pacotes de sistema que o `apt` instala (`libgl1`, `libglib2.0-0`).
- Ao subir, o serviço calcula o SHA-256 do modelo e confere com o `modelo.json`. Se divergirem, ele recusa o modelo e sai com código 1.
- Cada JSON traz o SHA-256 do modelo, as versões de ultralytics, torch, numpy e opencv, os parâmetros, o dispositivo e a contagem de cada quadro (`contagens_por_quadro`).

## Dois modos de contagem

- `MODO=estoque`: o rebanho está parado ou quase parado. A estimativa é o maior valor da mediana móvel da contagem por quadro (janela de `JANELA` quadros processados), com o máximo de um quadro como limite superior.
- `MODO=fluxo`: o gado passa por uma linha. A câmera é compensada por fluxo óptico, a linha fica fixa no chão e cada ID conta uma vez por sentido. Com `LINHA=auto` (padrão), a linha fica atravessada na direção em que os animais andam nas primeiras detecções (`ORIENTACAO_QUADROS`, 60 quadros processados) e passa pelo centro deles. Também aceita `LINHA=x=200`, `LINHA=y=300` ou dois pontos (`LINHA=x1,y1,x2,y2`, em pixels da referência do primeiro quadro). A saída traz uma varredura de sensibilidade com a linha deslocada ao longo do movimento (-200 a +200 px).

## Variáveis de ambiente

| Variável | Padrão | Função |
|---|---|---|
| ENTRADA | | pasta com os vídeos |
| SAIDA | | pasta dos resultados |
| PESOS | /app/modelo.pt | modelo |
| MODO | estoque | estoque ou fluxo |
| CONF | 0.25 | confiança mínima |
| IMGSZ | 1280 | tamanho de entrada do detector |
| MAX_DET | 1000 | máximo de caixas por quadro |
| RASTREADOR | bytetrack.yaml | configuração do rastreador |
| PASSO | 1 | processa um quadro a cada N |
| JANELA | 50 | janela da mediana móvel (modo estoque) |
| MIN_QUADROS | 10 | duração mínima de um ID |
| LINHA | auto | linha de contagem (modo fluxo): auto, x=N, y=N ou x1,y1,x2,y2 |
| ORIENTACAO_QUADROS | 60 | quadros processados que orientam a linha quando LINHA=auto |
| SALVAR_VIDEO | 1 | grava o vídeo anotado |
| REPROCESSAR | 0 | refaz saídas que já existem |
| IDIOMA | pt | idioma do texto desenhado no vídeo anotado (pt ou en), o JSON não muda |

Para cada vídeo sai um `<video>_<modo>.json` e, se pedido, um `<video>_<modo>_anotado.mp4`. O código de saída é 0 se tudo deu certo e 1 se algum vídeo falhou. Se a saída já existe, o vídeo é pulado.

## Rodando

Local (Python com ultralytics e lap):

```bash
ENTRADA=dados/entrada SAIDA=dados/saida_local PESOS=modelos/atual/modelo.pt MODO=estoque python servico.py
```

Docker com GPU NVIDIA:

```bash
docker compose build
docker compose run --rm contador
docker compose run --rm -e MODO=fluxo contador
```

Coloque os vídeos em `dados/entrada/`. Os resultados saem em `dados/saida/`. A pasta `dados/` fica fora do Git, então os vídeos de teste (clipes do Pexels, de uso livre) não vêm no repositório.

## Limites

- O vídeo anotado é o passo mais caro em vídeos grandes. Medido no contêiner, com a máquina parada, o estoque no pasto 4K levou 135 s com `SALVAR_VIDEO=1` e 33 s com `SALVAR_VIDEO=0`, com a mesma contagem. Em produção, deixe 0 e grave o vídeo só por amostragem.
- Contar IDs únicos infla a contagem (um animal perde e ganha ID). Por isso o modo estoque usa a mediana por quadro.
- No modo fluxo, se o gado não cruza a linha por inteiro, o número é o de quem passou durante o vídeo, e ele varia com a posição da linha. Confira a `sensibilidade_da_linha`. Em gado parado, a direção do `auto` sai de movimentos minúsculos e o modo fluxo não faz sentido.
- Duas réplicas apontadas para a mesma pasta de entrada processariam os mesmos vídeos. Para escalar, cada réplica precisa de um subconjunto.
- O serviço não usa rede. A imagem define `YOLO_OFFLINE=1`, o serviço desliga a telemetria do Ultralytics ao iniciar, e o fluxo com vídeo anotado foi testado com `docker run --network none`.
- As métricas do detector são declaradas pelo autor do modelo, em dados que não são os nossos.
- A licença do modelo é AGPL-3.0.
