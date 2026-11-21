# a base é fixada pelo digest, então uma reconstrução futura parte da mesma imagem
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee

# o serviço não usa rede: sem verificações online do Ultralytics e com a pasta de configuração onde o usuário pode escrever
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_OFFLINE=1 \
    YOLO_CONFIG_DIR=/tmp

# bibliotecas de sistema que o OpenCV (dependência do Ultralytics) precisa
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-servico.txt .
# lock com hashes: o pip só instala o que bate com o hash e não resolve mais nada sozinho
RUN pip install --require-hashes --no-deps -r requirements-servico.txt

# o modelo escolhido entra na imagem, então o serviço roda sem rede e cada imagem carrega uma versão fixa
COPY modelos/atual/modelo.pt /app/modelo.pt
COPY modelos/atual/modelo.json /app/modelo.json
COPY servico.py ./

RUN useradd --create-home app && chown -R app /app
USER app

ENTRYPOINT ["python", "servico.py"]
