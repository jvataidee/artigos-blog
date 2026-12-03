# Previsão do rendimento de milho em Rio Verde (GO)

Código do artigo [AutoHybTS na safra de milho de Rio Verde: o que 52 anos de dados dizem](https://www.joaoataide.com/blog/previsao-do-rendimento-de-milho-em-rio-verde/).

Série anual de rendimento de milho (t/ha) de Rio Verde (GO), 52 safras (1974 a 2025), da Produção Agrícola Municipal do IBGE (SIDRA, tabela 1612). O eixo é o AutoHybTS, com a busca inteira refeita em cada safra do teste e na previsão de um e de dois anos. Compara com Naive, ETS, ARIMA, KNN, NNAR, LSTM e N-HiTS com *rolling-origin*. As decisões de modelagem usam só os 39 primeiros anos, e o teste tem 13 origens (2013 a 2025). As safras de 2026 e 2027 entram só como previsão no fim.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `baixar_dados.py` | Baixa o rendimento médio do SIDRA para `dados/` |
| `preparar_serie.py` | Confere a série, procura *outliers* só na janela de decisão e grava a série do estudo |
| `univariado.py` | Diagnósticos (ADF, KPSS, ACF, PACF, Ljung-Box), ajuste interno de hiperparâmetros e *backtest* dos sete modelos |
| `um_ano_a_frente.py` | Horizonte de 1 ano nas treze origens, com MAE, MdAPE, RMSE, viés, MASE, Friedman e Wilcoxon contra o Naive |
| `simulacao_operacional.py` | Previsão de um passo com o ETS e faixa de 80%, mais as safras de 2026 e 2027 |
| `autohybts_projeto.py` | AutoHybTS: seleção até 2012 e teste selado (`selado`), validação aninhada (`aninhada`), busca refeita em cada origem (`rolante`), controles de *seed* e reajuste (`fixo`) e exógenas da própria biblioteca (`exogenas`) |
| `avaliacao.py` | Comparação comum de um e dois passos, Wilcoxon e Diebold-Mariano, uso real de maio e *bootstrap* por ano |
| `baixar_exogenas.py` | Baixa SIDRA dos municípios do Centro-Oeste, NASA POWER, ONI e dólar |
| `baixar_ndvi.py` | Baixa o NDVI do MODIS (MOD13Q1) nos pixels de lavoura dos municípios do painel |
| `ndvi.py` | Máscara de duplo cultivo e anomalia de NDVI de abril e maio por município |
| `exogenas.py` | Compara a tendência com NDVI, chuva, temperatura, umidade, radiação, ENSO, dólar e pandemia, no painel de safrinha |
| `painel.py` | Regra que define os municípios do painel |
| `base.py`, `modelos.py` | Funções compartilhadas e fábricas dos modelos |

## Como rodar

```bash
pip install -r requirements.txt
python baixar_dados.py
python preparar_serie.py
python univariado.py
python um_ano_a_frente.py
python simulacao_operacional.py
python baixar_exogenas.py
python baixar_ndvi.py          # cerca de 80 minutos, retoma de onde parou
python ndvi.py
python exogenas.py
python autohybts_projeto.py selado      # precisa do AutoHybTS 1.0.0rc5
python autohybts_projeto.py aninhada
python autohybts_projeto.py rolante     # cerca de 70 minutos com todas as famílias
python autohybts_projeto.py fixo
python autohybts_projeto.py exogenas
python avaliacao.py
```

Os resultados saem em `resultados/` (CSV e JSON). As redes usam três *seeds* fixas (11, 29 e 47) e a previsão é a média, então os números das redes podem variar entre versões de bibliotecas e máquinas.

## Limites

- É uma única série de 52 pontos, de um município, então os testes entre modelos têm pouco poder.
- A NNAR é uma aproximação em Python (MLP autorregressiva) do `nnetar` do R, e não o mesmo estimador.
- A PAM só é publicada no ano seguinte à colheita, então em uso real o último ponto da série teria de vir de uma estimativa local.
