"""Modelos univariados do experimento: Naive, ETS, ARIMA, KNN, NNAR (MLP), LSTM e N-HiTS.

Cada fábrica devolve uma função forecast_fn(train_series, horizon) que ajusta o modelo no treino e prevê
`horizon` anos à frente (recursivo nos modelos de janela). Portado do notebook de análise, sem gráficos.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from base import fit_auxiliary_order

NETWORK_SEEDS = (11, 29, 47)
MIN_VALID_NETWORK_SEEDS = 2
TRAINING_LOG_EVERY = 10



# --- Defasagens e previsão recursiva ---

def make_lag_matrix(series, lags):
    """Constrói as matrizes supervisionadas (X, y) a partir das defasagens informadas."""
    max_lag = max(lags)
    values = series.to_numpy(dtype="float64")
    X, y = [], []
    for t in range(max_lag, len(values)):
        X.append([values[t - lag] for lag in lags])
        y.append(values[t])
    return np.asarray(X, dtype="float64"), np.asarray(y, dtype="float64")


def recursive_forecast(predict_one, history, lags, horizon):
    """Prevê vários passos de forma recursiva, reutilizando cada previsão como nova defasagem."""
    history = list(history)
    forecasts = []
    for _ in range(horizon):
        features = np.array([[history[-lag] for lag in lags]])
        y_hat = float(predict_one(features))
        forecasts.append(y_hat)
        history.append(y_hat)
    return np.asarray(forecasts, dtype="float64")


# --- Naive e ARIMA ---

def naive_forecast_fn(train_series, horizon):
    return np.full(horizon, float(train_series.iloc[-1]))


def reconstruct_level_forecast(level_series, result, d, horizon):
    """Reconstrói a previsão do SARIMAX na escala original da série."""
    forecast_diff = np.asarray(result.forecast(steps=horizon), dtype="float64")
    if d == 0:
        return forecast_diff
    return float(level_series.iloc[-1]) + np.cumsum(forecast_diff)


def make_arima_forecast_fn(order):
    def forecast_fn(train_series, horizon):
        fitted, attempts = fit_auxiliary_order(train_series, order, exog=None)
        if fitted is None:
            raise RuntimeError(f"ARIMA {order} não convergiu: {attempts}")
        return reconstruct_level_forecast(train_series, fitted, order[1], horizon)
    return forecast_fn


# --- ETS ---

def make_ets_forecast_fn(trend, damped_trend):
    def forecast_fn(train_series, horizon):
        model = ExponentialSmoothing(
            train_series, trend=trend, damped_trend=damped_trend,
            seasonal=None, initialization_method="estimated",
        )
        fitted = model.fit(optimized=True)
        return np.asarray(fitted.forecast(horizon), dtype="float64")
    return forecast_fn


# --- KNN ---

def make_knn_forecast_fn(k, weights, lags):
    def forecast_fn(train_series, horizon):
        X_train, y_train = make_lag_matrix(train_series, lags)
        model = KNeighborsRegressor(n_neighbors=min(k, len(X_train)), weights=weights, metric="euclidean")
        model.fit(X_train, y_train)
        return recursive_forecast(lambda X: model.predict(X)[0], train_series.to_numpy(), lags, horizon)
    return forecast_fn


# --- NNAR aproximada (MLP autorregressiva) ---

def make_nnar_forecast_fn(hidden_size, lags, seeds=NETWORK_SEEDS):
    """Normaliza cada treino com Min-Max e devolve a previsão à escala original no final."""
    def forecast_fn(train_series, horizon):
        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(train_series.to_numpy(dtype="float64").reshape(-1, 1)).flatten()
        scaled_series = pd.Series(scaled_values, index=train_series.index)
        X_train, y_train = make_lag_matrix(scaled_series, lags)
        trajectories = []
        for seed in seeds:
            try:
                model = MLPRegressor(
                    hidden_layer_sizes=(hidden_size,), activation="tanh", solver="lbfgs",
                    max_iter=2000, random_state=seed,
                )
                model.fit(X_train, y_train)
                trajectory_scaled = recursive_forecast(
                    lambda X, m=model: m.predict(X)[0], scaled_series.to_numpy(), lags, horizon
                )
                trajectory = scaler.inverse_transform(trajectory_scaled.reshape(-1, 1)).flatten()
                if np.all(np.isfinite(trajectory)):
                    trajectories.append(trajectory)
            except Exception:
                continue
        if len(trajectories) < MIN_VALID_NETWORK_SEEDS:
            raise RuntimeError(f"NNAR teve menos de {MIN_VALID_NETWORK_SEEDS} seeds validas ({len(trajectories)})")
        return np.mean(trajectories, axis=0)
    return forecast_fn


# --- LSTM (PyTorch) ---

LSTM_EPOCHS = 50
LSTM_HIDDEN_SIZE = 1


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size=LSTM_HIDDEN_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def make_lstm_windows(series, window):
    """Constrói janelas deslizantes para a entrada sequencial da LSTM."""
    values = series.to_numpy(dtype="float64")
    X, y = [], []
    for t in range(window, len(values)):
        X.append(values[t - window : t])
        y.append(values[t])
    X = np.asarray(X, dtype="float32").reshape(-1, window, 1)
    y = np.asarray(y, dtype="float32").reshape(-1, 1)
    return X, y


def train_lstm(X, y, lr, seed, epochs=LSTM_EPOCHS, verbose=False, label="", log_every=TRAINING_LOG_EVERY):
    """Treina a LSTM em lotes de tamanho 1 e registra a função de perda por época."""
    torch.manual_seed(seed)
    model = LSTMForecaster()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    n = X_t.shape[0]
    loss_history = []
    prefix = f"[{label}] " if label else ""
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for i in range(n):  # lote de tamanho 1
            optimizer.zero_grad()
            pred = model(X_t[i : i + 1])
            loss = loss_fn(pred, y_t[i : i + 1])
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        epoch_loss = float(np.mean(epoch_losses))
        loss_history.append(epoch_loss)
        if verbose and (epoch == 1 or epoch == epochs or epoch % log_every == 0):
            print(f"    {prefix}época {epoch:02d}/{epochs}: loss={epoch_loss:.4f}")
    return model, loss_history


def lstm_recursive_forecast(model, history, window, horizon):
    """Prevê os próximos passos de forma recursiva, atualizando a janela a cada previsão."""
    history = list(history)
    forecasts = []
    model.eval()
    with torch.no_grad():
        for _ in range(horizon):
            window_values = np.asarray(history[-window:], dtype="float32").reshape(1, window, 1)
            y_hat = float(model(torch.from_numpy(window_values)).item())
            forecasts.append(y_hat)
            history.append(y_hat)
    return np.asarray(forecasts, dtype="float64")


def make_lstm_forecast_fn(lr, window, seeds=NETWORK_SEEDS, verbose=False):
    """Normaliza cada treino com Min-Max e retorna as previsões à escala original no final."""
    def forecast_fn(train_series, horizon):
        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(train_series.to_numpy(dtype="float64").reshape(-1, 1)).flatten()
        scaled_series = pd.Series(scaled_values, index=train_series.index)
        X_train, y_train = make_lstm_windows(scaled_series, window)
        trajectories = []
        for seed in seeds:
            label = f"LSTM lr={lr} seed={seed} n_train={len(train_series)} horizonte={horizon}"
            try:
                model, _ = train_lstm(X_train, y_train, lr, seed, verbose=verbose, label=label)
                trajectory_scaled = lstm_recursive_forecast(model, scaled_series.to_numpy(), window, horizon)
                trajectory = scaler.inverse_transform(trajectory_scaled.reshape(-1, 1)).flatten()
                if np.all(np.isfinite(trajectory)):
                    trajectories.append(trajectory)
            except Exception:
                continue
        if len(trajectories) < MIN_VALID_NETWORK_SEEDS:
            raise RuntimeError(f"LSTM teve menos de {MIN_VALID_NETWORK_SEEDS} seeds válidas ({len(trajectories)})")
        return np.mean(trajectories, axis=0)
    return forecast_fn


# --- N-HiTS (NeuralForecast) ---

warnings.filterwarnings("ignore", module="neuralforecast")
warnings.filterwarnings("ignore", module="pytorch_lightning")
warnings.filterwarnings("ignore", module="lightning")


class _SuppressLightningEnvironmentMessages(logging.Filter):
    """Remove mensagens repetitivas de inicialização do Lightning."""
    def filter(self, record):
        message = record.getMessage()
        return not ("LOCAL_RANK" in message or "CUDA_VISIBLE_DEVICES" in message)

_LIGHTNING_LOGGERS = (
    "lightning", "lightning.pytorch", "lightning.pytorch.utilities.rank_zero",
    "lightning.pytorch.accelerators.cuda", "pytorch_lightning",
    "pytorch_lightning.utilities.rank_zero", "pytorch_lightning.accelerators.cuda",
    "lightning_fabric", "lightning_fabric.utilities.rank_zero", "lightning_fabric.utilities.seed",
)
_lightning_environment_filter = _SuppressLightningEnvironmentMessages()
for _logger_name in _LIGHTNING_LOGGERS:
    _logger = logging.getLogger(_logger_name)
    _logger.setLevel(logging.ERROR)
    _logger.addFilter(_lightning_environment_filter)
    for _handler in _logger.handlers:
        _handler.addFilter(_lightning_environment_filter)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_lightning_environment_filter)


NHITS_MAX_STEPS = 50
NHITS_FREQ = "YS"  # frequência anual


def build_nhits_model(input_size, lr, seed, callbacks=None):
    """Monta o N-HiTS com a arquitetura fixa usada no experimento."""
    kwargs = dict(
        h=1, input_size=input_size,
        stack_types=["identity", "identity"], n_blocks=[1, 1],
        mlp_units=[[32, 32], [32, 32]], n_pool_kernel_size=[2, 1], n_freq_downsample=[2, 1],
        activation="ReLU", interpolation_mode="linear", dropout_prob_theta=0.0,
        scaler_type="identity", max_steps=NHITS_MAX_STEPS, batch_size=1,
        val_check_steps=NHITS_MAX_STEPS + 1, early_stop_patience_steps=-1,
        learning_rate=lr, random_seed=seed,
        enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False,
    )
    if callbacks is not None:
        kwargs["callbacks"] = callbacks
    return NHITS(**kwargs)


def make_nhits_forecast_fn(input_size, lr, seeds=NETWORK_SEEDS, verbose=False):
    def forecast_fn(train_series, horizon):
        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(train_series.to_numpy(dtype="float64").reshape(-1, 1)).flatten()
        train_df = pd.DataFrame({"unique_id": "series", "ds": train_series.index, "y": scaled_values})
        trajectories = []
        for seed in seeds:
            try:
                model = build_nhits_model(input_size, lr, seed)
                nf = NeuralForecast(models=[model], freq=NHITS_FREQ)
                nf.fit(df=train_df)
                history_df = train_df.copy()
                forecasts_scaled = []
                for _ in range(horizon):
                    pred = nf.predict(df=history_df)
                    y_hat_scaled = float(pred["NHITS"].iloc[0])
                    forecasts_scaled.append(y_hat_scaled)
                    next_date = history_df["ds"].iloc[-1] + pd.DateOffset(years=1)
                    history_df = pd.concat([
                        history_df,
                        pd.DataFrame({"unique_id": ["series"], "ds": [next_date], "y": [y_hat_scaled]}),
                    ], ignore_index=True)
                trajectory_scaled = np.asarray(forecasts_scaled, dtype="float64").reshape(-1, 1)
                trajectory = scaler.inverse_transform(trajectory_scaled).flatten()
                if np.all(np.isfinite(trajectory)):
                    trajectories.append(trajectory)
            except Exception:
                continue
        if len(trajectories) < MIN_VALID_NETWORK_SEEDS:
            raise RuntimeError(f"N-HiTS teve menos de {MIN_VALID_NETWORK_SEEDS} seeds válidas ({len(trajectories)})")
        return np.mean(trajectories, axis=0)
    return forecast_fn


# --- Representação da série para os modelos de aprendizado ---

def na_diferenca(forecast_fn):
    """Faz o modelo prever a variação anual e devolve o nível somando as variações ao último valor.

    Os testes de raiz unitária pedem d = 1 (a série tem tendência). KNN, redes e árvores só devolvem valores dentro
    da faixa que viram no treino, então no nível não acompanham a tendência. Na série diferenciada a faixa é estável,
    e o nível volta com a soma acumulada das variações previstas.
    """
    def fn(train_series, horizon):
        variacao = train_series.diff().dropna()
        prev = np.asarray(forecast_fn(variacao, horizon), dtype="float64")
        return float(train_series.iloc[-1]) + np.cumsum(prev)
    return fn


def congelados(diag: dict) -> dict:
    """Os sete modelos do experimento, com as configurações escolhidas no ajuste interno (`univ_diagnosticos.json`)."""
    cfg = diag["configuracoes_congeladas"]
    rep = na_diferenca if diag["diferenciacao_d"] == 1 else (lambda f: f)
    return {
        "Naive": naive_forecast_fn,
        "ETS": make_ets_forecast_fn(cfg["ETS"]["trend"], cfg["ETS"]["damped_trend"]),
        "ARIMA": make_arima_forecast_fn(tuple(diag["arima_ordem"])),
        "KNN": rep(make_knn_forecast_fn(cfg["KNN"]["k"], cfg["KNN"]["weights"], lags=cfg["KNN"]["lags"])),
        "NNAR": rep(make_nnar_forecast_fn(cfg["NNAR"]["hidden_size"], lags=cfg["NNAR"]["lags"])),
        "LSTM": rep(make_lstm_forecast_fn(cfg["LSTM"]["learning_rate"], cfg["LSTM"]["window"])),
        "N-HiTS": rep(make_nhits_forecast_fn(cfg["N-HiTS"]["input_size"], cfg["N-HiTS"]["learning_rate"])),
    }
