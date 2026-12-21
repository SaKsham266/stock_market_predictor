"""The volatility LSTM (same architecture as in research/compare.py) and its ensemble loader."""
import json
import os

import numpy as np

from core.features import FEATURES, WINDOW


def make_lstm(tf):
    return tf.keras.Sequential([
        tf.keras.layers.Input((WINDOW, len(FEATURES))),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(1),
    ])


class VolatilityEnsemble:
    """Loads the saved seeds and returns a daily volatility forecast (a fraction, e.g. 0.014)."""

    def __init__(self, model_dir):
        import tensorflow as tf
        with open(os.path.join(model_dir, "config.json")) as fh:
            self.config = json.load(fh)
        self.models = [tf.keras.models.load_model(os.path.join(model_dir, f), compile=False)
                       for f in self.config["model_files"]]
        self.mu = np.array(self.config["feature_mean"], np.float32)
        self.sd = np.array(self.config["feature_std"], np.float32)

    def predict(self, window):
        x = ((window - self.mu) / self.sd)[None, ...]
        scaled = [float(m(x, training=False).numpy().ravel()[0]) for m in self.models]
        log_vol = [s * self.config["target_std"] + self.config["target_mean"] for s in scaled]
        return float(np.exp(np.mean(log_vol))), [float(np.exp(v)) for v in log_vol]
