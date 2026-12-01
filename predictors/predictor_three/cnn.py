"""
Habitable-world-ML: 1D convolutional network on folded TESS light curves
(TensorFlow / Keras version)

Two-branch CNN in the spirit of the models used for transit vetting:
  * a "global" branch reads the whole folded orbit,
  * a "local" branch reads the zoomed view of the transit,
  * both are flattened, joined and passed through dense layers to give the
    probability that the candidate is a real planet.

The views come from lightcurves.py. The model needs TensorFlow 2.12 or newer
(pip install tensorflow).

Usage:
    model = CNNClassifier(epochs=40).fit(global_views, local_views, y)
    p_planet = model.predict_proba(global_views_new, local_views_new)

fit() expects the rows ordered from oldest to newest: the last part of them is
used as a time-ordered validation set for early stopping.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _branch(view, channels=(16, 32, 64), kernel=5):
    """Convolution + pooling blocks applied to one view (batch, length)."""
    length = view.shape[1]
    x = layers.Reshape((length, 1))(view)
    for out_channels in channels:
        x = layers.Conv1D(out_channels, kernel, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2, padding="same")(x)
    return layers.Flatten()(x)


def build_model(global_length, local_length, dropout=0.4):
    """Two-branch network, inputs named so they can be passed as a dict."""
    global_in = keras.Input(shape=(global_length,), name="global_view")
    local_in = keras.Input(shape=(local_length,), name="local_view")

    joined = layers.Concatenate()([_branch(global_in), _branch(local_in)])
    x = layers.Dense(128, activation="relu")(joined)
    x = layers.Dropout(dropout)(x)
    probability = layers.Dense(1, activation="sigmoid")(x)

    return keras.Model([global_in, local_in], probability)


def _mirror_half(inputs, label):
    """Augmentation: a transit is symmetric, so mirror half of the samples.

    The same flip is applied to both views of a sample.
    """
    flip = tf.random.uniform([]) < 0.5
    mirrored = {
        name: tf.cond(flip, lambda v=view: tf.reverse(v, axis=[0]), lambda v=view: v)
        for name, view in inputs.items()
    }
    return mirrored, label


class CNNClassifier:
    """Train and apply the two-view CNN with a scikit-learn like interface."""

    def __init__(self, epochs=40, batch_size=64, learning_rate=1e-3,
                 weight_decay=1e-4, patience=8, validation_share=0.15, seed=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.validation_share = validation_share
        self.seed = seed
        self.model = None

    @staticmethod
    def _inputs(global_views, local_views):
        return {
            "global_view": np.asarray(global_views, dtype=np.float32),
            "local_view": np.asarray(local_views, dtype=np.float32),
        }

    def fit(self, global_views, local_views, y):
        keras.backend.clear_session()           # fresh graph for every fit
        keras.utils.set_random_seed(self.seed)

        inputs = self._inputs(global_views, local_views)
        target = np.asarray(y, dtype=np.float32)

        # The newest rows are kept aside to decide when to stop training.
        n = len(target)
        n_val = int(n * self.validation_share) if n >= 100 else 0
        n_fit = n - n_val

        fit_inputs = {k: v[:n_fit] for k, v in inputs.items()}
        fit_target = target[:n_fit]

        train_data = (
            tf.data.Dataset.from_tensor_slices((fit_inputs, fit_target))
            .shuffle(n_fit, seed=self.seed, reshuffle_each_iteration=True)
            .map(_mirror_half)
            .batch(self.batch_size)
        )

        validation_data, callbacks = None, []
        if n_val > 0:
            validation_data = (
                {k: v[n_fit:] for k, v in inputs.items()},
                target[n_fit:],
            )
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience,
                restore_best_weights=True,
            ))

        # Planets and false positives are rarely perfectly balanced.
        positives = float(fit_target.sum())
        negatives = float(len(fit_target) - positives)
        class_weight = {0: 1.0, 1: negatives / max(positives, 1.0)}

        self.model = build_model(inputs["global_view"].shape[1],
                                 inputs["local_view"].shape[1])
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
            ),
            loss="binary_crossentropy",
        )
        self.model.fit(
            train_data,
            epochs=self.epochs,
            validation_data=validation_data,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=0,
        )
        return self

    def predict_proba(self, global_views, local_views):
        """Probability of the planet class for every row (1D array)."""
        if self.model is None:
            raise RuntimeError("Call fit() before predict_proba().")

        if len(global_views) == 0:
            return np.zeros(0)

        probabilities = self.model.predict(
            self._inputs(global_views, local_views),
            batch_size=512,
            verbose=0,
        )
        return np.asarray(probabilities).ravel()