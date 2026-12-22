import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers


def train_health_model(dataset: pd.DataFrame, epochs: int = 300):
    df = pd.get_dummies(
        dataset.copy(),
        columns=["sex", "smoker", "region"],
        drop_first=True,
        dtype=float,
    )
    train_dataset = df.sample(frac=0.8, random_state=0)
    test_dataset = df.drop(train_dataset.index)

    train_labels = train_dataset.pop("expenses")
    test_labels = test_dataset.pop("expenses")

    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(np.asarray(train_dataset, dtype=np.float32))

    model = keras.Sequential([
        normalizer,
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.05),
        loss="mae",
        metrics=["mae", "mse"],
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_mae",
        patience=30,
        restore_best_weights=True,
    )
    model.fit(
        np.asarray(train_dataset, dtype=np.float32),
        np.asarray(train_labels, dtype=np.float32),
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )
    return model, test_dataset, test_labels
