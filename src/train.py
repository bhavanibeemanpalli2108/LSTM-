"""
train.py
--------
Manages the model training loop with EarlyStopping and ModelCheckpoint callbacks.

After training:
  - Best model weights are saved to models/best_model.keras
  - Final model is saved to models/lstm_model.keras
  - Tokenizer is saved to models/tokenizer.pkl
  - Training history is saved to models/training_history.json
"""

import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.utils import save_tokenizer, save_history


# ---------------------------------------------------------------------------
# File paths for saved artefacts
# ---------------------------------------------------------------------------
BEST_MODEL_PATH = os.path.join("models", "best_model.keras")
FINAL_MODEL_PATH = os.path.join("models", "lstm_model.keras")
TOKENIZER_PATH = os.path.join("models", "tokenizer.pkl")
HISTORY_PATH = os.path.join("models", "training_history.json")


def train(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    tokenizer,
    epochs: int = 20,
    batch_size: int = 128,
) -> dict:
    """
    Train the LSTM model and persist all artefacts.

    Callbacks used:
      - EarlyStopping : stops when val_loss hasn't improved for 3 epochs;
                        restores the best weights automatically.
      - ModelCheckpoint: saves the model to BEST_MODEL_PATH whenever
                        val_loss reaches a new minimum.

    Parameters
    ----------
    model : tensorflow.keras.Sequential
        Compiled model from model.build_model().
    X_train : np.ndarray
        Training input sequences, shape (n_train, sequence_length).
    y_train : np.ndarray
        Training labels, shape (n_train, vocab_size).
    X_val : np.ndarray
        Validation input sequences, shape (n_val, sequence_length).
    y_val : np.ndarray
        Validation labels, shape (n_val, vocab_size).
    tokenizer : keras Tokenizer
        Fitted tokenizer to persist alongside the model.
    epochs : int
        Maximum number of training epochs (default 20).
    batch_size : int
        Mini-batch size for gradient updates (default 128).

    Returns
    -------
    history_dict : dict
        Dictionary of metric name -> list of per-epoch values,
        e.g. {'loss': [...], 'accuracy': [...], 'val_loss': [...], ...}
    """
    os.makedirs("models", exist_ok=True)

    # ------------------------------------------------------------------
    # Callback 1: EarlyStopping
    # Monitor validation loss; stop if it doesn't improve for 3 epochs.
    # restore_best_weights=True means the model reverts to its best state.
    # ------------------------------------------------------------------
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Callback 2: ModelCheckpoint
    # Saves a checkpoint whenever val_loss improves.
    # ------------------------------------------------------------------
    checkpoint = ModelCheckpoint(
        filepath=BEST_MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print(
        f"\n[Trainer] Starting training...\n"
        f"  Max epochs : {epochs}\n"
        f"  Batch size : {batch_size}\n"
        f"  Training samples   : {len(X_train):,}\n"
        f"  Validation samples : {len(X_val):,}\n"
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, checkpoint],
        verbose=1,
    )

    # ------------------------------------------------------------------
    # Persist artefacts
    # ------------------------------------------------------------------
    print("\n[Trainer] Training complete. Saving artefacts...")

    # Save the final model (weights after last epoch / best after early stop)
    model.save(FINAL_MODEL_PATH)
    print(f"[Trainer] Final model saved to '{FINAL_MODEL_PATH}'.")

    # Save the tokenizer
    save_tokenizer(tokenizer, TOKENIZER_PATH)

    # Save training history
    save_history(history.history, HISTORY_PATH)

    print("[Trainer] All artefacts saved successfully.")

    return history.history
