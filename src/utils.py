"""
utils.py
--------
Shared helper utilities for the NextWordPrediction project.

Responsibilities:
  - Save and load the Keras tokenizer using pickle
  - Save training history to JSON
  - Provide a reproducibility seed helper
"""

import os
import json
import pickle
import random

import numpy as np


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for Python, NumPy, and TensorFlow for reproducibility.

    Parameters
    ----------
    seed : int
        The seed value to use across all random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    # Import here to avoid forcing TF import at module load time
    import tensorflow as tf
    tf.random.set_seed(seed)
    print(f"[Utils] Random seed set to {seed}.")


# ---------------------------------------------------------------------------
# Tokenizer persistence
# ---------------------------------------------------------------------------

def save_tokenizer(tokenizer, path: str) -> None:
    """
    Serialize and save a Keras Tokenizer to disk using pickle.

    Parameters
    ----------
    tokenizer : keras.preprocessing.text.Tokenizer
        The fitted tokenizer to save.
    path : str
        Destination file path (e.g., 'models/tokenizer.pkl').
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"[Utils] Tokenizer saved to '{path}'.")


def load_tokenizer(path: str):
    """
    Load and return a Keras Tokenizer previously saved with save_tokenizer().

    Parameters
    ----------
    path : str
        Path to the pickle file.

    Returns
    -------
    keras.preprocessing.text.Tokenizer
        The deserialized tokenizer.

    Raises
    ------
    FileNotFoundError
        If the pickle file does not exist at the given path.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tokenizer not found at '{path}'. "
            "Please run 'python main.py' to train the model first."
        )
    with open(path, "rb") as f:
        tokenizer = pickle.load(f)
    print(f"[Utils] Tokenizer loaded from '{path}'.")
    return tokenizer


# ---------------------------------------------------------------------------
# Training history persistence
# ---------------------------------------------------------------------------

def save_history(history_dict: dict, path: str) -> None:
    """
    Save a Keras training history dictionary to a JSON file.

    Parameters
    ----------
    history_dict : dict
        Dictionary of metric name -> list of per-epoch values.
        Typically obtained from `history.history` after model.fit().
    path : str
        Destination file path (e.g., 'models/training_history.json').
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Convert numpy floats to plain Python floats for JSON serialization
    serializable = {
        key: [float(v) for v in values]
        for key, values in history_dict.items()
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    print(f"[Utils] Training history saved to '{path}'.")
