"""
model.py
--------
Defines and builds the LSTM model architecture.

Architecture (in order):
  1. Embedding layer    – maps token IDs to dense vectors
  2. LSTM layer         – 128 units, captures sequential word patterns
  3. Dense hidden layer – 128 units, ReLU activation, feature mixing
  4. Dense output layer – vocab_size units, Softmax activation (probability distribution)

Loss    : categorical_crossentropy
Optimizer: Adam (default learning rate)
Metric  : accuracy
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense


def build_model(
    vocab_size: int,
    sequence_length: int,
    embedding_dim: int = 100,
    lstm_units: int = 128,
    dense_units: int = 128,
) -> Sequential:
    """
    Construct, compile, and return the LSTM next-word prediction model.

    Parameters
    ----------
    vocab_size : int
        Total number of unique tokens (including the 0 padding index).
        Determines the Embedding input dimension and the output layer size.
    sequence_length : int
        Length of each input sequence. Sets the Embedding input_length.
    embedding_dim : int
        Dimensionality of the token embedding vectors (default 100).
    lstm_units : int
        Number of units in the LSTM layer (default 128).
    dense_units : int
        Number of units in the hidden Dense layer (default 128).

    Returns
    -------
    model : tensorflow.keras.Sequential
        Compiled Keras Sequential model ready for training.
    """
    model = Sequential(name="LSTM_NextWordPredictor")

    # -----------------------------------------------------------------------
    # Layer 1: Embedding
    # Converts each integer token ID into a dense vector of size embedding_dim.
    # input_dim  = vocab_size  (one slot per possible token)
    # output_dim = embedding_dim (size of each embedding vector)
    # input_length = sequence_length (how many tokens per input row)
    # -----------------------------------------------------------------------
    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=sequence_length,
            name="embedding",
        )
    )

    # -----------------------------------------------------------------------
    # Layer 2: LSTM
    # Processes the sequence of embeddings and outputs a single context vector.
    # 128 units balances capacity and training speed for a beginner project.
    # -----------------------------------------------------------------------
    model.add(
        LSTM(
            units=lstm_units,
            name="lstm",
        )
    )

    # -----------------------------------------------------------------------
    # Layer 3: Dense hidden layer
    # Mixes LSTM features with a non-linear transformation before the output.
    # ReLU keeps gradients healthy and is standard for hidden layers.
    # -----------------------------------------------------------------------
    model.add(
        Dense(
            units=dense_units,
            activation="relu",
            name="dense_hidden",
        )
    )

    # -----------------------------------------------------------------------
    # Layer 4: Dense output layer
    # One unit per vocabulary token; Softmax converts raw scores to a
    # probability distribution so we can pick the most likely next word.
    # -----------------------------------------------------------------------
    model.add(
        Dense(
            units=vocab_size,
            activation="softmax",
            name="dense_output",
        )
    )

    # -----------------------------------------------------------------------
    # Compile
    # -----------------------------------------------------------------------
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    print("[Model] Architecture built and compiled.")
    model.summary()

    return model
