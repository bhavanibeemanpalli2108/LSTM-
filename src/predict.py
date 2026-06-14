"""
predict.py
----------
Loads the saved LSTM model and tokenizer, then provides
predict_next_word() for inference.

Usage (from project root):
    from src.predict import predict_next_word
    word = predict_next_word("to be or not to")
    print(word)  # e.g. "be"
"""

import os

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.utils import load_tokenizer


# ---------------------------------------------------------------------------
# Default artefact paths (relative to project root)
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = os.path.join("models", "lstm_model.keras")
DEFAULT_TOKENIZER_PATH = os.path.join("models", "tokenizer.pkl")

# Sequence length used during training — must match preprocessing
SEQUENCE_LENGTH = 10


def predict_next_word(
    sentence: str,
    model_path: str = DEFAULT_MODEL_PATH,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
    sequence_length: int = SEQUENCE_LENGTH,
) -> str:
    """
    Predict the single most likely next word for a given seed sentence.

    Steps:
      1. Validate that saved artefacts exist.
      2. Load the model and tokenizer from disk.
      3. Tokenize and encode the seed sentence.
      4. Pre-pad the sequence to *sequence_length*.
      5. Run a forward pass and pick the argmax token.
      6. Map the token ID back to a word string.

    Parameters
    ----------
    sentence : str
        Seed text (one or more words).  Can be any length; it will be
        truncated / padded to *sequence_length* automatically.
    model_path : str
        Path to the saved Keras model file (.keras).
    tokenizer_path : str
        Path to the pickled Keras Tokenizer file (.pkl).
    sequence_length : int
        Number of tokens the model was trained on (default 10).

    Returns
    -------
    str
        The predicted next word as a lowercase string.
        Returns "<unknown>" if the predicted index has no word mapping.

    Raises
    ------
    FileNotFoundError
        If either the model or tokenizer file is missing, with a message
        instructing the user to run training first.
    """
    # ------------------------------------------------------------------
    # 1. Guard — artefacts must exist
    # ------------------------------------------------------------------
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Please run 'python main.py' to train the model first."
        )
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(
            f"Tokenizer not found at '{tokenizer_path}'. "
            "Please run 'python main.py' to train the model first."
        )

    # ------------------------------------------------------------------
    # 2. Load artefacts
    # ------------------------------------------------------------------
    model = load_model(model_path)
    tokenizer = load_tokenizer(tokenizer_path)

    # ------------------------------------------------------------------
    # 3. Encode the seed sentence
    # texts_to_sequences handles OOV tokens via the <OOV> index.
    # ------------------------------------------------------------------
    token_list = tokenizer.texts_to_sequences([sentence.lower()])[0]

    # ------------------------------------------------------------------
    # 4. Pad / truncate to sequence_length
    # ------------------------------------------------------------------
    token_list = pad_sequences(
        [token_list],
        maxlen=sequence_length,
        padding="pre",
    )

    # ------------------------------------------------------------------
    # 5. Forward pass
    # model.predict returns shape (1, vocab_size); take row 0.
    # ------------------------------------------------------------------
    predictions = model.predict(token_list, verbose=0)[0]

    # Argmax gives the index of the most probable next token
    predicted_index = int(np.argmax(predictions))

    # ------------------------------------------------------------------
    # 6. Map index back to word
    # index_word is the reverse mapping {int: str} in the tokenizer.
    # ------------------------------------------------------------------
    predicted_word = tokenizer.index_word.get(predicted_index, "<unknown>")

    return predicted_word
