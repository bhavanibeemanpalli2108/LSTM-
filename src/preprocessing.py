"""
preprocessing.py
----------------
Text cleaning, tokenization, sequence generation, padding, and train/val split.

Pipeline
--------
1. clean()           – lowercase + strip non-essential characters
2. tokenize()        – fit Keras Tokenizer, encode corpus to integer list
3. generate_sequences() – build n-gram input/label pairs
4. split()           – 80/20 train / validation split
"""

import re
from typing import Tuple, List

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------------------------------------------------------------------
# Step 1 — Text Cleaning
# ---------------------------------------------------------------------------

def clean(corpus: str) -> str:
    """
    Normalise raw corpus text.

    Steps applied (in order):
      1. Convert to lowercase.
      2. Remove characters that are not alphabetic, whitespace, or common
         punctuation (. , ! ? ').
      3. Collapse multiple whitespace characters into a single space.
      4. Strip leading/trailing whitespace.

    Parameters
    ----------
    corpus : str
        Raw text string returned by data_loader.load().

    Returns
    -------
    str
        Cleaned, normalised text.
    """
    # 1. Lowercase
    text = corpus.lower()

    # 2. Keep only letters, whitespace, and selected punctuation
    text = re.sub(r"[^a-z\s.,!?']", " ", text)

    # 3. Collapse runs of whitespace to a single space
    text = re.sub(r"\s+", " ", text)

    # 4. Strip edges
    text = text.strip()

    print(f"[Preprocessor] Cleaning complete. Corpus length: {len(text):,} characters.")
    return text


# ---------------------------------------------------------------------------
# Step 2 — Tokenization
# ---------------------------------------------------------------------------

def tokenize(corpus: str) -> Tuple[Tokenizer, List[int]]:
    """
    Fit a Keras Tokenizer on the corpus and encode it to a token ID list.

    The tokenizer uses word-level splitting, filters only standard punctuation
    that was already removed in clean(), and reserves index 1 for the
    out-of-vocabulary token <OOV>.

    Parameters
    ----------
    corpus : str
        Cleaned corpus string from clean().

    Returns
    -------
    tokenizer : Tokenizer
        Fitted Keras Tokenizer with word_index populated.
    token_list : List[int]
        The full corpus encoded as a list of integer token IDs.
    """
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts([corpus])

    # Encode the full corpus — texts_to_sequences returns a list-of-lists,
    # so we take element 0 to get the flat integer list.
    token_list: List[int] = tokenizer.texts_to_sequences([corpus])[0]

    vocab_size = len(tokenizer.word_index) + 1  # +1 for the 0 padding index
    print(
        f"[Preprocessor] Tokenization complete.\n"
        f"  Vocabulary size : {vocab_size:,} unique tokens\n"
        f"  Token list length: {len(token_list):,}"
    )
    return tokenizer, token_list


# ---------------------------------------------------------------------------
# Step 3 — Sequence Generation & Padding
# ---------------------------------------------------------------------------

def generate_sequences(
    token_list: List[int],
    sequence_length: int = 10,
    vocab_size: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert the token list into padded input sequences and one-hot labels.

    For each position i from sequence_length to end of token_list:
      - features : token_list[i - sequence_length : i]  (length = sequence_length)
      - label    : token_list[i]

    All feature rows are already exactly sequence_length long (no padding needed
    when slicing exactly), but pad_sequences is called with padding='pre' for
    robustness and consistency with the inference path.

    Labels are one-hot encoded to shape (n_samples, vocab_size) using
    to_categorical.

    Parameters
    ----------
    token_list : List[int]
        Integer-encoded corpus from tokenize().
    sequence_length : int
        Number of preceding tokens to use as context (default 10).
    vocab_size : int, optional
        Total vocabulary size (len(tokenizer.word_index) + 1).
        If None, derived from max(token_list) + 1.  Always pass this
        explicitly from main.py so that the model output layer and the
        one-hot label matrix have the same dimension.

    Returns
    -------
    X : np.ndarray, shape (n_samples, sequence_length)
        Padded input sequences.
    y : np.ndarray, shape (n_samples, vocab_size)
        One-hot encoded labels.
    """
    if vocab_size is None:
        vocab_size = max(token_list) + 1  # fallback: 1-based index

    input_sequences = []
    labels = []

    for i in range(sequence_length, len(token_list)):
        # Context window
        seq = token_list[i - sequence_length: i]
        # Next token
        label = token_list[i]
        input_sequences.append(seq)
        labels.append(label)

    # Pad to uniform length (pre-padding with zeros)
    X = pad_sequences(input_sequences, maxlen=sequence_length, padding="pre")
    X = np.array(X)

    # Store labels as integer indices (sparse).
    # We use sparse_categorical_crossentropy in the model so we don't need to
    # build a one-hot matrix (which would be ~19 GB for this dataset).
    y = np.array(labels, dtype=np.int32)

    print(
        f"[Preprocessor] Sequence generation complete.\n"
        f"  Sequences generated : {len(X):,}\n"
        f"  Input shape         : {X.shape}\n"
        f"  Label shape         : {y.shape}"
    )
    return X, y


# ---------------------------------------------------------------------------
# Step 4 — Train / Validation Split
# ---------------------------------------------------------------------------

def split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split sequences into training and validation sets (80 / 20 by default).

    Parameters
    ----------
    X : np.ndarray
        Padded input sequences.
    y : np.ndarray
        One-hot encoded labels.
    test_size : float
        Fraction of data reserved for validation (default 0.2 = 20 %).
    random_state : int
        Random seed for reproducible splits (default 42).

    Returns
    -------
    X_train, X_val, y_train, y_val : np.ndarray
        Four arrays ready for model.fit().
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(
        f"[Preprocessor] Train/Val split complete.\n"
        f"  Training samples   : {len(X_train):,}\n"
        f"  Validation samples : {len(X_val):,}"
    )
    return X_train, X_val, y_train, y_val
