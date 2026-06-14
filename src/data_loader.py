"""
data_loader.py
--------------
Handles fetching and reading the training corpus.

The Tiny Shakespeare dataset (~1 MB) is downloaded once from a public URL
and cached at data/shakespeare.txt.  Subsequent calls read from disk.
"""

import os

import requests


# Public URL for the Tiny Shakespeare dataset (hosted on GitHub / Karpathy's char-rnn repo)
DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

# Default local path relative to the project root
DEFAULT_DATA_PATH = os.path.join("data", "shakespeare.txt")


def load(data_path: str = DEFAULT_DATA_PATH) -> str:
    """
    Load the Tiny Shakespeare corpus as a plain string.

    If the file already exists at *data_path* it is read from disk.
    Otherwise it is downloaded from DATASET_URL and saved before returning.

    Parameters
    ----------
    data_path : str
        Path where the dataset should be stored locally.

    Returns
    -------
    str
        The full text corpus as a single Python string.

    Raises
    ------
    RuntimeError
        If the download fails (non-200 HTTP status).
    """
    if os.path.exists(data_path):
        print(f"[DataLoader] Dataset found at '{data_path}'. Reading from disk...")
        with open(data_path, "r", encoding="utf-8") as f:
            corpus = f.read()
        print(f"[DataLoader] Loaded {len(corpus):,} characters from disk.")
        return corpus

    # File not present — download it
    print(f"[DataLoader] Downloading dataset from:\n  {DATASET_URL}")
    response = requests.get(DATASET_URL, timeout=30)

    if response.status_code != 200:
        raise RuntimeError(
            f"Failed to download dataset from '{DATASET_URL}'. "
            f"HTTP status code: {response.status_code}"
        )

    corpus = response.text

    # Cache to disk
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    with open(data_path, "w", encoding="utf-8") as f:
        f.write(corpus)

    print(f"[DataLoader] Download complete. Saved {len(corpus):,} characters to '{data_path}'.")
    return corpus
