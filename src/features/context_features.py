"""Context features (stretch goal): neighbouring words and the previous chunk.

Owner: Member 4. Two small helpers, kept simple:

* word_windows(text, size): every word with the words just before and after it.
  Used with F6: a word's vector can be averaged with its neighbours' vectors, so
  "el" next to "bet" and "el" next to "gam3a" are told apart by context.
* with_previous_chunk(chunks): each chunk paired with the chunk before it in the
  same row. INTERFACES §3.4 allows a model to READ the previous chunk as extra
  context, as long as it only outputs its own chunk.

    >>> word_windows("ana 3ayza aroo7", size=1)
    [('ana', ['3ayza']), ('3ayza', ['ana', 'aroo7']), ('aroo7', ['3ayza'])]
    >>> with_previous_chunk(["ana gay.", "enta fein?"])
    [('', 'ana gay.'), ('ana gay.', 'enta fein?')]
"""

from src.features.word_embeddings import words_of


def word_windows(text, size=2):
    """[(word, [neighbour words within `size` on each side]), ...]"""
    words = words_of(text)
    windows = []
    for i, word in enumerate(words):
        before = words[max(0, i - size):i]
        after = words[i + 1:i + 1 + size]
        windows.append((word, before + after))
    return windows


def context_vector(text, vectors, size=2):
    """For every word: the average F6 vector of the word and its neighbours (numpy arrays)."""
    import numpy as np
    result = []
    for word, neighbours in word_windows(text, size):
        found = [vectors[w] for w in [word] + neighbours if w in vectors]
        if found:
            result.append(np.mean(found, axis=0))
        else:
            result.append(np.zeros(vectors.vector_size))
    return result


def with_previous_chunk(chunks):
    """[(previous chunk text or "", chunk text), ...] for the chunks of one row, in order."""
    pairs = []
    previous = ""
    for chunk in chunks:
        pairs.append((previous, chunk))
        previous = chunk
    return pairs
