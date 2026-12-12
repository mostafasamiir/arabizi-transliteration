"""F6: word embeddings trained FROM SCRATCH on our training split only.

Owner: Member 4. Rule (INTERFACES §7.1): downloaded / pretrained vectors are
external data and give the project a ZERO, so Word2Vec / FastText are trained
here on the Franco side of chunks_train.parquet and nothing else.

Why FastText as well as Word2Vec: Arabizi has many spellings of one word
(3ayz / 3ayez / 3aiz). FastText builds a word's vector from its character
n-grams, so an unseen spelling still gets a sensible vector. This is the
word-level representation in the char-vs-word comparison (notebook 03).

    python -m src.features.word_embeddings --data-dir data --max-chunks 1000000
    -> data/processed/word2vec_franco.model, fasttext_franco.model

Usage:
    from src.features.word_embeddings import load_embeddings
    vectors = load_embeddings("data/processed/fasttext_franco.model")
    vectors["3ayz"]                       # 100 numbers
    vectors.most_similar("3ayz")          # 3ayez, 3aiz, 3ayza ... (learned from the data)
"""

import argparse
from pathlib import Path

from src.preprocessing.tokenizer import tokenize_words


# Punctuation glued to a word ("kbir," / "eh?") is cut off. The apostrophe is kept: 3' = غ.
PUNCTUATION = ".,!?؟،:;\"()[]"


def words_of(text):
    """Franco words of one text, without punctuation at their ends."""
    words = [w.strip(PUNCTUATION) for w in tokenize_words(text)]
    return [w for w in words if w]


def franco_sentences(chunks_path, max_chunks=1_000_000):
    """Lists of Franco words, one list per training chunk (read row group by row group)."""
    import pyarrow.parquet as pq
    source = pq.ParquetFile(chunks_path)
    sentences = []
    for i in range(source.num_row_groups):
        for text in source.read_row_group(i, columns=["Franco_clean"])["Franco_clean"].to_pylist():
            sentences.append(words_of(text))
            if len(sentences) >= max_chunks:
                return sentences
    return sentences


def train_embeddings(sentences, kind="fasttext", size=100, window=5, min_count=5, epochs=5, seed=42):
    """Train Word2Vec or FastText (skip-gram) on our sentences; returns the word vectors."""
    from gensim.models import FastText, Word2Vec
    model_class = FastText if kind == "fasttext" else Word2Vec
    model = model_class(sentences=sentences, vector_size=size, window=window, min_count=min_count,
                        sg=1, epochs=epochs, seed=seed, workers=4)
    return model.wv


def load_embeddings(path):
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(path))


def main():
    parser = argparse.ArgumentParser(description="Train F6 word embeddings on the training chunks only.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="default: <data-dir>/processed")
    parser.add_argument("--max-chunks", type=int, default=1_000_000)
    args = parser.parse_args()

    out = args.output_dir or args.data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    sentences = franco_sentences(args.data_dir / "processed" / "chunks_train.parquet", args.max_chunks)
    print(f"{len(sentences):,} training chunks")
    for kind in ("word2vec", "fasttext"):
        vectors = train_embeddings(sentences, kind=kind)
        vectors.save(str(out / f"{kind}_franco.model"))
        print(f"{kind}: {len(vectors.index_to_key):,} words -> {out / f'{kind}_franco.model'}")
        for word in ("3ayz", "7aga", "ana"):
            if word in vectors.key_to_index:
                print(f"  {word}: {[w for w, _ in vectors.most_similar(word, topn=5)]}")


if __name__ == "__main__":
    main()
