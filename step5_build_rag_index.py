"""STEP 5: build the RAG knowledge index from the documents in corpus/.

Each document is split into passages, and each passage becomes a vector:
  --method embeddings   MiniLM sentence embeddings (BERT-style transformer)  [default]
  --method tfidf        TF-IDF bag-of-words vectors (statistical baseline)

    python step5_build_rag_index.py
    python step5_build_rag_index.py --method tfidf --out data/rag_index_tfidf     # to compare in evaluate_rag.py

Add your own .md files to corpus/ (copy the header of an existing file) and run it again.
"""
import argparse
from pathlib import Path

import config
import rag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["embeddings", "tfidf"], default="embeddings")
    parser.add_argument("--out", type=Path, default=config.DATA_DIR / "rag_index")
    args = parser.parse_args()

    passages = rag.load_corpus()
    index = rag.build_index(passages, args.method)
    rag.save_index(index, args.out)
    print(f"{len(passages)} passages indexed with {index['method']} -> {args.out}")

    for question in ["Are lions active at night?", "What should rangers do if a person is seen at night?"]:
        top = rag.search(index, question, k=2)
        print(f"  {question} -> " + ", ".join(f"{p['doc_id']} ({p['score']:.2f})" for p in top))


if __name__ == "__main__":
    main()
