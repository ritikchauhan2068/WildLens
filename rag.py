"""RAG = Retrieval-Augmented Generation.

Instead of trusting an LLM's memory (which can HALLUCINATE), we:
  1. RETRIEVE: find the knowledge passages most similar to our question,
  2. AUGMENT: paste them into the prompt,
  3. GENERATE: let the LLM write an answer using only those passages, with citations.

NLP ideas in this file
- TOKENIZATION and STEMMING (NLTK Porter stemmer) to normalise words
- TF-IDF vectors: a statistical bag-of-words representation (the baseline)
- SENTENCE EMBEDDINGS from MiniLM, a small BERT-style transformer (the main method)
- COSINE SIMILARITY between vectors to rank passages (information retrieval)
- PROMPT ENGINEERING and text GENERATION with a Hugging Face LLM (Qwen2.5)
- A HALLUCINATION CHECK: reject generated text that drops or changes facts
"""
import json
import pickle
import re
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer

import config

stemmer = PorterStemmer()


# ================================================================ 1. documents -> chunks
def read_document(path):
    """A corpus file has a small header (id, title, species, type, source) between --- lines, then text."""
    text = Path(path).read_text()
    header, body = {}, text
    if text.startswith("---"):
        _, header_text, body = text.split("---", 2)
        for line in header_text.strip().splitlines():
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
    body = "\n".join(line for line in body.splitlines() if not line.startswith("#"))   # drop "# Title" lines
    return header, body.strip()


def split_into_chunks(text, max_words=200):
    """Long documents are split into passages of ~200 words, keeping paragraphs whole,
    so a retrieved passage is short enough to paste into a prompt."""
    chunks, current = [], []
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        current += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_corpus(folder=config.CORPUS_DIR):
    passages = []
    for path in sorted(Path(folder).glob("*.md")):
        header, body = read_document(path)
        for i, chunk in enumerate(split_into_chunks(body)):
            passages.append({"doc_id": header.get("id", path.stem), "chunk": i, "title": header.get("title", path.stem),
                             "species": header.get("species", "general"), "type": header.get("type", "doc"),
                             "source": header.get("source", ""), "text": f"{header.get('title', '')}. {chunk}"})
    return passages


# ================================================================ 2. text -> vectors
def tokenize_and_stem(text):
    """'Lions are hunting at night' -> ['lion', 'are', 'hunt', 'at', 'night']
    TOKENIZATION splits text into words; STEMMING cuts words to their root so
    'hunting', 'hunts' and 'hunted' all match."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [stemmer.stem(t) for t in tokens]


def make_tfidf_vectors(texts):
    """TF-IDF: a word scores high in a passage if it is frequent there (term frequency)
    but rare across all passages (inverse document frequency)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(tokenizer=tokenize_and_stem, token_pattern=None, ngram_range=(1, 2),
                                 stop_words=[stemmer.stem(w) for w in ["the", "a", "an", "of", "and", "is", "in", "to", "it"]])
    vectors = vectorizer.fit_transform(texts).toarray()
    return vectors, vectorizer


def load_embedding_model():
    """MiniLM: a 6-layer BERT-style transformer trained so that sentences with the same
    meaning get nearby 384-number vectors, even with different words
    ('lion at night' is close to 'nocturnal big cat')."""
    import torch
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")


def normalise(vectors):
    """Scale every vector to length 1, so a dot product = cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8, None)


def build_index(passages, method="embeddings"):
    """method = 'embeddings' (MiniLM) or 'tfidf'. Falls back to TF-IDF if MiniLM cannot be downloaded."""
    texts = [p["text"] for p in passages]
    index = {"method": method, "passages": passages}
    if method == "embeddings":
        try:
            index["model"] = load_embedding_model()
            index["vectors"] = normalise(index["model"].encode(texts))
            return index
        except Exception as error:
            print(f"MiniLM not available ({type(error).__name__}), using TF-IDF instead")
            index["method"] = "tfidf"
    vectors, index["vectorizer"] = make_tfidf_vectors(texts)
    index["vectors"] = normalise(vectors)
    return index


def embed_query(index, text):
    if index["method"] == "embeddings":
        return normalise(index["model"].encode([text]))[0]
    return normalise(index["vectorizer"].transform([text]).toarray())[0]


def save_index(index, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", index["vectors"])
    json.dump({"method": index["method"], "passages": index["passages"]}, open(folder / "passages.json", "w"), indent=1)
    if index["method"] == "tfidf":
        pickle.dump(index["vectorizer"], open(folder / "tfidf.pkl", "wb"))


def load_index(folder):
    folder = Path(folder)
    index = json.load(open(folder / "passages.json"))
    index["vectors"] = np.load(folder / "vectors.npy")
    if index["method"] == "tfidf":
        index["vectorizer"] = pickle.load(open(folder / "tfidf.pkl", "rb"))
    else:
        index["model"] = load_embedding_model()
    return index


# ================================================================ 3. retrieval
def search(index, query, k=5, only=None):
    """Return the k passages most similar to the query.
    Cosine similarity = dot product of unit vectors (1 = same direction, 0 = unrelated).
    `only` filters passages first, e.g. only={"species": "lion"}."""
    scores = index["vectors"] @ embed_query(index, query)
    order = np.argsort(-scores)
    results = []
    for i in order:
        passage = index["passages"][i]
        if only and any(passage.get(key) != value for key, value in only.items()):
            continue
        results.append({**passage, "score": float(scores[i])})
        if len(results) == k:
            break
    return results


# ================================================================ 4. generation with a local LLM
def load_llm(model_name=config.LLM_MODEL):
    """Load an instruction-tuned LLM from Hugging Face. Returns None if it cannot be loaded."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        return {"name": model_name, "tokenizer": tokenizer, "model": model, "device": device}
    except Exception as error:
        print(f"LLM {model_name} not available ({type(error).__name__}); using extractive summaries")
        return None


def generate(llm, system_prompt, user_prompt, max_new_tokens=180):
    """PROMPTING: a chat prompt has a 'system' message (the rules) and a 'user' message (the task).
    We use greedy decoding (always the most likely next token), so the output is repeatable."""
    import torch
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    prompt = llm["tokenizer"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = llm["tokenizer"](prompt, return_tensors="pt").to(llm["device"])
    with torch.no_grad():
        output = llm["model"].generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=llm["tokenizer"].eos_token_id)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return llm["tokenizer"].decode(new_tokens, skip_special_tokens=True).strip()
