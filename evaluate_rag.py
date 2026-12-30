"""Evaluate the RAG layer.

1. RETRIEVAL: 30 hand-written questions (rag_eval_questions.jsonl), each with the document that
   answers it. recall@k = share of questions whose right document is in the top k results.
   MRR (mean reciprocal rank) = average of 1/rank. Run it for TF-IDF and for embeddings to compare.
2. SUMMARIES (from run_folder.py output): do they keep every species and count (faithfulness),
   do they cite sources, are the citations valid?
3. QUESTION ANSWERING: questions generated from the records, answers checked against pandas.

    python evaluate_rag.py --index data/rag_index --records outputs/first_run/records.jsonl
    python evaluate_rag.py --index data/rag_index_tfidf
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

import config
import rag
from question_answering import answer_question
from summary import keeps_the_facts
from helpers import common_name


def evaluate_retrieval(index, questions_file):
    rows = []
    for line in open(questions_file):
        q = json.loads(line)
        top5 = [p["doc_id"] for p in rag.search(index, q["question"], k=5)]
        rank = next((i + 1 for i, doc in enumerate(top5) if doc in q["relevant"]), None)
        rows.append({"question": q["question"], "rank": rank})
    df = pd.DataFrame(rows)
    return {"method": index["method"], "questions": len(df),
            "recall@1": float((df["rank"] == 1).mean()), "recall@3": float((df["rank"] <= 3).mean()),
            "recall@5": float(df["rank"].notna().mean()), "MRR": float((1 / df["rank"]).fillna(0).mean()),
            "missed": df[df["rank"].isna()]["question"].tolist()}


def evaluate_summaries(records):
    with_animals = [r for r in records if r["observations"]]
    if not with_animals:
        return {}
    faithful = cited = valid = from_llm = 0
    for r in with_animals:
        numbers = [int(n) for n in re.findall(r"\[(\d+)\]", r["summary"])]
        faithful += keeps_the_facts(r["summary"], r)
        cited += bool(numbers)
        valid += bool(numbers) and all(1 <= n <= len(r["sources"]) for n in numbers)
        from_llm += r["summary_mode"] == "llm"
    n = len(with_animals)
    return {"records": n, "keeps_all_facts": faithful / n, "has_citation": cited / n,
            "citations_valid": valid / n, "written_by_llm": from_llm / n}


def evaluate_question_answering(records):
    rows = []
    for species in sorted({o["species"] for r in records for o in r["observations"]} - {"unclassified animal"}):
        name = common_name(species)
        plural = name if name.endswith(("buffalo", "wildebeest", "eland", "impala", "topi")) else name + "s"
        for question, night in [(f"How many {plural} were seen?", False), (f"How many {plural} were seen at night?", True)]:
            expected = sum(1 for r in records if not r["empty"] and any(o["species"] == species for o in r["observations"])
                           and (not night or r["time_of_day"] in ("night", "twilight")))
            answer = answer_question(question, records)["answer"]
            correct = str(expected) in answer if expected else answer.startswith("No ")
            rows.append({"question": question, "expected_images": expected, "answer": answer, "correct": correct})
    df = pd.DataFrame(rows)
    return {"questions": len(df), "accuracy": float(df["correct"].mean()) if len(df) else None,
            "wrong": df[~df["correct"]].head(5)[["question", "answer"]].to_dict("records") if len(df) else []}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=config.DATA_DIR / "rag_index")
    parser.add_argument("--records", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=config.RUNS_DIR / "eval_rag")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = {"retrieval": evaluate_retrieval(rag.load_index(args.index), config.PROJECT_DIR / "rag_eval_questions.jsonl")}
    if args.records:
        records = [json.loads(line) for line in open(args.records)]
        results["summaries"] = evaluate_summaries(records)
        results["question_answering"] = evaluate_question_answering(records)
    json.dump(results, open(args.out / f"metrics_{results['retrieval']['method']}.json", "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
