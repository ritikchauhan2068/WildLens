"""Ask questions about processed records (the same thing as the demo's Ask tab).

    python ask.py outputs/first_run/records.jsonl "How many zebras were seen at night?"
    python ask.py outputs/first_run/records.jsonl          # type questions one by one
"""
import argparse
import json

import rag
from question_answering import answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--llm", default=None, help="e.g. Qwen/Qwen2.5-1.5B-Instruct (optional)")
    args = parser.parse_args()

    records = [json.loads(line) for line in open(args.records)]
    llm = rag.load_llm(args.llm) if args.llm else None
    while True:
        question = args.question or input("\nquestion (empty to stop)> ")
        if not question:
            break
        result = answer_question(question, records, llm)
        print(result["answer"])
        print("  understood as:", {k: v for k, v in result["understood"].items() if v})
        for e in result["evidence"][:3]:
            print(f"  - [{e['image']}] {e['summary'][:150]}")
        if args.question:
            break


if __name__ == "__main__":
    main()
