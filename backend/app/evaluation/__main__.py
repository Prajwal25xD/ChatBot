"""Command-line evaluation:  python -m app.evaluation [--no-faults] [--json out.json]"""
from __future__ import annotations

import argparse
import json
import logging

from app.core.logging import configure_logging
from app.database.connection import close_db, init_db
from app.evaluation.runner import EvaluationRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation dataset.")
    parser.add_argument("--no-faults", action="store_true", help="skip the fault-injection test")
    parser.add_argument("--json", help="write the full result (metrics + per-question rows) here")
    args = parser.parse_args()

    configure_logging("WARNING")
    logging.getLogger("app").setLevel(logging.WARNING)
    init_db()
    try:
        result = EvaluationRunner().run(inject_faults=not args.no_faults)
    finally:
        close_db()

    print(json.dumps(result["metrics"], indent=2))
    print("\nPer question:")
    for row in result["per_item"]:
        flags = []
        if row["answerable"] and row.get("answer_correctness", 1) < 1:
            flags.append(f"correctness={row['answer_correctness']:.2f}")
        if not row["abstention_correct"]:
            flags.append("ABSTENTION-WRONG")
        if row.get("recall_at_k", 1) < 1:
            flags.append(f"recall={row['recall_at_k']:.2f}")
        fault = row.get("fault_injection")
        if fault and not (fault["detected"] and fault["restored"]):
            flags.append(f"fault(detected={fault['detected']}, restored={fault['restored']})")
        print(f"  {row['id']} {row['status']:<22} attempts={row['correction_attempts']} "
              f"{'  '.join(flags)}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, default=str)


if __name__ == "__main__":
    main()
