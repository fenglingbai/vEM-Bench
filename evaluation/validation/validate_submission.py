#!/usr/bin/env python3
"""Public preflight for one submission; never reads private GT or scorers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contract_lib import load_json_object, load_registry, load_yaml_object, report, select_task, validate_submission_contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-card", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--submission-root", type=Path)
    parser.add_argument("--contract-only", action="store_true", help="do not open prediction artifacts")
    parser.add_argument("--check-values", choices=("none", "sample", "full"), default="sample")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    task = select_task(load_yaml_object(args.task_card.resolve()), args.task_id)
    submission = load_json_object(args.submission.resolve())
    root = (args.submission_root or args.submission.parent).resolve()
    findings = validate_submission_contract(task, submission, load_registry(), root, not args.contract_only, args.check_values)
    output = report(str(task.get("task_id")), findings, mode="contract_only" if args.contract_only else "artifact", submission=str(args.submission.resolve()))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False))
    raise SystemExit(0 if output["passed"] else 1)


if __name__ == "__main__":
    main()
