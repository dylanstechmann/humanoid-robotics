"""Command-line entry point for humanoid task and interface audits."""

import argparse
import json
from pathlib import Path

from .links import audit_links
from .task import TaskContractError, audit_task


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TaskContractError(f"cannot read {path}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    task = commands.add_parser("audit-task", help="audit a simulation task contract")
    task.add_argument("task", type=Path)
    task.add_argument("--workspace", type=Path, required=True)
    links = commands.add_parser("audit-links", help="audit cross-project artifact references")
    links.add_argument("manifest", type=Path)
    links.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit_task(_read(args.task), args.workspace) if args.command == "audit-task" else audit_links(
            _read(args.manifest), args.workspace)
    except TaskContractError as error:
        parser.exit(2, f"humanoid robotics audit failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "audit-task" and result["status"] == "blocked":
        raise SystemExit(1)
    if args.command == "audit-links" and not result["active_inputs_compatible"]:
        raise SystemExit(1)
