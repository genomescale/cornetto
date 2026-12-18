"""Command-line entry point for discovery and screening."""
import argparse
import csv
import json
import sys

from intermezzo.storage import check_destination, read_json

from . import defaults, discover, discover_cohort, fit, read_matrix, save, screen


def parser():
    root = argparse.ArgumentParser(prog="cornetto", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("defaults", help="print the scientific discovery settings as JSON")
    for cmd in ("fit", "discover", "screen", "cohort"):
        p = commands.add_parser(cmd, argument_default=argparse.SUPPRESS)
        p.add_argument("--out", required=True, help="new result directory")
        p.add_argument("--counts", required=cmd != "fit", help="original count matrix TSV")
        if cmd == "screen":
            p.add_argument("--exposures", required=True, help="original-scale exposure matrix TSV")
            continue
        p.add_argument("--settings", help="JSON object of scientific settings")
        p.add_argument("--seed", type=int)
        p.add_argument("--initialization")
        p.add_argument("--embedding-dimension", type=int)
        p.add_argument("--max-iter", type=int)
        p.add_argument("--min-iter", type=int)
        p.add_argument("--check-interval", type=int)
        p.add_argument("--tolerance", type=float)
        if cmd == "fit":
            p.add_argument("--prepared", required=True, help="prepared fitting matrix TSV")
            p.add_argument("--rank", required=True, type=int)
            continue
        p.add_argument("--workers", type=int)
        p.add_argument("--detail", action=argparse.BooleanOptionalAction)
        for name in ("min-rank", "max-rank", "replicates"):
            p.add_argument("--" + name, type=int)
        for name in ("bootstrap", "normalize"):
            p.add_argument("--" + name, action=argparse.BooleanOptionalAction)
        p.add_argument("--filter", type=lambda s: None if s == "none" else s)
        for name in ("consensus", "selection", "gap-distance"):
            p.add_argument("--" + name)
        p.add_argument("--burden-multiplier", type=lambda s: None if s == "none" else float(s))
        for name in ("filter-multiplier", "filter-alpha", "tail-percentile", "mean-threshold",
                     "min-threshold", "retention-threshold", "selection-alpha"):
            p.add_argument("--" + name, type=float)
    return root


def main(argv=None):
    root = parser()
    args = vars(root.parse_args(argv))
    command = args.pop("command")
    if command == "defaults":
        print(json.dumps(dict(defaults()), indent=2))
        return
    out = args.pop("out")
    try:
        check_destination(out)
        config = read_json(args.pop("settings")) if "settings" in args else {}
        if not isinstance(config, dict):
            raise ValueError("settings must be a JSON object")
        counts = read_matrix(args.pop("counts"), numeric="counts") if "counts" in args else None
        if command == "fit":
            y = read_matrix(args.pop("prepared"))
            result = fit(y, args.pop("rank"), X=counts, **(config | args))
        elif command == "screen":
            result = screen(counts, read_matrix(args["exposures"]))
        else:
            func = discover if command == "discover" else discover_cohort
            result = func(counts, **(config | args))
        save(result, out)
        for message in result.warnings:
            print(f"warning: {message}", file=sys.stderr)
        print(out)
    except (ValueError, ArithmeticError, TypeError, RuntimeError, OSError, csv.Error) as e:
        root.error(f"{command}: {e}")
