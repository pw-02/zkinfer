"""Plan paper experiments. Paid execution is deliberately gated."""
import argparse
import json
from pathlib import Path
from .runner import plan

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", default="serving")
    p.add_argument("--system", nargs="+")
    p.add_argument("--workload", nargs="+")
    p.add_argument("--nodes", nargs="+", type=int)
    p.add_argument("--bursts", nargs="+", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    runs = list(plan(a.campaign, a.system, a.workload, a.nodes, a.bursts,
                     a.repeats, a.overrides))
    if not a.dry_run:
        p.error("Distributed execution is not enabled: validate storage, remote lifecycle and proof-completion reporting first. Use --dry-run.")
    data = json.dumps(runs, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(data + "\n")
    else:
        print(data)
    print(f"Planned {len(runs)} trials; {sum(bool(r['blocker']) for r in runs)} blocked by runtime work.")

if __name__ == "__main__":
    main()
