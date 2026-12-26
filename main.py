import runpy, sys, time
from pathlib import Path

CODE = Path(__file__).resolve().parent / "code"
sys.path.insert(0, str(CODE))
STAGES = {int(p.name[:2]): p for p in sorted(CODE.glob("[0-9][0-9]_*.py"))}

def parse(args):
    """'5', '2-5', '4-', '-3'; nothing means every stage."""
    picked = []
    for a in args or ["-"]:
        lo, dash, hi = a.partition("-")
        picked += range(int(lo or min(STAGES)), int(hi or max(STAGES)) + 1) if dash else [int(a)]
    if bad := sorted(set(picked) - set(STAGES)):
        sys.exit(f"unknown stage(s) {bad}; available: {sorted(STAGES)}")
    return sorted(set(picked))


if __name__ == "__main__":
    start = time.time()
    for s in parse(sys.argv[1:]):
        t = time.time()
        print(f"\n===== stage {s}  {STAGES[s].name}", flush=True)
        runpy.run_path(str(STAGES[s]), run_name="__main__")
        print(f"===== done in {time.time() - t:.0f} s", flush=True)
    print(f"finished in {(time.time() - start) / 60:.1f} min")
