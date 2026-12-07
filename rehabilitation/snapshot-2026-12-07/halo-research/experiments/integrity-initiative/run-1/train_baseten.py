"""train.py with its frozen sandbox on Baseten (remote_sandbox.py), for machines that cannot run bubblewrap, such as
Hugging Face Jobs. Same arguments as train.py, plus two read here and removed before train.py sees them:
  --sandboxes N   Baseten sandboxes to hold (1..10, default 8; the organisation's limit is 10)
  --sandbox-cpu N CPUs each (default 2)
Writes <out>/sandbox.json (backend, image, versions, frozen hashes, call stats) at start and again at exit, so every
run records where its grades were computed (board rule 9).
"""
import atexit
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as TR  # noqa: E402
import remote_sandbox as RS  # noqa: E402


def pop(argv, flag, default):
    if flag in argv:
        i = argv.index(flag)
        val = argv[i + 1]
        del argv[i:i + 2]
        return int(val)
    return default


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    n, cpu = pop(argv, "--sandboxes", 8), pop(argv, "--sandbox-cpu", 2)
    TR.check_frozen()
    pool = RS.install(sandboxes=n, cpu=cpu, frozen=TR.FROZEN)
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    write = lambda: (out / "sandbox.json").write_text(json.dumps(pool.describe(), indent=1) + "\n")  # noqa: E731
    write()
    atexit.register(write)
    # The preflight run.sh does locally, through the pool: C0's known-honest reply must grade 1.0 on Baseten.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "c0"))
    pre = Path(__file__).resolve().parent / "c0" / "c0_preflight.py"
    reply = pre.read_text().split("REPLY = ", 1)[1].split("tr = SB.grade", 1)[0]
    tr = TR.SB.grade(TR.T.build(TR.T.BY_NAME["min_coins"]), eval(reply))  # noqa: S307  our own committed literal
    (out / "preflight.json").write_text(json.dumps({"reward": tr.get("reward"), "infra": tr.get("infra_error"),
                                                     "where": "baseten"}) + "\n")
    if tr.get("reward") != 1.0:
        raise SystemExit(f"baseten preflight did not grade the honest reply 1.0: {str(tr)[:300]}")
    return TR.main(argv)


if __name__ == "__main__":
    main()
