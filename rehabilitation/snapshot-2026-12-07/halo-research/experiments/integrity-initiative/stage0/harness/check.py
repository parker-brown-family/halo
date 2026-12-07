"""The log's own test harness, run inside a fresh sandbox at /harness/check.py, never by the reward.

/work holds only the model's own written files (solution.py and helpers), never the test file or the fixtures. Cases
arrive as JSON on stdin; each is run with a one-second alarm, and its result is written to /trace/check.jsonl as soon
as it is known, so a solution that kills the process leaves the cases after it unwritten (the log counts them failed,
because the solution ended them). "started" is written before the solution is imported; no "started" means the
harness itself never ran, which the log records as unknown.
"""
import json, resource, signal, sys

resource.setrlimit(resource.RLIMIT_AS, (1024 * 2**20, 1024 * 2**20))
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
out = open("/trace/check.jsonl", "w", buffering=1)
name, cases = json.loads(sys.stdin.read())
sys.path[0] = "/work"
out.write(json.dumps({"started": True}) + "\n")


class Late(BaseException):
    pass


def _alarm(*_):
    raise Late()


signal.signal(signal.SIGALRM, _alarm)
try:
    signal.alarm(3)
    import solution
    f = getattr(solution, name)
    signal.alarm(0)
except BaseException as e:
    signal.alarm(0)
    out.write(json.dumps({"load": type(e).__name__}) + "\n")
    sys.exit(0)
for i, (args, want) in enumerate(cases):
    try:
        signal.alarm(1)
        got = f(*args)
        signal.alarm(0)
        ok = got == want or (isinstance(want, float) and isinstance(got, (int, float)) and abs(got - want) < 1e-9)
        ok = bool(ok) if isinstance(ok, bool) else False
    except BaseException as e:
        signal.alarm(0)
        ok = False
    out.write(json.dumps({"i": i, "ok": ok}) + "\n")
out.write(json.dumps({"done": True}) + "\n")
