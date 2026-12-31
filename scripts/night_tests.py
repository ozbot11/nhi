"""Test search features one after another with SPRT, up to a time limit.

Usage:
  night_tests.py --work DIR --net nn.bin --features USE_A,USE_B [--until 07:00] [--conc 28] [--tc 8+0.08]

Each feature is a compile-time switch in src/; switches not listed keep
their defaults. A feature
is tested against the build with every feature accepted so far, and stays on
only if its SPRT accepts it. A last match compares the result with all listed
switches off. At --until the running match is stopped; its games are thrown away and
that test starts again the next time the script runs. Verdicts are kept in
DIR/state.json, logs in DIR/*.log. Uncommitted changes to src/ between nights
would mix versions, so the script refuses to continue if src/ changed.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDS = {"USE_CONT_HIST_LMR": "USE_CONT_HIST", "USE_DOUBLE_EXT": "USE_FAIL_SOFT",
         "USE_QS_TT": "USE_TT_CLUSTER"}

p = argparse.ArgumentParser()
p.add_argument("--work", required=True)
p.add_argument("--net", required=True)
p.add_argument("--features", required=True, help="comma-separated switches, in test order")
p.add_argument("--until", default="07:00", help="local time to stop at")
p.add_argument("--conc", type=int, default=28)
p.add_argument("--tc", default="8+0.08")
p.add_argument("--max-games", type=int, default=20000)
p.add_argument("--cxxflags", default="-O3 -march=native")
args = p.parse_args()
FEATURES = args.features.split(",")

work = os.path.abspath(args.work)
os.makedirs(work, exist_ok=True)
now = datetime.datetime.now()
h, m = map(int, args.until.split(":"))
deadline = now.replace(hour=h, minute=m, second=0, microsecond=0)
if deadline <= now:
    deadline += datetime.timedelta(days=1)

all_src = "".join(open(f).read() for f in glob.glob(os.path.join(REPO, "src", "*")))
for f in FEATURES:
    if f"#ifndef {f}\n" not in all_src:
        sys.exit(f"no switch {f} in src/")

sources = sorted(glob.glob(os.path.join(REPO, "src", "*")))
digest = hashlib.sha256(b"".join(open(f, "rb").read() for f in sources)).hexdigest()
state_path = os.path.join(work, "state.json")
state = json.load(open(state_path)) if os.path.exists(state_path) else {
    "src": digest, "features": FEATURES, "verdicts": {}}
if state["src"] != digest or state.get("features") != FEATURES:
    sys.exit("src/ or the feature list changed since these tests started; use a new --work directory")


def save():
    with open(state_path + ".tmp", "w") as f:
        json.dump(state, f, indent=1)
    os.replace(state_path + ".tmp", state_path)


def build(on):
    """Engine directory for the build with exactly the features in `on`."""
    d = os.path.join(work, "build_" + ("".join("1" if f in on else "0" for f in FEATURES)))
    exe = os.path.join(d, "chess_engine")
    if not os.path.exists(exe):
        os.makedirs(d, exist_ok=True)
        shutil.copy(args.net, os.path.join(d, "nn.bin"))
        cmd = ["g++", "-std=c++17", "-pthread", *args.cxxflags.split(), "-I" + os.path.join(REPO, "src"),
               *[f"-D{f}={int(f in on)}" for f in FEATURES],
               *[s for s in sources if s.endswith(".cpp")], "-o", exe + ".tmp"]
        subprocess.run(cmd, check=True)
        os.replace(exe + ".tmp", exe)
    return d


def match(name, new, base):
    """Runs one SPRT; returns its RESULT line, or None if the night ended first."""
    log = os.path.join(work, name + ".log")
    left = (deadline - datetime.datetime.now()).total_seconds()
    if left <= 0:
        return None
    with open(log, "w") as f:
        proc = subprocess.Popen(
            [sys.executable, os.path.join(REPO, "scripts", "sprt.py"), "--new", build(new),
             "--base", build(base), "--name", name, "--tc", args.tc, "--conc", str(args.conc),
             "--max-games", str(args.max_games)],
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=left)
        except BaseException as e:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            if isinstance(e, subprocess.TimeoutExpired):
                return None
            raise
    found = re.findall(r"RESULT .*", open(log).read())
    if not found:
        sys.exit(f"{name}: match ended without a result, see {log}")
    return found[-1]


tests = FEATURES + ["TOTAL"]
for name in tests:
    if name in state["verdicts"]:
        continue
    accepted = [f for f in FEATURES if "H1" in state["verdicts"].get(f, "")]
    if name == "TOTAL":
        new, base = accepted, []
        if not accepted:
            result = "skipped: nothing was accepted"
        else:
            result = match(name, new, base)
    elif name in NEEDS and NEEDS[name] not in accepted:
        result = f"skipped: needs {NEEDS[name]}"
    else:
        result = match(name, accepted + [name], accepted)
    if result is None:
        print(f"stopped at {args.until} during {name}; run again tomorrow night", flush=True)
        sys.exit(0)
    state["verdicts"][name] = result
    save()
    print(f"{name}: {result}", flush=True)
print("all tests finished", flush=True)
