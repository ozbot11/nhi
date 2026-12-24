"""Tune the search constants by self-play (SPSA).

Usage:
  spsa.py --engine DIR --openings FILE --out DIR [--pairs 20000] [--tc 5+0.05]
          [--conc 28] [--seed N]

DIR holds a chess_engine built with -DTUNE=ON and nn.bin (and no book.bin). The
constants, their ranges and steps come from src/tune.h.

Each pair of games plays the current values nudged one way against the same
values nudged the other way, every constant in a random direction. All constants
then move a little towards the winner. Nudges and moves shrink over the run, on
the schedule fishtest uses.

--out gets state.json (saved every 100 pairs; running the same command again
continues from it) and history.csv. The result still has to win an SPRT match
against the old constants: SPSA always gives an answer, even when nothing helps.
"""
import argparse
import csv
import json
import logging
import os
import random
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

logging.getLogger("chess.engine").setLevel(logging.CRITICAL)

p = argparse.ArgumentParser()
p.add_argument("--engine", required=True)
p.add_argument("--openings", required=True)
p.add_argument("--out", required=True)
p.add_argument("--pairs", type=int, default=20000)
p.add_argument("--tc", default="5+0.05")
p.add_argument("--conc", type=int, default=28)
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()

BASE_T, INC = (float(x) for x in args.tc.split("+"))
N = args.pairs
ALPHA, GAMMA, R_END = 0.602, 0.101, 0.002   # fishtest's defaults
A = 0.1 * N

TUNE_H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "tune.h")
PARAMS = {m[0]: dict(zip(("start", "lo", "hi", "step"), map(int, m[1:]))) for m in re.findall(
    r"^\s*X\((\w+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(\d+)\)", open(TUNE_H).read(), re.M)}
assert PARAMS, "no constants found in tune.h"

os.makedirs(args.out, exist_ok=True)
STATE, HISTORY = os.path.join(args.out, "state.json"), os.path.join(args.out, "history.csv")
state = {"pairs": N, "tc": args.tc, "done": 0, "wdl": [0, 0, 0], "events": {},
         "theta": {n: float(v["start"]) for n, v in PARAMS.items()}}
if os.path.exists(STATE):
    old = json.load(open(STATE))
    if old["pairs"] != N or old["tc"] != args.tc or set(old["theta"]) != set(PARAMS):
        raise SystemExit(f"{STATE} is from a run with other settings; use a new --out")
    state = old

openings = [" ".join(l.split()[:4]) for l in open(args.openings) if l.strip()]
random.Random(args.seed).shuffle(openings)

lock = threading.Lock()
stop = threading.Event()
local = threading.local()
rng = random.Random(args.seed * 1000003 + state["done"])
started = [state["done"]]
t_start, first = time.time(), state["done"]


def gains(name, k):
    """Nudge c and learning rate for this constant at pair k (from 0)."""
    end = PARAMS[name]["step"]
    c = end * (N / (k + 1)) ** GAMMA
    a = R_END * end ** 2 * ((A + N) / (A + k + 1)) ** ALPHA
    return c, a


def clamp(name, v):
    return min(max(v, PARAMS[name]["lo"]), PARAMS[name]["hi"])


def make_engine():
    # In a session of its own, so that Ctrl-C stops the script and not the engines
    e = chess.engine.SimpleEngine.popen_uci(os.path.join(args.engine, "chess_engine"),
                                            cwd=args.engine, timeout=30, start_new_session=True)
    missing = [n for n in PARAMS if n not in e.options]
    if missing:
        e.quit()
        raise SystemExit(f"engine has no option {missing[0]}: build it with -DTUNE=ON")
    return e


def play_game(fen, plus_white):
    """Points for the "plus" engine, or None when an engine failed."""
    board = chess.Board(fen + " 0 1")
    side_of = {chess.WHITE: 0 if plus_white else 1, chess.BLACK: 1 if plus_white else 0}
    clock = {chess.WHITE: BASE_T, chess.BLACK: BASE_T}
    game = object()                    # a new one makes python-chess send ucinewgame
    win_run = draw_run = 0
    last = None

    def points(winner):
        return 0.5 if winner is None else float(side_of[winner] == 0)

    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome:
            return points(outcome.winner)
        if board.ply() >= 400:
            return 0.5
        side = board.turn
        limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                   white_inc=INC, black_inc=INC)
        t0 = time.time()
        r = local.engines[side_of[side]].play(board, limit, game=game, info=chess.engine.INFO_SCORE)
        clock[side] -= time.time() - t0
        if clock[side] < 0:
            with lock:
                state["events"]["time"] = state["events"].get("time", 0) + 1
            return points(not side)
        clock[side] += INC
        # Same adjudication as sprt.py
        score = r.info.get("score")
        if score is not None:
            cp = score.white().score(mate_score=100000)
            same = last is not None and min(abs(cp), abs(last)) >= 1000 and (cp > 0) == (last > 0)
            win_run = win_run + 1 if same else 0
            draw_run = draw_run + 1 if board.ply() >= 80 and abs(cp) <= 10 else 0
            last = cp
        board.push(r.move)
        if win_run >= 4:
            return points(last > 0)
        if draw_run >= 10:
            return 0.5


def close_engines():
    for e in getattr(local, "engines", []):
        try:
            e.quit()
        except Exception:
            pass
    local.engines = []


def save():
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)
    new = not os.path.exists(HISTORY)
    with open(HISTORY, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pairs"] + list(PARAMS))
        w.writerow([state["done"]] + [round(v, 2) for v in state["theta"].values()])
    games = 2 * (state["done"] - first)
    rate = games / max(1e-9, time.time() - t_start) * 3600
    print(f"pairs {state['done']}/{N}  {rate:.0f} games/h  wdl {state['wdl']}  events {state['events']}  "
          + " ".join(f"{n}={v:.1f}" for n, v in state["theta"].items()), flush=True)


def worker(_):
    local.engines = []
    while not stop.is_set():
        with lock:
            k = started[0]
            if k >= N:
                break
            started[0] += 1
            flip = {n: rng.choice((1, -1)) for n in PARAMS}
            nudge = {n: gains(n, k)[0] * flip[n] for n in PARAMS}
            sides = [{n: round(clamp(n, state["theta"][n] + s * nudge[n])) for n in PARAMS} for s in (1, -1)]
        fen = openings[k % len(openings)]
        try:
            if not local.engines:
                for _ in range(2):
                    local.engines.append(make_engine())
            for e, values in zip(local.engines, sides):
                e.configure(values)
            pts = [play_game(fen, True), play_game(fen, False)]
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, TimeoutError) as ex:
            print(f"engine error: {ex!r}  opening {fen}", flush=True)
            with lock:
                state["events"]["error"] = state["events"].get("error", 0) + 1
                state["done"] += 1     # the pair counts as played, with no result
                if state["events"]["error"] > 50:
                    print("too many engine errors, stopping", flush=True)
                    stop.set()
            close_engines()
            continue
        with lock:
            diff = 2 * sum(pts) - 2    # wins minus losses of "plus"
            for n in PARAMS:
                c, a = gains(n, k)
                state["theta"][n] = clamp(n, state["theta"][n] + a / c * diff * flip[n])
            for x in pts:
                state["wdl"][0 if x == 1 else 1 if x == 0.5 else 2] += 1
            state["done"] += 1
            if state["done"] % 100 == 0:
                save()
    close_engines()


# Ctrl-C or kill: finish the games being played, save and stop
for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, lambda *_: stop.set())

print(f"{len(PARAMS)} constants, {N} pairs at {args.tc}, {args.conc} at once, "
      f"{len(openings)} openings, starting at pair {state['done']}", flush=True)
with ThreadPoolExecutor(args.conc) as ex:
    for f in [ex.submit(worker, i) for i in range(args.conc)]:
        f.result()
save()
print("\nconstant       start  tuned")
for n, v in PARAMS.items():
    print(f"{n:14}{v['start']:6}{round(state['theta'][n]):7}")
