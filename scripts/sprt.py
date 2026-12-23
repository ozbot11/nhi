"""SPRT match between two engine builds (game pairs, pentanomial GSPRT).

Usage:
  sprt.py --new DIR --base DIR [--name NAME] [--tc 8+0.08] [--conc 28]
          [--elo0 0] [--elo1 5] [--alpha 0.05] [--beta 0.05]
          [--max-games 20000] [--openings scripts/openings.epd] [--pgn FILE]
          [--new-options "Threads=4 Hash=64"] [--base-options "Hash=64"] [--fixed]

With engines that use several threads, lower --conc so that games times threads
stays within the number of physical cores. --fixed plays all --max-games instead
of stopping at a verdict, for an unbiased Elo estimate.

Each DIR holds chess_engine and nn.bin (and no book.bin, so the engines search
every move). Every opening is played twice with colours swapped; the pair
result (0, 0.5, 1, 1.5 or 2 points) feeds a pentanomial GSPRT on logistic Elo,
the same model fastchess and fishtest use.

Adjudication: a game is a win once both engines agree the score is beyond
+-1000 cp for 4 consecutive plies, and a draw after ply 80 once both report
|score| <= 10 cp for 10 consecutive plies; 400 plies is a draw.
"""
import argparse
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import logging

import chess
import chess.engine
import chess.pgn

logging.getLogger("chess.engine").setLevel(logging.CRITICAL)

p = argparse.ArgumentParser()
p.add_argument("--new", required=True)
p.add_argument("--base", required=True)
p.add_argument("--name", default="test")
p.add_argument("--tc", default="8+0.08")
p.add_argument("--conc", type=int, default=28)
p.add_argument("--elo0", type=float, default=0.0)
p.add_argument("--elo1", type=float, default=5.0)
p.add_argument("--alpha", type=float, default=0.05)
p.add_argument("--beta", type=float, default=0.05)
p.add_argument("--max-games", type=int, default=20000)
p.add_argument("--openings", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "openings.epd"))
p.add_argument("--pgn", default=None)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--new-options", default="", help='UCI options, e.g. "Threads=4 Hash=64"')
p.add_argument("--base-options", default="")
p.add_argument("--fixed", action="store_true", help="play all games, ignore the SPRT bounds")
args = p.parse_args()

BASE_T, INC = (float(x) for x in args.tc.split("+"))
LOWER = math.log(args.beta / (1 - args.alpha))
UPPER = math.log((1 - args.beta) / args.alpha)

openings = [l.strip() for l in open(args.openings) if l.strip()]
random.Random(args.seed if args.seed is not None else time.time_ns()).shuffle(openings)

lock = threading.Lock()
stop = threading.Event()
decided = []                     # verdict at the moment a bound was crossed
local = threading.local()
penta = [0, 0, 0, 0, 0]          # pairs scoring 0, 0.5, 1, 1.5, 2 for "new"
wdl = [0, 0, 0]                  # new's wins, draws, losses
events = {}                      # terminations, time losses, crashes
next_pair = [0]
pgn_file = open(args.pgn, "a") if args.pgn else None
t_start = time.time()


def logistic(elo):
    return 1 / (1 + 10 ** (-elo / 400))


def stats():
    """Elo estimate, 95% error, and LLR from the pentanomial counts."""
    n = sum(penta)
    if n == 0:
        return 0.0, 0.0, 0.0
    scores = [0, 0.25, 0.5, 0.75, 1.0]
    mean = sum(c * s for c, s in zip(penta, scores)) / n
    var = sum(c * (s - mean) ** 2 for c, s in zip(penta, scores)) / n
    if var <= 0:
        var = 1e-6
    m = min(max(mean, 1e-6), 1 - 1e-6)
    elo = -400 * math.log10(1 / m - 1)
    se = math.sqrt(var / n)
    lo, hi = min(max(m - 1.96 * se, 1e-6), 1 - 1e-6), min(max(m + 1.96 * se, 1e-6), 1 - 1e-6)
    err = (-400 * math.log10(1 / hi - 1) - -400 * math.log10(1 / lo - 1)) / 2
    s0, s1 = logistic(args.elo0), logistic(args.elo1)
    llr = n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)
    return elo, err, llr


def status(final=False):
    elo, err, llr = stats()
    games = sum(wdl)
    rate = games / max(1e-9, time.time() - t_start) * 3600
    line = (f"[{args.name}] games {games}: +{wdl[0]} ={wdl[1]} -{wdl[2]}  penta {penta}  "
            f"Elo {elo:+.1f} +-{err:.1f}  LLR {llr:+.2f} [{LOWER:.2f},{UPPER:.2f}]  {rate:.0f} games/h")
    if final or events:
        line += f"  events {events}"
    print(line, flush=True)
    return elo, err, llr


def make_engine(name):
    d = args.new if name == "new" else args.base
    e = chess.engine.SimpleEngine.popen_uci(os.path.join(d, "chess_engine"), cwd=d, timeout=30)
    options = args.new_options if name == "new" else args.base_options
    if options:
        e.configure(dict(o.split("=", 1) for o in options.split()))
    return e


def engines():
    if not hasattr(local, "e"):
        local.e = {"new": make_engine("new"), "base": make_engine("base")}
    return local.e


def restart(name):
    try:
        local.e[name].quit()
    except Exception:
        pass
    local.e[name] = make_engine(name)


def note(key):
    events[key] = events.get(key, 0) + 1


def play_game(fen, new_white):
    """Returns the score for 'new' (1, 0.5, 0)."""
    e = engines()
    board = chess.Board(fen + " 0 1")
    start = board.copy()
    names = {chess.WHITE: "new" if new_white else "base", chess.BLACK: "base" if new_white else "new"}
    clock = {chess.WHITE: BASE_T, chess.BLACK: BASE_T}
    for eng in e.values():
        try:
            eng.protocol.send_line("ucinewgame")
        except Exception:
            pass
    win_run = draw_run = 0
    last_white_cp = None
    result, reason = None, ""
    while result is None:
        if board.is_game_over(claim_draw=True):
            o = board.outcome(claim_draw=True)
            reason = o.termination.name
            result = 0.5 if o.winner is None else (1.0 if names[o.winner] == "new" else 0.0)
            break
        if board.ply() >= 400:
            result, reason = 0.5, "PLY_CAP"
            break
        side = board.turn
        name = names[side]
        t0 = time.time()
        try:
            r = e[name].play(board, chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                                       white_inc=INC, black_inc=INC), info=chess.engine.INFO_SCORE)
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as ex:
            with lock:
                note(f"CRASH/ILLEGAL {name}")
                print(f"engine error ({name}): {ex}  fen {board.fen()}", flush=True)
            restart(name)
            result, reason = (0.0 if name == "new" else 1.0), "ERROR"
            break
        clock[side] -= time.time() - t0
        if clock[side] < 0:
            with lock:
                note(f"TIME {name}")
            result, reason = (0.0 if name == "new" else 1.0), "TIME"
            break
        clock[side] += INC
        if r.move is None or r.move not in board.legal_moves:
            with lock:
                note(f"ILLEGAL {name}")
            result, reason = (0.0 if name == "new" else 1.0), "ILLEGAL"
            break
        # Adjudication on reported scores (white's point of view)
        sc = r.info.get("score")
        if sc is not None:
            wcp = sc.white().score(mate_score=100000)
            if last_white_cp is not None and abs(wcp) >= 1000 and abs(last_white_cp) >= 1000 \
                    and (wcp > 0) == (last_white_cp > 0):
                win_run += 1
            else:
                win_run = 0
            if board.ply() >= 80 and abs(wcp) <= 10:
                draw_run += 1
            else:
                draw_run = 0
            last_white_cp = wcp
        board.push(r.move)
        if win_run >= 4:
            winner = chess.WHITE if last_white_cp > 0 else chess.BLACK
            result, reason = (1.0 if names[winner] == "new" else 0.0), "ADJ_WIN"
        elif draw_run >= 10:
            result, reason = 0.5, "ADJ_DRAW"
    with lock:
        note(reason) if reason in ("ADJ_WIN", "ADJ_DRAW", "PLY_CAP") else None
        if pgn_file:
            g = chess.pgn.Game.from_board(board)
            g.setup(start)
            g.headers["White"] = names[chess.WHITE]
            g.headers["Black"] = names[chess.BLACK]
            g.headers["Event"] = args.name
            g.headers["Termination"] = reason
            g.headers["Result"] = {1.0: "1-0", 0.0: "0-1", 0.5: "1/2-1/2"}[
                result if new_white else 1.0 - result]
            print(g, file=pgn_file, end="\n\n")
    return result


def worker(_):
    while not stop.is_set():
        with lock:
            i = next_pair[0]
            next_pair[0] += 1
            if 2 * i >= args.max_games:
                return
        fen = openings[i % len(openings)]
        s1 = play_game(fen, True)
        s2 = play_game(fen, False)
        with lock:
            penta[int(round((s1 + s2) * 2))] += 1
            for s in (s1, s2):
                wdl[0 if s == 1 else 1 if s == 0.5 else 2] += 1
            n = sum(penta)
            _, _, llr = status() if n % 50 == 0 else stats()
            # The variance estimate is unreliable for the first pairs; don't stop on it.
            if not args.fixed and n >= 100 and (llr >= UPPER or llr <= LOWER) and not stop.is_set():
                # Decide here: pairs still in flight would move the LLR again
                decided.append("H1 (accept)" if llr >= UPPER else "H0 (reject)")
                stop.set()


print(f"[{args.name}] new={args.new} base={args.base} tc={args.tc} conc={args.conc} "
      f"SPRT elo0={args.elo0} elo1={args.elo1} alpha={args.alpha} beta={args.beta} openings={len(openings)} "
      f"new options [{args.new_options}] base options [{args.base_options}]", flush=True)
with ThreadPoolExecutor(args.conc) as ex:
    list(ex.map(worker, range(args.conc)))

elo, err, llr = status(final=True)
verdict = decided[0] if decided else "fixed length" if args.fixed else "inconclusive"
print(f"[{args.name}] RESULT {verdict}: Elo {elo:+.1f} +-{err:.1f}, LLR {llr:+.2f}, {sum(wdl)} games "
      f"(+{wdl[0]} ={wdl[1]} -{wdl[2]}), {(time.time() - t_start) / 60:.0f} min", flush=True)
if pgn_file:
    pgn_file.close()
sys.stdout.flush()
os._exit(0)
