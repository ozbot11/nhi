"""Build a balanced opening set for engine testing.

Walks the Polyglot book (weighted random choice) for up to BOOK_PLIES plies,
adds RANDOM_PLIES uniformly random moves for variety, then keeps only
positions the engine scores within +-MAX_CP at a shallow depth.

Usage: make_openings.py ENGINE_DIR BOOK OUT.epd [COUNT] [CONCURRENCY]
ENGINE_DIR holds chess_engine (and nn.bin).
"""
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
import threading

import logging

import chess
import chess.engine
import chess.polyglot

logging.getLogger("chess.engine").setLevel(logging.CRITICAL)

ENGINE_DIR, BOOK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
COUNT = int(sys.argv[4]) if len(sys.argv) > 4 else 10000
CONC = int(sys.argv[5]) if len(sys.argv) > 5 else 16
BOOK_PLIES, RANDOM_PLIES, MAX_CP, DEPTH = 8, 2, 100, 8

rng = random.Random(2026)
candidates, seen = [], set()
with chess.polyglot.open_reader(BOOK) as book:
    tries = 0
    while len(candidates) < COUNT * 2 and tries < COUNT * 50:
        tries += 1
        b = chess.Board()
        for _ in range(BOOK_PLIES):
            entries = list(book.find_all(b))
            if not entries:
                break
            b.push(rng.choices([e.move for e in entries], [e.weight + 1 for e in entries])[0])
        if b.ply() < 4:
            continue
        for _ in range(RANDOM_PLIES):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over():
            continue
        key = " ".join(b.fen().split()[:4])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(b.fen())

local = threading.local()
lock = threading.Lock()
kept = []


def engine():
    if not hasattr(local, "e"):
        local.e = chess.engine.SimpleEngine.popen_uci(os.path.join(ENGINE_DIR, "chess_engine"), cwd=ENGINE_DIR)
    return local.e


def check(fen):
    with lock:
        if len(kept) >= COUNT:
            return
    info = engine().analyse(chess.Board(fen), chess.engine.Limit(depth=DEPTH))
    cp = info["score"].white().score(mate_score=100000)
    if abs(cp) <= MAX_CP:
        with lock:
            if len(kept) < COUNT:
                kept.append(fen)


with ThreadPoolExecutor(CONC) as ex:
    list(ex.map(check, candidates))

with open(OUT, "w") as f:
    for fen in kept:
        f.write(" ".join(fen.split()[:4]) + "\n")
print(f"{len(candidates)} candidates, kept {len(kept)} within +-{MAX_CP} cp -> {OUT}")
sys.stdout.flush()
os._exit(0)
