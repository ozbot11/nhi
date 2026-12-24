"""Build the opening book (Polyglot format) from the engine's own searches.

Usage:
  make_book.py ENGINE_DIR OUT.bin [--positions 20000] [--depth 18]
               [--verify-depth 22] [--conc 28] [--cache FILE] [--starts FILE]

ENGINE_DIR holds chess_engine (and nn.bin). No other book, game database or
opening list is used: everything grows from the starting position.

1. Expand. Each position gets a shallow search of every legal move and a full
   search of the best ones. Scores are backed up the tree by minimax. The next
   positions to expand are those that cost the two sides the least to reach
   (centipawns given up on the way, plus PLY_COST per move), so good lines get
   deep and dubious replies are still answered.
2. Verify. Positions where the engine would leave the book are searched again at
   --verify-depth. The scores are backed up, which can change the moves played,
   so this repeats until nothing new turns up.
3. Write. A move is played if it is within PLAY_MARGIN of the best one; the
   closer it is, the more often.

Every search result goes to the cache file. A run that was stopped continues
where it was when started again with the same cache, and a larger --positions
extends the old tree. A cache belongs to one engine and network.

--starts writes the book positions one to three plies in, as openings for a
match with the book against without it (see the README).
"""
import argparse
import hashlib
import heapq
import json
import math
import os
import random
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.polyglot

SCREEN_DEPTH = 8        # search of every legal move ...
SCREEN_MARGIN = 100     # ... to drop those this far behind the best
MAX_CANDIDATES = 8      # moves per position that get the full search
COVER_MARGIN = 80       # the opponent may give up this much and still be in book
PLY_COST = 8            # price of one ply, in centipawns, when choosing what to expand
PLAY_MARGIN = 15        # the book gives up at most this much in one move
TEMPERATURE = 8.0       # weight = exp(-loss / TEMPERATURE)
MIN_SHARE = 0.03        # drop moves that would be played less often than this
WEIGHT_SUM = 1000       # per position; the engine draws with rand(), which may end at 32767
MATE = 30000

START = chess.Board().epd()


class Engine:
    def __init__(self, directory):
        directory = os.path.abspath(directory)
        self.proc = subprocess.Popen([os.path.join(directory, "chess_engine")], cwd=directory, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.send("setoption name OwnBook value false")

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def search(self, epd, depth):
        """Score in centipawns for the side to move."""
        # A fresh hash table, so that a score does not depend on earlier searches
        self.send("ucinewgame")
        self.send(f"position fen {epd} 0 1")
        self.send(f"go depth {depth}")
        score = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine stopped while searching {epd}")
            parts = line.split()
            if parts[:1] == ["bestmove"]:
                break
            if parts[:1] == ["info"] and "score" in parts:
                i = parts.index("score")
                value = int(parts[i + 2])
                if parts[i + 1] == "mate":
                    value = MATE - value if value > 0 else -MATE - value
                score = value
        if score is None:
            raise RuntimeError(f"no score for {epd}")
        return score


class Searcher:
    """Runs searches in parallel and remembers every result on disk."""

    def __init__(self, directory, conc, cache_path):
        self.directory = directory
        self.pool = ThreadPoolExecutor(conc)
        self.local = threading.local()
        self.lock = threading.Lock()
        self.scores = {}
        self.searched = 0
        self.open_cache(cache_path)

    def open_cache(self, path):
        digest = hashlib.sha256()
        for name in ("chess_engine", "nn.bin"):
            file = os.path.join(self.directory, name)
            if os.path.exists(file):
                with open(file, "rb") as f:
                    digest.update(f.read())
        engine = digest.hexdigest()

        good = 0        # bytes up to the last complete line
        if os.path.exists(path):
            with open(path, "rb") as f:
                for number, line in enumerate(f):
                    if not line.endswith(b"\n"):
                        break       # cut off when the last run was stopped
                    row = json.loads(line)
                    if number == 0:
                        if row["engine"] != engine:
                            sys.exit(f"{path} belongs to another engine or network; use a new --cache")
                    else:
                        self.scores[row[0], row[1]] = row[2]
                    good += len(line)
            with open(path, "r+b") as f:
                f.truncate(good)
        self.file = open(path, "a")
        if good == 0:
            self.file.write(json.dumps({"engine": engine}) + "\n")

    def run(self, epd, depth):
        if not hasattr(self.local, "engine"):
            self.local.engine = Engine(self.directory)
        score = self.local.engine.search(epd, depth)
        with self.lock:
            self.scores[epd, depth] = score
            self.searched += 1
            self.file.write(json.dumps([epd, depth, score]) + "\n")
            self.file.flush()

    def search_all(self, epds, depth):
        missing = [e for e in dict.fromkeys(epds) if (e, depth) not in self.scores]
        list(self.pool.map(lambda e: self.run(e, depth), missing))


class Node:
    __slots__ = ("ply", "score", "verified", "children", "value")

    def __init__(self, ply, score):
        self.ply = ply              # shortest known distance from the start
        self.score = score          # own search, for the side to move
        self.verified = False       # score comes from the verify depth
        self.children = None        # {uci: epd} once expanded
        self.value = score          # score backed up from the children


class Tree:
    def __init__(self, searcher, depth):
        self.searcher, self.depth = searcher, depth
        searcher.search_all([START], depth)
        self.nodes = {START: Node(0, searcher.scores[START, depth])}
        self.expanded = 0

    def expand(self, epds):
        """Give each position its children; all searches of a step run together."""
        moves = {}      # epd -> {uci: child epd}
        fixed = {}      # finished games need no search
        for epd in epds:
            board = chess.Board(epd + " 0 1")
            moves[epd] = {}
            for move in board.legal_moves:
                board.push(move)
                child = board.epd()
                if board.is_checkmate():
                    fixed[child] = -MATE
                elif board.is_stalemate() or board.is_insufficient_material():
                    fixed[child] = 0
                moves[epd][move.uci()] = child
                board.pop()

        def scores(children, depth):
            self.searcher.search_all([c for c in children if c not in fixed], depth)
            return {c: fixed.get(c, self.searcher.scores.get((c, depth))) for c in children}

        screen = scores([c for m in moves.values() for c in m.values()], SCREEN_DEPTH)
        for epd, m in moves.items():
            best = min((screen[c] for c in m.values()), default=0)
            keep = sorted((u for u in m if screen[m[u]] <= best + SCREEN_MARGIN), key=lambda u: (screen[m[u]], u))
            moves[epd] = {u: m[u] for u in keep[:MAX_CANDIDATES]}

        full = scores([c for m in moves.values() for c in m.values()], self.depth)
        for epd, m in moves.items():
            node = self.nodes[epd]
            node.children = m
            for child in m.values():
                if child not in self.nodes:
                    self.nodes[child] = Node(node.ply + 1, full[child])
        self.expanded += len(moves)

    def move_value(self, node, child_epd):
        """Value of a move for the side making it. A move back to an earlier
        ply counts with its own search score, so that values never go in circles."""
        child = self.nodes[child_epd]
        return -(child.value if child.ply > node.ply else child.score)

    def back_up(self):
        for node in sorted(self.nodes.values(), key=lambda n: -n.ply):
            node.value = max((self.move_value(node, c) for c in node.children.values()),
                             default=node.score) if node.children else node.score

    def frontier(self, count):
        """The unexpanded positions that are cheapest to reach. One side is the
        engine and only plays book moves; the other may also give up more."""
        reach = {}
        for engine_plays_white in (True, False):
            cost = {START: 0}
            heap = [(0, START)]
            found = 0
            while heap and found < count:
                c, epd = heapq.heappop(heap)
                if c > cost[epd]:
                    continue
                node = self.nodes[epd]
                if node.children is None:
                    if abs(node.score) < MATE - 1000:
                        reach[epd] = min(c, reach.get(epd, math.inf))
                        found += 1
                    continue
                engine_to_move = (" w " in epd) == engine_plays_white
                margin = PLAY_MARGIN if engine_to_move else COVER_MARGIN
                for child in node.children.values():
                    loss = node.value - self.move_value(node, child)
                    if loss <= margin:
                        new = c + max(0, loss) + PLY_COST
                        if new < cost.get(child, math.inf):
                            cost[child] = new
                            heapq.heappush(heap, (new, child))
        return sorted(reach, key=lambda e: (reach[e], e))[:count]

    def book_moves(self, epd):
        """{uci: probability} of the moves the book plays."""
        node = self.nodes[epd]
        if not node.children:
            return {}
        loss = {u: node.value - self.move_value(node, c) for u, c in node.children.items()}
        weight = {u: math.exp(-x / TEMPERATURE) for u, x in loss.items() if x <= PLAY_MARGIN}
        total = sum(weight.values())
        weight = {u: w for u, w in weight.items() if w >= MIN_SHARE * total}
        total = sum(weight.values())
        return {u: w / total for u, w in weight.items()}

    def exits(self):
        """Positions outside the book that a book move leads to."""
        out = {}
        for epd, node in self.nodes.items():
            for uci in self.book_moves(epd):
                child = node.children[uci]
                if not self.nodes[child].children:
                    out[child] = None
        return list(out)

    def verify(self, depth):
        while True:
            self.back_up()
            todo = [e for e in self.exits() if not self.nodes[e].verified and abs(self.nodes[e].score) < MATE - 1000]
            if not todo:
                return
            print(f"verifying {len(todo)} exit positions at depth {depth}", flush=True)
            self.searcher.search_all(todo, depth)
            for epd in todo:
                self.nodes[epd].score = self.searcher.scores[epd, depth]
                self.nodes[epd].verified = True

    def write(self, path):
        rows = []
        for epd in self.nodes:
            moves = self.book_moves(epd)
            if not moves:
                continue
            board = chess.Board(epd + " 0 1")
            key = chess.polyglot.zobrist_hash(board)
            for uci, share in moves.items():
                rows.append((key, polyglot_move(board, chess.Move.from_uci(uci)), max(1, round(share * WEIGHT_SUM))))
        rows.sort(key=lambda r: (r[0], -r[2], r[1]))
        with open(path, "wb") as f:
            for key, move, weight in rows:
                f.write(struct.pack(">QHHI", key, move, weight, 0))
        return len(rows)

    def summary(self, games=20000):
        """Play the book against itself and describe where the games end up."""
        rng = random.Random(1)
        plies, scores, ends = [], [], set()
        for _ in range(games):
            epd, ply = START, 0
            while ply < 200:
                moves = self.book_moves(epd)
                if not moves:
                    break
                epd = self.nodes[epd].children[rng.choices(list(moves), list(moves.values()))[0]]
                ply += 1
            score = self.nodes[epd].score
            plies.append(ply)
            scores.append(score if chess.Board(epd + " 0 1").turn == chess.WHITE else -score)
            ends.add(epd)
        scores.sort()
        print(f"book against itself, {games} games: {sum(plies) / games:.1f} plies on average "
              f"({min(plies)} to {max(plies)}), {len(ends)} different exits, score for White "
              f"{sum(scores) / games:+.0f} cp (middle 90%: {scores[games // 20]:+d} to {scores[-games // 20]:+d})")
        first = sorted(self.book_moves(START).items(), key=lambda x: -x[1])
        print("first moves: " + ", ".join(f"{u} {p:.0%}" for u, p in first))


def polyglot_move(board, move):
    """Polyglot move code: castling is written as the king taking its own rook."""
    to = move.to_square
    if board.is_castling(move):
        to = chess.square(7 if chess.square_file(to) == 6 else 0, chess.square_rank(to))
    return (move.promotion - 1 if move.promotion else 0) << 12 | move.from_square << 6 | to


def main():
    p = argparse.ArgumentParser(description="Build an opening book from the engine's own searches")
    p.add_argument("engine_dir")
    p.add_argument("out")
    p.add_argument("--positions", type=int, default=20000, help="book positions to expand")
    p.add_argument("--depth", type=int, default=18)
    p.add_argument("--verify-depth", type=int, default=22)
    p.add_argument("--conc", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="engines to run in parallel")
    p.add_argument("--cache", default=None, help="search results (default: OUT.cache.jsonl)")
    p.add_argument("--starts", default=None, help="also write short openings for a test match")
    args = p.parse_args()

    t0 = time.time()
    searcher = Searcher(args.engine_dir, args.conc, args.cache or args.out + ".cache.jsonl")
    print(f"{len(searcher.scores)} search results in the cache", flush=True)
    tree = Tree(searcher, args.depth)
    while tree.expanded < args.positions:
        tree.back_up()
        # Small steps at first, while the scores still move a lot
        step = min(max(8, tree.expanded // 20), args.positions - tree.expanded)
        todo = tree.frontier(step)
        if not todo:
            break
        tree.expand(todo)
        print(f"{tree.expanded}/{args.positions} positions, {searcher.searched} searches, "
              f"{time.time() - t0:.0f} s", flush=True)
    tree.verify(args.verify_depth)

    entries = tree.write(args.out)
    print(f"wrote {entries} moves to {args.out}")
    tree.summary()
    if args.starts:
        starts = [e for e, n in tree.nodes.items() if 1 <= n.ply <= 3 and n.children]
        with open(args.starts, "w") as f:
            f.write("".join(e + "\n" for e in starts))
        print(f"wrote {len(starts)} openings to {args.starts}")
    sys.stdout.flush()
    os._exit(0)     # do not wait for the engines


if __name__ == "__main__":
    main()
