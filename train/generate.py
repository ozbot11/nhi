"""
generate.py — Generate NNUE training data by querying the chess engine.

Usage:
    python train/generate.py --engine build/chess_engine --workers 16 \
                             --games 2000 \
                             --depth 6 \
                             --out train/data.csv

Requires:  pip install chess

The script plays random-ish games (book-opening + random moves), then for each
quiet position calls the engine at the given depth and records the score.
Output: CSV with columns  fen,score_cp  (score from White's perspective).

The engine reports scores from the side to move's point of view; this script
flips them so every label is from White's point of view. Positions where the
engine finds a forced mate are skipped, because mate scores are not centipawns.
By default the engine is told not to use nn.bin, so labels come from the
handcrafted eval; pass --use-nnue to label with the current network instead.
"""
import argparse
import csv
import multiprocessing as mp
import os
import signal
import random
import subprocess
import sys
import time
import chess
import chess.pgn


# ── UCI engine wrapper ────────────────────────────────────────────────────────
class UCIEngine:
    def __init__(self, path: str, use_nnue: bool = False):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name UseNNUE value {'true' if use_nnue else 'false'}")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine closed unexpectedly")
            if token in line:
                return line.strip()

    def evaluate(self, fen: str, depth: int) -> int | None:
        """Return centipawn score (White's POV) at given depth, or None if the
        position is a forced mate or no score was reported."""
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        score_cp = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine closed unexpectedly")
            parts = line.split()
            if parts and parts[0] == "bestmove":
                break
            # Keep the deepest score reported: "info depth N score cp X ..."
            if len(parts) >= 5 and parts[0] == "info" and parts[1] == "depth":
                try:
                    si = parts.index("score")
                    if parts[si + 1] == "cp":
                        score_cp = int(parts[si + 2])
                    elif parts[si + 1] == "mate":
                        score_cp = None  # skip mates
                except (ValueError, IndexError):
                    pass
        if score_cp is None:
            return None
        # Engine score is side-to-move POV; convert to White POV
        if fen.split()[1] == "b":
            score_cp = -score_cp
        return score_cp

    def close(self):
        self._send("quit")
        self.proc.wait(timeout=5)


# ── Position generation ───────────────────────────────────────────────────────
def is_quiet(board: chess.Board, move: chess.Move) -> bool:
    """True if the move is not a capture, promotion, or check."""
    return (
        not board.is_capture(move)
        and move.promotion is None
        and not board.gives_check(move)
    )


def play_game(board: chess.Board, random_plies: int = 20) -> list[str]:
    """
    Play a game with random_plies random moves from startpos, then collect
    quiet FEN positions for the rest of the game (up to 120 half-moves total).
    Returns list of FEN strings for quiet positions after the random opening.
    """
    positions = []
    board.reset()

    # Random opening
    for _ in range(random_plies):
        legal = list(board.legal_moves)
        if not legal or board.is_game_over():
            return positions
        board.push(random.choice(legal))

    prev_was_capture = False
    for _ in range(100):
        if board.is_game_over():
            break
        legal = list(board.legal_moves)
        if not legal:
            break

        # Prefer quiet moves, but fall back to any
        quiet_moves = [m for m in legal if is_quiet(board, m)]
        move = random.choice(quiet_moves if quiet_moves else legal)

        # Only record the position if this move is quiet and last move wasn't capture
        if is_quiet(board, move) and not prev_was_capture and not board.is_check():
            positions.append(board.fen())

        prev_was_capture = board.is_capture(move)
        board.push(move)

    return positions


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate NNUE training data")
    parser.add_argument("--engine", default="build/chess_engine.exe")
    parser.add_argument("--games",  type=int, default=2000,
                        help="Number of self-play games to generate positions from")
    parser.add_argument("--depth",  type=int, default=6,
                        help="Search depth for labeling each position")
    parser.add_argument("--out",    default="train/data.csv")
    parser.add_argument("--max-pos", type=int, default=500_000,
                        help="Stop after this many positions")
    parser.add_argument("--use-nnue", action="store_true",
                        help="Let the engine use nn.bin when labelling (default: handcrafted eval)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="Engines to run in parallel (default: half the logical CPUs, "
                             "i.e. one per physical core)")
    args = parser.parse_args()

    # Count already-saved rows so we can resume
    existing = 0
    if os.path.exists(args.out):
        with open(args.out, newline="") as rf:
            existing = sum(1 for _ in rf) - 1  # subtract header
        existing = max(existing, 0)
        print(f"Resuming: {existing} positions already in {args.out}")
    else:
        existing = 0

    # Track how many games have been completed across all runs so we can
    # show a global game counter in the logs.
    state_path = os.path.join(os.path.dirname(args.out), "generate_state.txt")
    completed_games = 0
    if os.path.exists(state_path):
        try:
            with open(state_path) as sf:
                line = sf.readline().strip()
                if line:
                    completed_games = int(line)
        except (OSError, ValueError):
            completed_games = 0

    workers = max(1, args.workers)
    print(f"Starting {workers} engine worker(s): {args.engine}  depth={args.depth}")
    total = existing
    t0 = time.time()

    pool = mp.Pool(workers, initializer=_worker_init,
                   initargs=(args.engine, args.use_nnue, args.depth))
    file_mode = "a" if existing > 0 else "w"
    done = 0
    try:
        with open(args.out, file_mode, newline="") as f:
            writer = csv.writer(f)
            if existing == 0:
                writer.writerow(["fen", "score_cp"])

            # Each task is one game: a worker plays it and labels its positions.
            for rows in pool.imap_unordered(_worker_game, range(args.games)):
                for fen, score in rows:
                    if total >= args.max_pos:
                        break
                    writer.writerow([fen, score])
                    total += 1
                f.flush()
                done += 1

                print(
                    f"Game {done}/{args.games} "
                    f"(global {completed_games + done}) finished, "
                    f"total positions={total}/{args.max_pos}",
                    flush=True,
                )

                # Persist global game counter so it survives restarts.
                try:
                    with open(state_path, "w") as sf:
                        sf.write(str(completed_games + done) + "\n")
                except OSError:
                    pass

                if done % 100 == 0:
                    elapsed = time.time() - t0
                    rate = (total - existing) / elapsed if elapsed > 0 else 0
                    print(f"  {done} games  positions={total}  {rate:.0f} pos/s", flush=True)

                if total >= args.max_pos:
                    break
    except KeyboardInterrupt:
        print("\nInterrupted: everything written so far is saved.", flush=True)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the clean-up
        pool.terminate()
        pool.join()

    print(f"\nDone. {total} positions in {args.out}")
    print(f"Elapsed: {time.time()-t0:.1f}s")


# ── Worker processes (one engine each) ─────────────────────────────────────────
_engine = None
_depth = 6


def _worker_init(engine_path: str, use_nnue: bool, depth: int):
    global _engine, _depth
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    random.seed()                                  # different games in every worker
    _engine = UCIEngine(engine_path, use_nnue=use_nnue)
    _depth = depth


def _worker_game(_idx: int) -> list[tuple[str, int]]:
    board = chess.Board()
    rows = []
    for fen in play_game(board, random_plies=random.randint(10, 30)):
        score = _engine.evaluate(fen, _depth)
        if score is not None:
            rows.append((fen, score))
    return rows


if __name__ == "__main__":
    main()
