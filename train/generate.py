"""
Generate NNUE training data from engine self-play.

Usage:
    python train/generate.py --engine build/chess_engine --workers 16 \
                             --games 2000 \
                             --depth 6 \
                             --out train/data.csv

Requires:  pip install chess

Each game starts with a few random moves for variety, then the engine plays
itself: every position is searched once at the given depth, the score becomes
the label and the best move is played. Positions that are in check, or where
the best move is a capture or promotion, are not recorded (they aren't quiet).
Games stop at mate, a draw, or once one side is clearly winning.
Output: CSV with columns  fen,score_cp,result,move  (White's perspective; result
is 1, 0.5 or 0, or empty when the game was cut off undecided; move is the one the
search picked, which train.py does not use).

Mate scores are not centipawns, so the game ends without a row when one appears.
By default the engine is told not to use nn.bin, so labels come from the
handcrafted eval; --use-nnue labels with nn.bin from the working directory.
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
        self._send("setoption name OwnBook value false")   # book moves have no score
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

    def search(self, fen: str, depth: int):
        """Search fen to depth. Returns (score, bestmove, is_mate): score is
        centipawns from the side to move's view (or mate distance if is_mate),
        bestmove a UCI string or None."""
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        score, is_mate, best = None, False, None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Engine closed unexpectedly")
            parts = line.split()
            if parts and parts[0] == "bestmove":
                best = parts[1] if len(parts) > 1 and parts[1] != "0000" else None
                break
            # Keep the deepest score reported: "info depth N score cp X ..."
            if len(parts) >= 5 and parts[0] == "info" and parts[1] == "depth":
                try:
                    si = parts.index("score")
                    is_mate = parts[si + 1] == "mate"
                    score = int(parts[si + 2])
                except (ValueError, IndexError):
                    pass
        return score, best, is_mate

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def close(self):
        self._send("quit")
        self.proc.wait(timeout=5)


OPENING_EVAL_LIMIT = 300   # restart if the random opening already left one side this far ahead
WIN_ADJUDICATE     = 1500  # stop a game once |score| stays above this ...
WIN_PLIES          = 4     # ... for this many plies in a row
MAX_PLIES          = 300


def play_selfplay_game(engine: "UCIEngine", depth: int, random_plies: int) -> list[tuple[str, int, str, str]]:
    """Play one engine-vs-itself game and return (fen, score, result, move) rows, White POV."""
    board = chess.Board()
    engine.new_game()

    # Random opening for variety; retry if it blundered material straight away.
    for _attempt in range(10):
        board.reset()
        for _ in range(random_plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(random.choice(legal))
        if board.is_game_over():
            continue
        score, _, is_mate = engine.search(board.fen(), min(depth, 4))
        if score is not None and not is_mate and abs(score) <= OPENING_EVAL_LIMIT:
            break
    else:
        return []

    rows, big, result = [], 0, ""
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        fen = board.fen()
        score, best, is_mate = engine.search(fen, depth)
        if best is None:
            break
        move = chess.Move.from_uci(best)
        if move not in board.legal_moves:
            break
        white_ahead = (score is not None and score > 0) == (board.turn == chess.WHITE)
        if is_mate:
            result = "1" if white_ahead else "0"
            break   # the game is decided; mate scores aren't centipawns anyway

        quiet = not board.is_check() and not board.is_capture(move) and move.promotion is None
        if quiet and score is not None:
            rows.append((fen, score if board.turn == chess.WHITE else -score, best))

        big = big + 1 if score is not None and abs(score) >= WIN_ADJUDICATE else 0
        if big >= WIN_PLIES:
            result = "1" if white_ahead else "0"
            break
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome:
        result = {"1-0": "1", "0-1": "0"}.get(outcome.result(), "0.5")
    return [(fen, score, result, best) for fen, score, best in rows]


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

    # Resume: append to the rows already saved
    existing = 0
    if os.path.exists(args.out):
        with open(args.out, newline="") as rf:
            if "move" not in rf.readline():
                raise SystemExit(f"{args.out} has no move column; use a new --out")
            rf.seek(0)
            existing = sum(1 for _ in rf) - 1  # subtract header
        existing = max(existing, 0)
        print(f"Resuming: {existing} positions already in {args.out}")
    else:
        existing = 0

    # Games completed over all runs, for the log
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
                writer.writerow(["fen", "score_cp", "result", "move"])

            # One task is one game, so each game's rows are written together.
            # train.py --val-split blocks relies on this.
            for rows in pool.imap_unordered(_worker_game, range(args.games)):
                for row in rows:
                    if total >= args.max_pos:
                        break
                    writer.writerow(row)
                    total += 1
                f.flush()
                done += 1

                print(
                    f"Game {done}/{args.games} "
                    f"(global {completed_games + done}) finished, "
                    f"total positions={total}/{args.max_pos}",
                    flush=True,
                )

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


# Worker processes (one engine each)
_engine = None
_depth = 6


def _worker_init(engine_path: str, use_nnue: bool, depth: int):
    global _engine, _depth
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    random.seed()                                  # different games in every worker
    _engine = UCIEngine(engine_path, use_nnue=use_nnue)
    _depth = depth


def _worker_game(_idx: int) -> list[tuple[str, int, str, str]]:
    return play_selfplay_game(_engine, _depth, random_plies=random.randint(6, 10))


if __name__ == "__main__":
    main()
