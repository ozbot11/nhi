# Chess Engine

A UCI chess engine in C++17: magic bitboard move generation, a principal variation search, and an NNUE evaluation trained on the engine's own self-play games. Without a network file it falls back to a handcrafted evaluation.

Implementation details are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Build

Requires CMake 3.16+ and GCC or Clang. MSVC does not work: the code uses `__builtin_ctzll` and `std::aligned_alloc`.

```bash
cmake -S . -B build
cmake --build build -j
```

The default build type is Release. It compiles with `-march=native`, which the NNUE needs for its AVX2/AVX-512 paths; pass `-DNATIVE=OFF` to build a binary for other machines.

## Run

```bash
./build/chess_engine              # UCI on stdin/stdout
./build/chess_engine perft        # move generation tests
./build/chess_engine bench 11     # fixed-depth search of 40 positions (default depth 10)
```

Two optional files are read from the **working directory**, which is not necessarily where the executable is:

| File | Contents |
|------|----------|
| `nn.bin` | NNUE network, format v2 or v3. Not in the repository; train one as below. |
| `book.bin` | Polyglot opening book, included in the repository root. |

At startup the engine reports on stderr whether it found them.

## UCI

| Option | Default | |
|--------|---------|---|
| `OwnBook` | `true` | `false` turns `book.bin` off, for testers and tournaments that supply their own openings. |
| `UseNNUE` | `true` | `false` selects the handcrafted evaluation. |
| `EvalFile` | `nn.bin` | Loads another network. The path must not contain spaces. |
| `Threads` | 1 | Search threads. Best set to the number of physical cores you can spare. |
| `Hash` | 16 | Transposition table size in MB, rounded down to a power of two. Raise it along with `Threads`. |
| `Move Overhead` | 30 | Milliseconds kept back when playing on a clock, for delays outside the engine. Raise it when playing over a network. |

`go` accepts `depth`, `movetime`, `wtime`/`btime`/`winc`/`binc`/`movestogo`, `infinite` and `perft N`. Without a depth or a time it searches to depth 6. `go infinite` never uses the book and runs until `stop`. `stop`, `isready` and `quit` work during a search; other commands wait until it ends. When commands are piped in, `quit` therefore cuts a running search short, while the end of the input lets it finish. Pondering is not supported.

Commands outside the UCI standard:

| Command | |
|---------|---|
| `eval` | Static evaluation in centipawns, from the side to move's view. |
| `evalcheck [games]` | Plays random games (default 200) and compares the incremental int16 NNUE evaluation with a float evaluation from scratch. |
| `bench [depth]`, `perft` | Same as on the command line. |
| `d` | Prints the board and FEN. |

## Train a network

```bash
pip install chess numpy torch
```

**1. Generate positions.** The engine plays itself and labels each quiet position with its own search score. Rerunning with the same `--out` appends to it.

```bash
python train/generate.py --engine build/chess_engine --workers 16 \
    --depth 8 --games 100000 --max-pos 5000000 --out train/selfplay.csv
```

Labels come from the handcrafted evaluation. With `--use-nnue` they come from `nn.bin` in the working directory.

**2. Train.** `--hidden` is the width per perspective (a multiple of 16, at most 1024) and `--buckets` the number of king buckets (1, 4 or 8). Validation data is held out in blocks of 4096 rows, so the file needs many times that.

```bash
# 256 wide, no king buckets (format v2)
python train/train.py --data train/selfplay.csv --out nn.bin

# 512 wide, 8 mirrored king buckets (format v3)
python train/train.py --data train/selfplay.csv --out nn_512b8.bin \
    --hidden 512 --buckets 8 --factorizer --cache train/selfplay_b8.npz
```

**3. Check** that the engine and the trainer evaluate the network the same way. Expect a mean difference of about 1 cp.

```bash
python scripts/check_net.py --engine build/chess_engine --net nn_512b8.bin
```

## Test changes

- **Move generation:** `chess_engine perft` must report `ALL PASSED`.
- **Refactoring and speed-ups:** `bench` must give the same node count before and after, with the same network. The count changes only when search behaviour does.
- **NNUE inference:** `evalcheck` compares the integer and float paths.
- **Playing strength:** an SPRT match with `scripts/sprt.py`.

`sprt.py` needs one directory per build, each with `chess_engine` and `nn.bin` and without `book.bin`. Use absolute paths:

```bash
python scripts/sprt.py --new /path/to/new --base /path/to/base --tc 8+0.08 --conc 28
```

It plays each opening in `scripts/openings.epd` twice with colours swapped. By default it tests Elo 0 against Elo 5 with 5% error rates, and stops at a verdict or after 20,000 games. Keep `--conc` within the number of physical cores.

`scripts/night_tests.py` runs a queue of SPRTs over the `USE_*` switches in `src/search.cpp`, keeps the ones that pass, and resumes on the next run. `scripts/make_openings.py` rebuilds the opening set.
