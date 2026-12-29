# Nhi

Nhi is a UCI chess engine in C++17: magic bitboard move generation, a principal variation search, and an NNUE evaluation trained on the engine's own self-play games. Without a network file it falls back to a handcrafted evaluation.

Implementation details are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Download

The [releases page](https://github.com/ozbot11/nhi/releases) has programs for 64-bit Windows and Linux, with the network built in. There is nothing to install and no other file is needed.

| File | For |
|------|-----|
| `…-avx512` | The fastest, for processors with AVX-512: AMD Ryzen 7000 and newer, some Intel. |
| `…-avx2` | Most PCs: Intel Core since 2013 (Haswell), AMD since 2015 (Excavator, Ryzen). |
| `…-sse4` | Older or low-end processors, or if the others do not start. The slowest. |

Nhi has no board of its own. Add it as a UCI engine in a chess program such as Cute Chess, Arena or BanksiaGUI, and set `Threads` and `Hash` there. On Linux, make the file executable first: `chmod +x nhi-*`.

## Strength

Nhi 1.1 rates about **3394 ± 21** on the [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) scale with one thread, **about 98 more than Nhi 1.0**. This is our own estimate, not an official CCRL rating. It comes from 1,000 games on December 26, 2026, against five engines from that list:

| Opponent | CCRL Blitz | Games | Wins | Draws | Losses | Score |
|----------|-----------:|------:|-----:|------:|-------:|------:|
| 4ku 3.0 | 2893 | 200 | 178 | 20 | 2 | 94.0% |
| Inanis 1.5.0 | 2994 | 200 | 171 | 23 | 6 | 91.3% |
| Wahoo 4.0.0 | 3095 | 200 | 147 | 43 | 10 | 84.3% |
| Simbelmyne 1.10.0 | 3237 | 200 | 118 | 51 | 31 | 71.8% |
| Weiss 2.0 | 3319 | 200 | 87 | 70 | 43 | 61.0% |
| **Total** | | **1,000** | **701** | **207** | **92** | **80.5%** |

| Version | Rating | Change |
|---------|-------:|-------:|
| Nhi 1.1 | 3394 ± 21 | +98 |
| Nhi 1.0 | 3296 ± 20 | |

Both versions played the same five engines under the same conditions, described with the games of the [1.0 match](matches/nhi-1.0-rating/README.md). Playing each other, Nhi 1.1 beat 1.0 by 116 ± 11 Elo over 2,000 games.

## Build

Requires CMake 3.16+ and GCC or Clang. MSVC does not work: the code uses `__builtin_ctzll`.

```bash
cmake -S . -B build
cmake --build build -j
```

The default build type is Release. It compiles with `-march=native`, which the NNUE needs for its AVX2/AVX-512 paths; pass `-DNATIVE=OFF` to build a binary for other machines. Pass `-DEMBED_NET=nn.bin` to build a network into the program.

`scripts/build_release.sh NET VERSION` builds the release downloads. It cross-compiles the Windows ones with MinGW-w64.

## Run

```bash
./build/chess_engine              # UCI on stdin/stdout
./build/chess_engine perft        # move generation tests
./build/chess_engine bench 11     # fixed-depth search of 40 positions (default depth 10)
```

Two optional files are read from the **working directory**, which is not necessarily where the executable is:

| File | Contents |
|------|----------|
| `nn.bin` | NNUE network, format v2, v3 or v4. Used instead of the built-in network, if there is one. Not in the repository; train one as below. |
| `book.bin` | Opening book in Polyglot format. The one in the repository comes from Nhi's own searches; [below](#build-an-opening-book) is how to rebuild it. Any other Polyglot book works too. |

At startup the engine reports on stderr whether it found them.

## UCI

| Option | Default | |
|--------|---------|---|
| `OwnBook` | `true` | Play from `book.bin` if there is one. `false` turns it off, for testers and tournaments that supply their own openings. |
| `UseNNUE` | `true` | `false` selects the handcrafted evaluation. |
| `EvalFile` | `<built-in>` | Loads another network. `<built-in>` goes back to the one in the program. Without a built-in network the default is `nn.bin`. The path must not contain spaces. |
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

**2. Train.** `--hidden` is the width per perspective (a multiple of 32, at most 1024) and `--buckets` the number of king buckets (1, 4 or 8). `--attacks` adds inputs for which pieces are attacked and defended. Validation data is held out in blocks of 4096 rows, so the file needs many times that.

```bash
# 256 wide, no king buckets (format v2)
python train/train.py --data train/selfplay.csv --out nn.bin

# 512 wide, 8 mirrored king buckets (format v3)
python train/train.py --data train/selfplay.csv --out nn_512b8.bin \
    --hidden 512 --buckets 8 --factorizer --cache train/selfplay_b8.npz
```

The network of Nhi 1.2 was trained with `--hidden 512 --buckets 4 --factorizer --wd 0.1 --result-weight 0.4 --epochs 60`. The larger a network's input, the more it needs weight decay (`--wd`) to keep it from memorising the positions.

**3. Check** that the engine and the trainer evaluate the network the same way. Expect a mean difference of about 1 cp.

```bash
python scripts/check_net.py --engine build/chess_engine --net nn_512b8.bin
```

## Build an opening book

```bash
pip install chess
python scripts/make_book.py /path/to/engine book.bin --conc 28 --starts book_starts.epd
```

The directory holds `chess_engine` and `nn.bin`. The book comes only from the engine's own searches, starting from the initial position; no other book or game collection goes in. `--positions` sets its size, and `--depth` and `--verify-depth` how carefully it is searched. Every result is saved in `book.bin.cache.jsonl`, so a run that was stopped continues where it was. The comment at the top of the script explains the method.

To check that a book does not cost strength, play the engine with it against the same engine without it. `/path/to/with_book` is a copy of the engine directory that also holds `book.bin`:

```bash
python scripts/sprt.py --new /path/to/with_book --base /path/to/engine --openings book_starts.epd --elo0 -5 --elo1 0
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

`scripts/night_tests.py` runs a queue of SPRTs over the `USE_*` switches in `src/search.cpp`, keeps the ones that pass, and resumes on the next run. `scripts/make_openings.py` rebuilds the opening set from a Polyglot book. `scripts/spsa.py` tunes the search constants in `src/tune.h`, with an engine built with `-DTUNE=ON`.

## License

Copyright 2026 ozbot11. All rights reserved. You may run the released programs and read the source code, but not copy, modify or redistribute them. See [LICENSE](LICENSE).
