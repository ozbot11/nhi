# Nhi 1.0 rating match

1,000 games played on December 24, 2026, to place Nhi 1.0 on the [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) scale. The result is **3296 ± 20** with one thread. This is our own estimate, not an official CCRL rating.

| File | Opponent's CCRL Blitz rating | Nhi's wins | Draws | Losses | Rating from this opponent alone |
|------|-----:|-----:|------:|-------:|-----:|
| [4ku-3.0.pgn](4ku-3.0.pgn) | 2893 | 166 | 26 | 8 | 3265 |
| [inanis-1.5.0.pgn](inanis-1.5.0.pgn) | 2994 | 143 | 40 | 17 | 3252 |
| [wahoo-4.0.0.pgn](wahoo-4.0.0.pgn) | 3095 | 132 | 46 | 22 | 3310 |
| [simbelmyne-1.10.0.pgn](simbelmyne-1.10.0.pgn) | 3237 | 96 | 55 | 49 | 3320 |
| [weiss-2.0.pgn](weiss-2.0.pgn) | 3319 | 59 | 70 | 71 | 3298 |

The ratings are for one CPU, from the list of December 22, 2026.

## Conditions

- **Clock:** 60 seconds plus 0.5 seconds per move, one thread per engine. CCRL Blitz uses the equivalent of 2 minutes plus 1 second on an Intel i7-4770K.
- **Settings:** 128 MB hash for every engine, and Nhi without an opening book (`OwnBook` off).
- **PC:** AMD Ryzen 9 9950X3D, 15 games at once.
- **Openings:** 100 random start positions per opponent, each played twice with colours swapped. The position is in the `FEN` tag, and move numbers count from there.
- **Early finishes:** a game counts as won once both engines have agreed on a score beyond ±10 pawns for five plies in a row. From ply 80, it counts as drawn after ten plies in a row within ±0.10 pawns, and at ply 400 in any case. The `Termination` tag gives the reason: `ADJ_WIN`, `ADJ_DRAW` and `PLY_CAP` are these rules, and the others are the rules of chess. Most games therefore stop before mate.
- **Reliability:** no game ended by a crash, an illegal move or a loss on time.

## Which build

The games were played with a build from just before 1.0, using the same network as the release (`nn.bin` on the [releases page](https://github.com/ozbot11/nhi/releases/tag/v1.0)), compiled on the test PC with `-march=native`, which includes AVX-512. The changes between that build and the release are the engine's name, the built-in network, and time management with a fixed number of moves per time control, which these games did not use. `bench 11` gives 2,116,987 nodes for both.

The AVX2 and SSE4 downloads are slower than the AVX-512 one, so expect a little less from them.

## Calculation

The rating is the value R at which the expected score over all 1,000 games equals the actual score of 714.5, where the expected score of one game against an opponent rated r is `1 / (1 + 10^((r - R) / 400))`.

The ± 20 is a 95% interval, computed from the pairs of games that share a start position. The opponents' own ratings are uncertain by 7 to 17 points, and including that barely widens it. It does not cover the differences between CCRL's conditions and these.
