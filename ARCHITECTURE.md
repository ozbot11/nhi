# Architecture

| Files | Role |
|-------|------|
| `types.h`, `board.*`, `zobrist.*` | Position, make/undo, hashing |
| `movegen.*`, `perft.*` | Legal move generation, attack queries, static exchange evaluation |
| `search.*`, `tt.*` | Search, move ordering, time checks, transposition table |
| `eval.*`, `nnue.*` | Handcrafted evaluation, NNUE inference |
| `uci.*`, `book.*` | UCI loop, time allocation, bench, Polyglot book |
| `train/`, `scripts/` | Self-play data, training, network check, opening book, SPRT |

The search runs on one or more threads (Lazy SMP). Each thread's state is in a `Worker`; they share only the transposition table.

## Board

`Board` holds the position twice: a `squares[64]` mailbox, and bitboards per piece (`bb`) and per colour (`occ`). All changes go through `setSq()`, which keeps the two in sync.

`makeMove()` updates the Zobrist hash incrementally and pushes an `UndoInfo` onto `history`. `undoMove()` restores the hash, castling rights and clocks from that record. The record also lists the one or two pieces the move removed and added, which is what the NNUE needs for its incremental update.

The en passant square is set, and hashed, after every double pawn push, even when no capture is possible. Polyglot hashes it only when a pawn can capture, so `book.cpp` computes its own key.

## Move generation

`generateMoves()` returns legal moves only.

- **Attacks.** Knights, kings and pawns use lookup tables. Bishops and rooks use magic bitboards: `((occ & mask) * magic) >> shift` indexes a table of attack sets, with 5,248 entries for bishops and 102,400 for rooks. A queen combines both. Magics are found by trial at startup from a fixed seed, so no constants are stored.
- **Legality.** Nothing is made and undone. A non-king move is accepted without a test unless the side is in check, the move is en passant, or the piece stands on a line from its king. Otherwise the generator recomputes the attackers of the king with the occupancy after the move. King moves are always tested, and in double check only they are generated.
- **Quiescence** calls it with `capturesOnly`, which skips quiet moves instead of filtering them out later.
- **SEE.** `seeGE(move, threshold)` runs the swap algorithm on the target square and adds sliders uncovered by earlier captures. It ignores pins, and counts castling, promotions and en passant as exactly 0.

## Search

`iterativeDeepening()` calls `searchRoot()`, which calls `alphaBetaSearch()` and, at depth 0, `quiescence()`. Scores are centipawns for the side to move. The search is fail-soft: a score outside the window is returned as found, as a bound on the true score.

Names in `code` such as `RfpMargin` below are constants in `src/tune.h`. Their values come from self-play tuning (see Testing).

### Root

From depth 4, each iteration starts with a window of ±25 cp around the previous score. After a fail low or fail high the window widens by a step that doubles each time, and opens fully once the step exceeds 1000. The deepening loop ends early when a forced mate is found.

### Order of work at a node

Depth is in plies. "Improving" means that the static evaluation is higher than two plies earlier. The static evaluation used by the search includes the correction history below.

1. **Check extension.** A node in check is searched one ply deeper. There is no budget: every such node is extended, and `MAX_PLY` (64) bounds the recursion. The `extLeft` parameter is left over from an earlier budget and has no effect.
2. **Transposition table.** An entry of sufficient depth returns its score or narrows the window.
3. **Internal iterative reduction.** One ply less at depth ≥ 4 without a TT move.
4. **Reverse futility pruning.** Non-PV, not in check, depth ≤ 8: return the static evaluation if it is at least `RfpMargin * (depth - improving)` above beta.
5. **Razoring.** Non-PV, not in check, depth ≤ 3, and static evaluation `+ RazorMul * depth + RazorBase` ≤ alpha: run the quiescence search and return its score if it stays at or below alpha.
6. **Null move.** Non-PV, not in check, depth ≥ 3, static evaluation ≥ beta, and a piece other than pawns and king on the board. The reduction is `R = (NmpBase + NmpDepth * depth) / 1024`, about 3 plus a third of the depth, and the null move is searched to `depth - 1 - R`. Only two null moves in a row are forbidden.
7. **Move loop**, with the pruning, extensions and reductions below.

### Correction history

For each side to move and pawn structure (a 14-bit hash), a running average of how far search results were from the static evaluation, limited to ±64 centipawns. It is added to the static evaluation. Nodes in check, and nodes whose best move is a capture, don't update it.

### Shallow pruning

These apply at non-PV nodes that are not in check, after the first move, and never while alpha is a mated score.

| Rule | Depth | Skips |
|------|-------|-------|
| Late move pruning | ≤ 6 | Quiet moves from number `(LmpBase + LmpMul * depth²) / 100`, or half of that when not improving |
| Futility pruning | ≤ 6 | Quiet moves when static evaluation `+ FutBase + FutMul * depth` ≤ alpha |
| SEE pruning | ≤ 8 | Quiet moves losing more than `SeeQuiet * depth`, captures losing more than `SeeCapture * depth` |

### Singular extensions

At depth ≥ 8, the TT move is tested if its entry is at most 3 plies shallower than the node and is not an upper bound or a mate score. The same node is searched again without that move, to depth `(depth - 1) / 2`, against `sBeta = ttScore - SingMargin * depth / 16`:

- Every other move fails low: the TT move is singular and is extended by one ply. At non-PV nodes it gets two plies if they fail low by more than `DoubleMargin`, at most six times per path.
- Otherwise, if `sBeta >= beta`: a second move also beats beta, so the node returns `sBeta` (multi-cut).
- Otherwise, if `ttScore >= beta`: the TT move is reduced by one ply.

The verification search skips the TT probe and store, null move, razoring, reverse futility pruning and internal iterative reduction. It also runs the check extension again, so the caller subtracts one ply when in check. Singular tests stop at ply `2 * rootDepth` to prevent runaway extensions.

### Late move reductions

Quiet moves from the third onward are reduced at depth ≥ 3 when not in check. The base is `(LmrBase + 10000 * ln(depth) * ln(moveIndex) / LmrDiv) / 100`, then:

- one ply less at PV nodes, for killers, and for moves that give check
- one ply more when not improving
- adjusted by `(history + continuation history) / LmrHist`

A reduced move that beats alpha is searched again at full depth, and then with the full window if it lands inside it.

### Move ordering

TT move, captures with SEE ≥ 0 by MVV-LVA, quiet promotions, two killers, the countermove, other quiet moves by history, and last the captures that lose material. Moves are scored once and picked by selection, which is cheaper than sorting when a cutoff comes early.

Quiet history is the sum of three values:

- **Main history** by `[piece][to]`.
- **Continuation history** by `[earlier piece][earlier to][piece][to]`, looked up for the move one ply ago and the move two plies ago. Both lookups share one table.

A quiet cutoff adds `min(HistBonusMax, HistBonusMul * depth)` to the move and subtracts it from the quiet moves tried before it. The gravity update `h += bonus - h * |bonus| / 16384` keeps values bounded. Between searches of a game, main history is halved, and continuation history and countermoves are kept. `ucinewgame` clears everything.

### Quiescence

Captures and promotions only, skipping captures with SEE < 0. TT entries of any depth can cut off, since they are at least as deep. A side in check still stands pat: searching all evasions was tried and lost 9.5 ± 9.0 Elo in SPRT.

### Draws

A move into a position already seen, in the game or on the search path, scores -10 for the side making it. One earlier occurrence is enough.

A position scores 0 once 50 moves have passed without a capture or pawn move, unless the side to move is checkmated, and when neither side can ever mate: bare kings, one minor piece in all, or only bishops on one colour.

### Transposition table

16-byte entries, one per index, in a table of `Hash` MB (16 by default, 2^20 entries). An entry is a data word and the key XOR that word. Threads read and write without locks: if two write the same entry at once, the halves don't match and it reads as a miss. An entry is replaced by a different position, by an equal or deeper search, or by an exact score. There is no aging. Mate scores are stored relative to the node rather than the root. When a search fails low without a best move, the TT move found earlier is kept.

### Threads

The main thread runs iterative deepening as with one thread. Each helper searches its own copy of the board and skips some depths in its own pattern, so that threads spread out instead of repeating the same work. When the main thread is done, the helpers stop. A helper's move is played if it finished at least as deep with a better score, or deeper with a score no worse.

Self-play at 8+0.08 on a Ryzen 9950X3D: 4 threads scored +144 ± 20 Elo against 1, and 8 threads +177 ± 30.

### Time

With a clock, the soft limit is `time / 25 + 3/4 * increment` and the hard limit is `min(4 * soft, time / 4 + increment, time - overhead)`, where the overhead is the `Move Overhead` option. With `movestogo` below 24, 25 becomes `movestogo + 1`, and with `movestogo` below 3, 4 becomes `movestogo + 1`, so the last move before the time control uses at most half of what is left. `time` is then also reduced by the overhead times `movestogo + 2`, but at most by half. The soft limit is scaled by 0.6 to 1.4 according to how long the best move has been stable, and no iteration starts after it. The hard limit stops the search mid-iteration. `movetime` sets only a hard limit.

Commands are read on a separate input thread, while the search stays on the main thread. Searches are numbered, and `stop` ends the latest one read so far, so it works even before that search has started and can never end a later one. Depth 1 always finishes.

## Evaluation

`evaluate()` uses the NNUE when a network is loaded and `UseNNUE` is on, and the handcrafted evaluation otherwise.

### Handcrafted

Material, piece-square tables, bishop pair, doubled, isolated and passed pawns, rooks on open files, and king shelter. There is one set of weights for all game phases.

**Known issue:** the piece-square tables are written with rank 8 first but indexed with A1 = 0, so each side reads them upside down. A white pawn gets +50 on a2 and +5 on a7. Correcting this changes the evaluation, so it needs its own SPRT.

### NNUE

```
768 × buckets -> H   (shared by both perspectives)
[side to move, other side], clamped to [0, 1]   (2H)
2H -> 32, clamped to [0, 1]
32 -> 1, centipawns for the side to move
```

**Features.** Each perspective has 768 inputs: piece type × own/their × square, with the board flipped vertically for Black. King buckets repeat the 768 inputs per bucket, and the perspective's own king square picks the bucket. With mirroring, a king on files e-h flips the board left to right first, so bucket maps need only files a-d. `featureIndex()` in `nnue.cpp` must match `fen_to_features()` in `train.py`; `scripts/check_net.py` tests that.

**Attack inputs.** A version 4 network has 3072 inputs instead: the 768 are repeated for whether an enemy piece attacks the piece and whether its own side defends it. `attackMaps()` works both out, ignoring pins. A move can change them anywhere on the board, so `updateAttacks()` finds the pieces to update by comparing the position with the last one evaluated. Train with `--attacks`; this does not combine with king buckets.

**File format.** Little-endian float32. Version 3 stores the width, bucket count, mirroring flag and the bucket map itself, so bucket layouts can change without touching the engine. Version 2 has 1 bucket and no mirroring. Version 4 has the attack inputs. H must be a multiple of 32 and at most 1024, with at most 32 buckets.

**Built-in network.** With `EMBED_NET`, the assembler copies the network file into the binary (`.incbin` in `nnue.cpp`). It is loaded at startup unless the working directory has an `nn.bin`.

**Accumulator.** The first layer is kept as a stack indexed by `history.size()`. Entries are marked stale on `makeMove()` and filled in only when a position is evaluated, starting from the nearest valid ancestor within 16 plies. The two perspectives are tracked separately: when a king changes bucket or board half, only its own side is recomputed.

**Quantization.** Weights are converted to int16 at load time, so training and the file format stay in float. Both scales are chosen per network:

- `QA`, for the accumulator, is the largest scale (up to 4096) at which the bias plus the 32 largest weights of any neuron fits in int16. Networks that would need less than 64 are rejected.
- `QB`, for the second layer, is the largest scale at which the weights fit in int16 and the worst-case dot product stays within 2·10⁹, inside int32.

The 32 → 1 layer stays in float. Output is clamped to ±20000 cp to keep it away from mate scores.

**Speed.** The hot loops are templates on H for 256, 384, 512 and 768, with a generic version for other widths. Only about a third of the second layer's inputs are non-zero, so `l2Sums()` lists those and adds up their rows of weights, two rows at a time with one multiply-add instruction. It has SSE2, AVX2 and AVX-512 versions that give exactly the same sums as the plain loop used elsewhere.

## Training

**Data** (`train/generate.py`). Each game opens with 6 to 10 random plies and is retried if a shallow search already sees one side more than 300 cp ahead. The engine then plays itself at fixed depth, and the search that picks the move also labels the position. Positions in check, or whose best move is a capture or promotion, are not recorded. A game ends at a mate score, a draw, 300 plies, or 4 plies in a row at 1500 cp or more. Labels are centipawns from White's view, followed by the result of the game (1, 0.5 or 0), which is empty for games stopped at 300 plies.

`train/data.csv` is an early sample that predates this generator.

**Training** (`train/train.py`). Labels are clamped to ±2000 cp, and rows at ±20000 or beyond are dropped as mates. The loss is the squared error between `sigmoid(cp / 400)` of prediction and label, which weights errors near equality more than errors in decided positions. With `--result-weight W`, the target is `(1 - W) * sigmoid(cp / 400) + W * result` for rows that have a result. The optimizer is Adam, or AdamW with `--wd`, with a cosine schedule. The epoch with the lowest validation loss is exported.

- **Initialization.** The output bias starts at the mean label and the second-layer biases at 0.5. Otherwise the first steps push every unit out of the clamp's range, where it has no gradient, and the network collapses to a constant.
- **Factorizer** (`--factorizer`, with buckets). A set of 768 rows shared by all buckets is trained alongside the bucket rows and added into them at export. The engine never sees it.
- **Weight decay** (`--wd`). Networks with king buckets or attack inputs have several weights for every weight of a plain one, and memorise positions more easily. In trials with attack inputs, 0.1 gave the lowest validation loss of the values between 0 and 0.3. Without it, that network lost to a plain one; with it, it won.

**Validation split.** By default, 2% of the data is held out in blocks of 4096 consecutive rows. The generator writes each game's rows together, so this keeps most validation games out of training. It reduces same-game leakage but does not eliminate it:

- A game that crosses the edge of a held-out block has rows on both sides.
- Different games can reach the same positions.
- It relies on row order. A shuffled file gets no protection.

Validation loss is therefore slightly optimistic, and only a match decides whether a network is stronger. `--val-split random` holds out single rows, which leaks nearly every game and flatters networks that memorise them.

## Testing

- **`perft`** checks move generation against known node counts for two positions.
- **`bench`** searches 40 fixed positions from a cleared state. The node count identifies the search behaviour for a given evaluation.
- **`evalcheck`** compares the incremental int16 evaluation with `nnueEvaluateFloat()` over random games that include take-backs.
- **`spsa.py`** tunes the constants in `src/tune.h` by self-play, on a build with `-DTUNE=ON`. The result still has to pass `sprt.py`.
- **`sprt.py`** plays game pairs with colours swapped and runs a pentanomial GSPRT on logistic Elo. It adjudicates wins when both engines report 1000 cp or more, and late draws when both stay within 10 cp.
