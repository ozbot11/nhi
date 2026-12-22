#include "search.h"
#include "movegen.h"
#include "eval.h"
#include "tt.h"
#include "zobrist.h"
#include "uci.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

static constexpr int MAX_PLY = 64;

// ── Feature switches ──────────────────────────────────────────────────────────
// Each can be turned off at compile time (-DUSE_X=0) so SPRT can measure it alone.
#ifndef USE_TT_KEEP_MOVE
#define USE_TT_KEEP_MOVE 1     // a fail-low keeps the TT move found earlier
#endif
#ifndef USE_CONT_HIST
#define USE_CONT_HIST 1        // continuation history in move ordering
#endif
#ifndef USE_CONT_HIST_LMR
#define USE_CONT_HIST_LMR 1    // continuation history in late move reductions
#endif
#ifndef USE_SINGULAR
#define USE_SINGULAR 1         // singular extensions + multi-cut
#endif

// ── Killer moves ──────────────────────────────────────────────────────────────
static Move g_killers[MAX_PLY][2];

// ── History heuristic ─────────────────────────────────────────────────────────
// Quiet move scores by [piece][to], kept in (-HISTORY_MAX, HISTORY_MAX) by a
// "gravity" update: big values move less, so old information fades.
static constexpr int HISTORY_MAX = 16384;
static int g_history[13][64];

static void updateHistory(int& h, int bonus) {
    h += bonus - h * std::abs(bonus) / HISTORY_MAX;
}

// ── Continuation history ──────────────────────────────────────────────────────
// Quiet move scores by [earlier piece][earlier to][piece][to]: how well a move
// works as a follow-up to the move one ply ago (the opponent's) and two plies
// ago (our own). Both use the same table.
using ContHist = int16_t[13][64];
static ContHist g_contHist[13][64];

// Move made at each ply of the current path (EMPTY for a null move)
static struct { Piece piece; int to; } g_moveStack[MAX_PLY + 1];

static ContHist* contHistAt(int ply) {
    if (!USE_CONT_HIST || ply < 0 || g_moveStack[ply].piece == EMPTY) return nullptr;
    return &g_contHist[g_moveStack[ply].piece][g_moveStack[ply].to];
}

static int contHistScore(const ContHist* c1, const ContHist* c2, int piece, int to) {
    return (c1 ? (*c1)[piece][to] : 0) + (c2 ? (*c2)[piece][to] : 0);
}

static void updateContHist(ContHist* c, int piece, int to, int bonus) {
    if (!c) return;
    int h = (*c)[piece][to];
    updateHistory(h, bonus);
    (*c)[piece][to] = (int16_t)h;
}

// ── Singular extension state ──────────────────────────────────────────────────
static Move g_excluded[MAX_PLY + 1];  // move left out of the search at this ply
static int  g_rootDepth = 0;

// ── Countermove heuristic: the quiet move that refuted [piece][to] last time ─
static Move g_counter[13][64];

// ── Late move reduction table: reduction by depth and move number ────────────
static int g_lmr[64][64];
static struct LmrInit {
    LmrInit() {
        for (int d = 0; d < 64; ++d)
            for (int m = 0; m < 64; ++m)
                g_lmr[d][m] = (d && m) ? (int)(0.75 + std::log(d) * std::log(m) / 2.25) : 0;
    }
} g_lmrInit;

// ── Game + search path hashes for repetition detection ────────────────────────
// g_gameHashes: all positions from the game before the search started
// g_searchStack: positions along the current search path (indexed by ply)
static std::vector<uint64_t> g_gameHashes;
static uint64_t g_searchStack[MAX_PLY * 2];

// Static eval at each ply of the current path (-INF_SCORE when in check),
// to tell whether the side to move is doing better than two plies ago.
static int g_evalStack[MAX_PLY + 1];

// ── Recent game moves for shuffle/reversal detection ──────────────────────────
static std::vector<std::pair<int,int>> g_gameMoveHistory;

void setGameMoves(const std::vector<std::pair<int,int>>& moves) {
    g_gameMoveHistory = moves;
}

// ── Time management ────────────────────────────────────────────────────────────
using Clock = std::chrono::steady_clock;
static Clock::time_point g_startTime;
static int               g_timeLimitMs = -1;
static bool              g_timesUp     = false;

static bool isTimesUp() {
    if (g_timeLimitMs < 0) return false;
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now() - g_startTime).count();
    return elapsed >= g_timeLimitMs;
}

// ── Node counter (reported in UCI info) ──────────────────────────────────────
static uint64_t g_nodes = 0;
static bool     g_silent = false;

void setSearchSilent(bool silent) { g_silent = silent; }
uint64_t lastSearchNodes() { return g_nodes; }

// ── Mate score helpers ────────────────────────────────────────────────────────
// Mate scores are stored as "mate in N plies from this node" in the TT, and as
// "mate in N plies from the root" everywhere else, so they stay correct when a
// position is reached at a different ply.
static constexpr int MATE_BOUND = MATE_SCORE - 2 * MAX_PLY;

static int scoreToTT(int s, int ply) {
    if (s >=  MATE_BOUND) return s + ply;
    if (s <= -MATE_BOUND) return s - ply;
    return s;
}
static int scoreFromTT(int s, int ply) {
    if (s >=  MATE_BOUND) return s - ply;
    if (s <= -MATE_BOUND) return s + ply;
    return s;
}

// ── Move ordering ─────────────────────────────────────────────────────────────
static const int MVV_LVA[6][6] = {
    {15, 25, 35, 45, 55, 65},
    {14, 24, 34, 44, 54, 64},
    {13, 23, 33, 43, 53, 63},
    {12, 22, 32, 42, 52, 62},
    {11, 21, 31, 41, 51, 61},
    {10, 20, 30, 40, 50, 60},
};

static int pieceTypeIdx(Piece p) {
    if (p >= WP && p <= WK) return p - WP;
    if (p >= BP && p <= BK) return p - BP;
    return 0;
}

// Order: TT move, winning/equal captures (MVV-LVA), quiet promotions,
// killers, countermove, other quiets by history, losing captures.
static int scoreMoveForOrdering(const Board& board, const Move& m,
                                const Move& ttMove, int ply,
                                const Move& counter = NULL_MOVE,
                                const ContHist* c1 = nullptr,
                                const ContHist* c2 = nullptr) {
    if (m == ttMove) return 1000000;

    Piece victim = board.squares[m.to];
    if (m.isEnPassant) victim = board.whiteToMove ? BP : WP;

    if (victim != EMPTY) {
        Piece attacker = board.squares[m.from];
        int mvvLva = MVV_LVA[pieceTypeIdx(attacker)][pieceTypeIdx(victim)];
        // Captures that lose material (SEE < 0) go after the quiet moves
        return seeGE(board, m, 0) ? 100000 + mvvLva : -100000 + mvvLva;
    }
    if (m.promotion != EMPTY) return 90000;

    if (ply >= 0 && ply < MAX_PLY) {
        if (m == g_killers[ply][0]) return 80000;
        if (m == g_killers[ply][1]) return 79000;
    }
    if (m == counter) return 78000;

    Piece p = board.squares[m.from];
    if (p != EMPTY && p < 13) {
        return g_history[(int)p][(int)m.to] + contHistScore(c1, c2, p, m.to);
    }
    return 0;
}

// Score every move once; the search then picks the best remaining move each
// step (cheaper than a full sort when a cutoff comes early).
static void scoreMoves(const std::vector<Move>& moves, std::vector<int>& scores,
                       const Board& board, const Move& ttMove, int ply,
                       const Move& counter = NULL_MOVE,
                       const ContHist* c1 = nullptr, const ContHist* c2 = nullptr) {
    scores.resize(moves.size());
    for (size_t i = 0; i < moves.size(); ++i)
        scores[i] = scoreMoveForOrdering(board, moves[i], ttMove, ply, counter, c1, c2);
}

static void pickNext(std::vector<Move>& moves, std::vector<int>& scores, size_t i) {
    size_t best = i;
    for (size_t j = i + 1; j < moves.size(); ++j)
        if (scores[j] > scores[best]) best = j;
    if (best != i) {
        std::swap(moves[i], moves[best]);
        std::swap(scores[i], scores[best]);
    }
}

static void orderMoves(std::vector<Move>& moves, const Board& board,
                       const Move& ttMove, int ply) {
    std::vector<int> scores;
    scoreMoves(moves, scores, board, ttMove, ply);
    for (size_t i = 0; i < moves.size(); ++i) pickNext(moves, scores, i);
}

// ── Quiescence search ─────────────────────────────────────────────────────────
static int quiescence(Board& board, int alpha, int beta, int ply) {
    ++g_nodes;

    // TT cutoff from any earlier search of this position
    if (TTEntry* tte = TT::probe(board.zobristHash)) {
        int s = scoreFromTT(tte->score, ply);
        if (tte->flag == TT_EXACT ||
            (tte->flag == TT_LOWERBOUND && s >= beta) ||
            (tte->flag == TT_UPPERBOUND && s <= alpha))
            return s;
    }

    int standPat = evaluate(board);
    if (standPat >= beta) return beta;
    if (standPat > alpha) alpha = standPat;

    std::vector<Move> moves = generateMoves(board, true);  // captures + promotions
    // Search the most promising captures first (MVV-LVA); without this the
    // quiescence tree explodes.
    std::vector<int> scores;
    scoreMoves(moves, scores, board, NULL_MOVE, -1);
    for (size_t i = 0; i < moves.size(); ++i) {
        pickNext(moves, scores, i);
        const Move m = moves[i];
        // Skip captures that lose material
        if (m.promotion == EMPTY && !seeGE(board, m, 0)) continue;

        board.makeMove(m);
        int score = -quiescence(board, -beta, -alpha, ply + 1);
        board.undoMove();

        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// ── Alpha-beta with TT, LMR, PVS, check extensions ───────────────────────────
// extLeft: remaining extension budget for this branch (prevents cascade)
static int alphaBetaSearch(Board& board, int depth, int alpha, int beta,
                           bool inNullMove, int ply, int extLeft) {
    ++g_nodes;

    // Hard ply cap
    if (ply >= MAX_PLY) return quiescence(board, alpha, beta, ply);

    // Check extension: always search one ply deeper when in check
    // (extLeft is no longer used as a budget).
    Color us = board.sideToMove();
    bool inCheck = isInCheck(board, us);
    if (inCheck) ++depth;

    // Time check
    if (g_timeLimitMs >= 0 && (ply & 3) == 0 && isTimesUp()) {
        g_timesUp = true;
        return 0;
    }

    if (depth <= 0) return quiescence(board, alpha, beta, ply);

    // Record current position in the search path for repetition detection
    g_searchStack[ply] = board.zobristHash;

    int origAlpha = alpha;
    const bool isPV = beta - alpha > 1;

    // Set while a singular search at this node asks "how good is the position
    // without the TT move?"; its result must not reach the TT.
    const Move excluded = g_excluded[ply];
    const bool singularSearch = !excluded.isNull();

    // ── TT probe ──────────────────────────────────────────────────────────────
    Move ttMove = NULL_MOVE;
    int  ttDepth = -1, ttScore = 0;
    uint8_t ttFlag = TT_UPPERBOUND;
    TTEntry* tte = singularSearch ? nullptr : TT::probe(board.zobristHash);
    if (tte) {
        ttMove  = tte->bestMove;
        ttDepth = tte->depth;
        ttFlag  = tte->flag;
        ttScore = scoreFromTT(tte->score, ply);
        if ((int)tte->depth >= depth) {
            int s = scoreFromTT(tte->score, ply);
            if (tte->flag == TT_EXACT)      return s;
            if (tte->flag == TT_LOWERBOUND) { if (s > alpha) alpha = s; }
            if (tte->flag == TT_UPPERBOUND) { if (s < beta)  beta  = s; }
            if (alpha >= beta) return s;
        }
    }

    // ── Internal iterative reduction ──────────────────────────────────────────
    // No TT move to search first: this node is probably not important, and a
    // shallower search fills the TT for next time.
    if (depth >= 4 && ttMove.isNull() && !singularSearch) --depth;

    // ── Static evaluation ─────────────────────────────────────────────────────
    const int staticEval = inCheck ? -INF_SCORE : evaluate(board);
    g_evalStack[ply] = staticEval;
    // "Improving": our static eval is better than at our previous move
    const bool improving = !inCheck && ply >= 2 && g_evalStack[ply - 2] != -INF_SCORE &&
                           staticEval > g_evalStack[ply - 2];

    // ── Reverse futility pruning ──────────────────────────────────────────────
    // Far enough above beta at low depth: assume the opponent can't catch up.
    if (!isPV && !inCheck && !singularSearch && depth <= 8 && std::abs(beta) < MATE_BOUND &&
        staticEval - 80 * (depth - improving) >= beta)
        return staticEval;

    // ── Generate moves ────────────────────────────────────────────────────────
    std::vector<Move> moves = generateMoves(board);
    if (moves.empty()) {
        return inCheck ? -MATE_SCORE + ply : 0;  // prefer shorter mates
    }

    // ── Null move pruning ─────────────────────────────────────────────────────
    if (!inNullMove && !singularSearch && !isPV && !inCheck && depth >= 3 && staticEval >= beta) {
        int b0 = (us == WHITE) ? WN : BN;   // knight, bishop, rook, queen follow
        bool hasNonPawn = (board.bb[b0] | board.bb[b0 + 1] |
                           board.bb[b0 + 2] | board.bb[b0 + 3]) != 0;
        if (hasNonPawn) {
            board.whiteToMove  = !board.whiteToMove;
            board.zobristHash ^= Zobrist::sideKey;
            int oldEP = board.enPassantSquare;
            if (oldEP >= 0) {
                board.zobristHash ^= Zobrist::epKeys[fileOf(oldEP)];
                board.enPassantSquare = -1;
            }

            g_moveStack[ply] = {EMPTY, 0};
            const int R = 3 + depth / 3;
            int score = -alphaBetaSearch(board, depth - 1 - R, -beta, -beta + 1,
                                         true, ply + 1, extLeft);

            board.whiteToMove  = !board.whiteToMove;
            board.zobristHash ^= Zobrist::sideKey;
            board.enPassantSquare = oldEP;
            if (oldEP >= 0)
                board.zobristHash ^= Zobrist::epKeys[fileOf(oldEP)];

            if (!g_timesUp && score >= beta) return beta;
        }
    }

    // ── Order moves ───────────────────────────────────────────────────────────
    // Countermove for the opponent's last move (piece now standing on its 'to')
    Move counterMove = NULL_MOVE;
    int prevPiece = EMPTY, prevTo = 0;
    if (!board.history.empty()) {
        prevTo    = board.history.back().move.to;
        prevPiece = board.squares[prevTo];
        if (prevPiece != EMPTY) counterMove = g_counter[prevPiece][prevTo];
    }
    ContHist* const cont1 = contHistAt(ply - 1);
    ContHist* const cont2 = contHistAt(ply - 2);
    std::vector<int> scores;
    scoreMoves(moves, scores, board, ttMove, ply, counterMove, cont1, cont2);
    Move  quietsTried[64];
    Piece quietPieces[64];
    int   nQuiets = 0;

    // ── Search ────────────────────────────────────────────────────────────────
    Move bestMove = NULL_MOVE;
    int moveIdx = 0;

    for (size_t mi = 0; mi < moves.size(); ++mi) {
        pickNext(moves, scores, mi);
        const Move m = moves[mi];
        if (singularSearch && m == excluded) continue;
        bool isQuiet = (board.squares[m.to] == EMPTY && !m.isEnPassant
                        && m.promotion == EMPTY);
        Piece movingPiece = board.squares[m.from];

        // ── Quiet move pruning at shallow depth (non-PV, not in check) ─────────
        if (!isPV && !inCheck && isQuiet && moveIdx > 0 && alpha > -MATE_BOUND) {
            // Late move pruning: enough quiet moves tried already
            if (depth <= 6 && moveIdx >= (3 + depth * depth) / (2 - improving)) continue;
            // Futility pruning: even a good quiet move won't reach alpha
            if (depth <= 6 && staticEval + 100 + 100 * depth <= alpha) continue;
        }
        // SEE pruning: moves that lose too much material at shallow depth
        if (!isPV && !inCheck && moveIdx > 0 && alpha > -MATE_BOUND && depth <= 8 &&
            !seeGE(board, m, isQuiet ? -50 * depth : -100 * depth))
            continue;

        // ── Singular extension ────────────────────────────────────────────────
        // If every other move is clearly worse than the TT move (they all fail
        // low against a bound a bit under its score), search the TT move deeper.
        int extension = 0;
        if (USE_SINGULAR && !singularSearch && m == ttMove && depth >= 8 &&
            ttDepth >= depth - 3 && ttFlag != TT_UPPERBOUND &&
            std::abs(ttScore) < MATE_BOUND && ply < 2 * g_rootDepth) {
            const int sBeta = ttScore - 2 * depth;
            g_excluded[ply] = m;
            // The callee adds the check extension again, so take it off here
            const int s = alphaBetaSearch(board, (depth - 1) / 2 - inCheck, sBeta - 1, sBeta,
                                          inNullMove, ply, extLeft);
            g_excluded[ply] = NULL_MOVE;
            if (g_timesUp) return 0;
            if (s < sBeta)            extension = 1;
            else if (sBeta >= beta)   return beta;     // multi-cut: another move also beats beta
            else if (ttScore >= beta) extension = -1;  // not singular, likely cutoff anyway
        }
        const int newDepth = depth - 1 + extension;

        g_moveStack[ply] = {movingPiece, m.to};
        board.makeMove(m);

        // ── Repetition detection: score as draw if position seen before ────────
        // Count occurrences in game history and current search path
        int score;
        {
            uint64_t h = board.zobristHash;
            int reps = 0;
            for (uint64_t gh : g_gameHashes) if (gh == h) ++reps;
            for (int p = ply - 1; p >= 0; p -= 2) if (g_searchStack[p] == h) ++reps;
            if (reps >= 1) {
                score = -10;
                board.undoMove();
                // Apply draw score to alpha-beta bounds
                if (score >= beta) return beta;
                if (score > alpha) { alpha = score; bestMove = m; }
                ++moveIdx;
                continue;
            }
        }

        // inNullMove only stops two null moves in a row, so children get false.
        if (moveIdx == 0) {
            score = -alphaBetaSearch(board, newDepth, -beta, -alpha,
                                     false, ply + 1, extLeft);
        } else {
            // Late move reductions: quiet moves late in the order get a
            // shallower search, less so at PV nodes, for killers, moves with
            // good history and moves that give check.
            int reduction = 0;
            if (!inCheck && isQuiet && depth >= 3 && moveIdx >= 2) {
                reduction = g_lmr[std::min(depth, 63)][std::min(moveIdx, 63)];
                if (isPV) --reduction;
                if (!improving) ++reduction;
                if (m == g_killers[ply][0] || m == g_killers[ply][1]) --reduction;
                if (isInCheck(board, board.sideToMove())) --reduction;
                int hist = g_history[(int)movingPiece][(int)m.to];
                if (USE_CONT_HIST_LMR) hist += contHistScore(cont1, cont2, movingPiece, m.to);
                reduction -= hist / 8192;
                reduction = std::max(0, std::min(reduction, depth - 2));
            }

            score = -alphaBetaSearch(board, newDepth - reduction, -alpha - 1, -alpha,
                                     false, ply + 1, extLeft);

            if (!g_timesUp && score > alpha && reduction > 0) {
                score = -alphaBetaSearch(board, newDepth, -alpha - 1, -alpha,
                                         false, ply + 1, extLeft);
            }

            if (!g_timesUp && score > alpha && score < beta) {
                score = -alphaBetaSearch(board, newDepth, -beta, -alpha,
                                         false, ply + 1, extLeft);
            }
        }

        board.undoMove();

        if (g_timesUp) return 0;

        if (score >= beta) {
            if (!singularSearch)
                TT::store(board.zobristHash, depth, scoreToTT(beta, ply), TT_LOWERBOUND, m);
            if (isQuiet && ply < MAX_PLY) {
                if (!(m == g_killers[ply][0])) {
                    g_killers[ply][1] = g_killers[ply][0];
                    g_killers[ply][0] = m;
                }
                // Reward the cutoff move, penalise the quiets tried before it
                const int bonus = std::min(1500, 150 * depth);
                updateHistory(g_history[(int)movingPiece][(int)m.to], bonus);
                updateContHist(cont1, movingPiece, m.to, bonus);
                updateContHist(cont2, movingPiece, m.to, bonus);
                for (int q = 0; q < nQuiets; ++q) {
                    const int qp = quietPieces[q], qt = quietsTried[q].to;
                    updateHistory(g_history[qp][qt], -bonus);
                    updateContHist(cont1, qp, qt, -bonus);
                    updateContHist(cont2, qp, qt, -bonus);
                }
                if (prevPiece != EMPTY) g_counter[prevPiece][prevTo] = m;
            }
            return beta;
        }
        if (isQuiet && nQuiets < 64) {
            quietsTried[nQuiets]   = m;
            quietPieces[nQuiets++] = movingPiece;
        }
        if (score > alpha) {
            alpha    = score;
            bestMove = m;
        }
        ++moveIdx;
    }

    if (singularSearch) return alpha;

    uint8_t flag = (alpha > origAlpha) ? TT_EXACT : TT_UPPERBOUND;
    if (USE_TT_KEEP_MOVE && bestMove.isNull()) bestMove = ttMove;
    TT::store(board.zobristHash, depth, scoreToTT(alpha, ply), flag, bestMove);
    return alpha;
}

// ── Public helpers ────────────────────────────────────────────────────────────
void clearSearchState() {
    TT::clear();
    for (int i = 0; i < MAX_PLY; ++i) {
        g_killers[i][0] = NULL_MOVE;
        g_killers[i][1] = NULL_MOVE;
    }
    for (int p = 0; p < 13; ++p)
        for (int sq = 0; sq < 64; ++sq) {
            g_history[p][sq] = 0;
            g_counter[p][sq] = NULL_MOVE;
        }
    std::memset(g_contHist, 0, sizeof g_contHist);
}

// ── Root search ───────────────────────────────────────────────────────────────
// Searches every root move inside (alpha, beta). Returns the best score
// (fail-soft) and sets best to the best move if one beat alpha.
static int searchRoot(Board& board, std::vector<Move>& moves, int depth,
                      int alpha, int beta, Move& best) {
    constexpr int extBudget = 1;  // 1 check extension per branch
    int bestScore = -INF_SCORE;
    for (size_t idx = 0; idx < moves.size(); ++idx) {
        const Move m = moves[idx];
        g_moveStack[0] = {board.squares[m.from], m.to};
        board.makeMove(m);

        // Entering a position seen before in the game: score as a slight loss
        int score;
        bool isRep = false;
        for (uint64_t gh : g_gameHashes) if (gh == board.zobristHash) { isRep = true; break; }
        if (isRep) {
            score = -10;
        } else if (idx == 0) {
            score = -alphaBetaSearch(board, depth - 1, -beta, -alpha, false, 1, extBudget);
        } else {
            score = -alphaBetaSearch(board, depth - 1, -alpha - 1, -alpha, false, 1, extBudget);
            if (!g_timesUp && score > alpha && score < beta)
                score = -alphaBetaSearch(board, depth - 1, -beta, -alpha, false, 1, extBudget);
        }
        board.undoMove();
        if (g_timesUp) return bestScore;

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                alpha = score;
                best  = m;
            }
        }
        if (score >= beta) break;
    }
    // Keep the best move first for the next pass / iteration
    if (!best.isNull()) {
        auto it = std::find(moves.begin(), moves.end(), best);
        std::rotate(moves.begin(), it, it + 1);
    }
    return bestScore;
}

// ── Iterative deepening ───────────────────────────────────────────────────────
Move iterativeDeepening(Board& board, int maxDepth, int timeLimitMs, int softLimitMs) {
    g_startTime   = Clock::now();
    g_timeLimitMs = timeLimitMs;
    g_timesUp     = false;
    g_nodes       = 0;

    // Populate game history hashes for repetition detection
    g_gameHashes.clear();
    for (const auto& u : board.history)
        g_gameHashes.push_back(u.zobristHash);
    g_gameHashes.push_back(board.zobristHash);  // include current position
    for (int i = 0; i <= MAX_PLY; ++i) {
        g_evalStack[i] = -INF_SCORE;
        g_excluded[i]  = NULL_MOVE;
    }

    for (int i = 0; i < MAX_PLY; ++i) {
        g_killers[i][0] = NULL_MOVE;
        g_killers[i][1] = NULL_MOVE;
    }
    // Keep what history learned on earlier moves of the game, at half weight
    // (ucinewgame clears it).
    for (int p = 0; p < 13; ++p)
        for (int sq = 0; sq < 64; ++sq)
            g_history[p][sq] /= 2;

    Move bestMove = NULL_MOVE;
    Move prevBest = NULL_MOVE;
    int  prevScore = 0;
    int  stableIters = 0;  // iterations the best move has stayed the same

    std::vector<Move> moves = generateMoves(board);
    if (moves.empty()) return NULL_MOVE;

    for (int depth = 1; depth <= maxDepth; ++depth) {
        g_rootDepth = depth;
        orderMoves(moves, board, prevBest, 0);

        // Aspiration window around the previous iteration's score; widen on
        // a fail low / fail high and search again.
        int delta = 25;
        int alpha = -INF_SCORE, beta = INF_SCORE;
        if (depth >= 4) {
            alpha = std::max(-INF_SCORE, prevScore - delta);
            beta  = std::min( INF_SCORE, prevScore + delta);
        }
        int  score = 0;
        Move depthBest = NULL_MOVE;
        for (;;) {
            Move passBest = NULL_MOVE;
            score = searchRoot(board, moves, depth, alpha, beta, passBest);
            if (g_timesUp) {
                // A fail-high move from the unfinished pass is still better.
                if (!passBest.isNull() && score >= beta) bestMove = passBest;
                return bestMove.isNull() ? moves[0] : bestMove;
            }
            if (score <= alpha) {
                beta  = (alpha + beta) / 2;
                alpha = std::max(-INF_SCORE, score - delta);
            } else if (score >= beta) {
                beta = std::min(INF_SCORE, score + delta);
                if (!passBest.isNull()) bestMove = passBest;
            } else {
                depthBest = passBest;
                break;
            }
            delta *= 2;
            if (delta > 1000) { alpha = -INF_SCORE; beta = INF_SCORE; }
        }

        bestMove  = depthBest.isNull() ? moves[0] : depthBest;
        stableIters = (depth > 1 && bestMove == prevBest) ? stableIters + 1 : 0;
        prevBest  = bestMove;
        prevScore = score;

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - g_startTime).count();
        if (!g_silent) {
            std::cout << "info depth " << depth << " score ";
            if (score >= MATE_BOUND)
                std::cout << "mate " << (MATE_SCORE - score + 1) / 2;
            else if (score <= -MATE_BOUND)
                std::cout << "mate " << -(MATE_SCORE + score) / 2;
            else
                std::cout << "cp " << score;
            std::cout << " nodes " << g_nodes << " time " << ms
                      << " nps " << (ms > 0 ? g_nodes * 1000 / ms : g_nodes)
                      << " pv " << moveToString(bestMove) << "\n";
        }

        // A forced mate was found; searching deeper won't change the move.
        if (score >= MATE_BOUND || score <= -MATE_BOUND) break;

        if (timeLimitMs >= 0 && isTimesUp()) break;

        // Soft limit: a stable best move needs less time, a changing one more
        if (softLimitMs >= 0) {
            double scale = stableIters >= 4 ? 0.6 : stableIters >= 2 ? 0.85
                         : stableIters == 0 ? 1.4 : 1.0;
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - g_startTime).count();
            if (elapsed >= softLimitMs * scale) break;
        }
    }

    return bestMove;
}
