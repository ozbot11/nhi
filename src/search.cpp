#include "search.h"
#include "movegen.h"
#include "eval.h"
#include "nnue.h"
#include "tt.h"
#include "tune.h"
#include "zobrist.h"
#include "uci.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

static constexpr int MAX_PLY = 64;

#ifdef TUNE
namespace Tune {
#define X(name, value, lo, hi, step) int name = value;
SEARCH_PARAMS(X)
#undef X
}
#endif

// Feature switches. Each can be turned off at compile time (-DUSE_X=0) so SPRT
// can measure it alone.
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
#ifndef USE_CORR_HIST
#define USE_CORR_HIST 1        // correct the static eval by past errors
#endif
#ifndef USE_DRAW_RULES
#define USE_DRAW_RULES 1       // fifty-move rule and insufficient material
#endif
#ifndef USE_RAZORING
#define USE_RAZORING 1         // hopeless at low depth: only try captures
#endif

#ifndef USE_FAIL_SOFT
#define USE_FAIL_SOFT 1        // return the best score found, also outside the window
#endif
#ifndef USE_DOUBLE_EXT
#define USE_DOUBLE_EXT 1       // extend a very singular move by two plies
#endif

// Being tested: off until its SPRT passes
#ifndef USE_QS_TT
#define USE_QS_TT 0           // quiescence stores its results in the TT
#endif
#ifndef USE_TT_EVAL
#define USE_TT_EVAL 0         // the TT score, where it says more, replaces the static eval in pruning
#endif
#ifndef USE_PV_NO_CUT
#define USE_PV_NO_CUT 0       // no TT cutoffs at PV nodes
#endif
#ifndef USE_CUTNODE
#define USE_CUTNODE 0         // reduce more where a cutoff is expected
#endif
#ifndef USE_TTCAP_LMR
#define USE_TTCAP_LMR 0       // reduce quiet moves more when the TT move is a capture
#endif
#ifndef USE_LMR_ADJUST
#define USE_LMR_ADJUST 0      // full-depth re-search one ply deeper or shallower, by the reduced score
#endif
#ifndef USE_NMP_EVAL
#define USE_NMP_EVAL 0        // null move: reduce more, the further the eval is above beta
#endif
#ifndef USE_PROBCUT
#define USE_PROBCUT 0         // a good capture that beats beta by a margin at low depth is a cutoff
#endif
#ifndef USE_HIST_PRUNE
#define USE_HIST_PRUNE 0      // skip quiet moves with a very bad history at low depth
#endif
#ifndef USE_THREAT_HIST
#define USE_THREAT_HIST 0     // quiet history also by whether the two squares are attacked
#endif
#ifndef USE_PIECE_CORR
#define USE_PIECE_CORR 0      // correction history also by each side's pieces
#endif
#ifndef USE_NODE_TM
#define USE_NODE_TM 0         // stop earlier when most nodes went into the best move, later when few did
#endif

// History heuristic: quiet move scores by [piece][to], kept in
// (-HISTORY_MAX, HISTORY_MAX) by a "gravity" update: big values move less, so
// old information fades.
static constexpr int HISTORY_MAX = 16384;

static void updateHistory(int& h, int bonus) {
    h += bonus - h * std::abs(bonus) / HISTORY_MAX;
}

// Continuation history: quiet move scores by [earlier piece][earlier to]
// [piece][to], i.e. how well a move follows up the move one ply ago (the
// opponent's) or two plies ago (our own). Both use the same table.
using ContHist = int16_t[13][64];

// Which history table a quiet move uses, given the squares the opponent attacks:
// a move out of an attack or into one is judged apart from the others.
static constexpr int THREAT_SETS = USE_THREAT_HIST ? 4 : 1;
static int threatIndex(uint64_t threats, const Move& m) {
    if (!USE_THREAT_HIST) return 0;
    return (int)(threats >> m.from & 1) * 2 + (int)(threats >> m.to & 1);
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

// Correction history: how far search results were from the static eval in earlier
// positions with the same pawn structure, a running average in 1/256 centipawns.
static constexpr int CORR_SIZE  = 1 << 14;
static constexpr int CORR_GRAIN = 256;
static constexpr int CORR_MAX   = 64 * CORR_GRAIN;

static size_t pawnIndex(const Board& board) {
    uint64_t h = board.bb[WP] * 0x9E3779B97F4A7C15ULL ^ board.bb[BP] * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 32;
    return (h * 0xD6E8FEB86659FD93ULL) >> 50;   // top 14 bits
}

// The same for one side's king and pieces, without its pawns
static size_t pieceIndex(const Board& board, int colour) {
    const uint64_t* bb = &board.bb[colour == WHITE ? WN : BN];
    uint64_t h = bb[0] * 0x9E3779B97F4A7C15ULL ^ bb[1] * 0xC2B2AE3D27D4EB4FULL ^
                 bb[2] * 0x165667B19E3779F9ULL ^ bb[3] * 0xD6E8FEB86659FD93ULL ^
                 bb[4] * 0xFF51AFD7ED558CCDULL;
    h ^= h >> 32;
    return (h * 0xC4CEB9FE1A85EC53ULL) >> 50;
}

// Late move reductions by [depth][move number]
static int g_lmr[64][64];
static void initLmr() {
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m)
            g_lmr[d][m] = (int)(Tune::LmrBase / 100.0 +
                                std::log(d) * std::log(m) / (Tune::LmrDiv / 100.0));
}
static struct LmrInit { LmrInit() { initLmr(); } } g_lmrInit;

#ifdef TUNE
void tunePrintOptions() {
#define X(name, value, lo, hi, step) \
    std::cout << "option name " #name " type spin default " << value \
              << " min " << lo << " max " << hi << "\n";
    SEARCH_PARAMS(X)
#undef X
}

bool tuneSet(const std::string& option, int v) {
#define X(name, value, lo, hi, step) \
    if (option == #name) { Tune::name = std::max(lo, std::min(hi, v)); initLmr(); return true; }
    SEARCH_PARAMS(X)
#undef X
    return false;
}
#endif

// Repetition detection: the game up to and including the root. Only read during
// the search, so all threads share it.
static std::vector<uint64_t> g_gameHashes;
static size_t g_firstReversible = 0;  // index in g_gameHashes: older ones can't repeat

static int countGameRepetitions(uint64_t h) {
    int n = 0;
    for (size_t i = g_firstReversible; i < g_gameHashes.size(); ++i) n += g_gameHashes[i] == h;
    return n;
}

// Set by setGameMoves but not read by the search
static std::vector<std::pair<int,int>> g_gameMoveHistory;

void setGameMoves(const std::vector<std::pair<int,int>>& moves) {
    g_gameMoveHistory = moves;
}

// Time management
using Clock = std::chrono::steady_clock;
static Clock::time_point g_startTime;
static int               g_timeLimitMs = -1;
static std::atomic<bool> g_stop{false};   // the main thread is done: helpers stop

static std::atomic<uint64_t> g_searchNumber{UNNUMBERED_SEARCH};
static std::atomic<uint64_t> g_stopUpTo{0};
void setSearchNumber(uint64_t n) { g_searchNumber = n; }
void stopSearch(uint64_t n)      { g_stopUpTo = n; }
bool searchStopped() {
    return g_stopUpTo.load(std::memory_order_relaxed) >=
           g_searchNumber.load(std::memory_order_relaxed);
}

static bool isTimesUp() {
    if (g_timeLimitMs < 0) return false;
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now() - g_startTime).count();
    return elapsed >= g_timeLimitMs;
}

static bool g_silent = false;
void setSearchSilent(bool silent) { g_silent = silent; }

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

// Capture ordering by [attacker type][victim type]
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

// Everything one thread changes while it searches. Threads share only the
// transposition table (Lazy SMP): what one finds there, the others can use.
struct Worker {
    const int id;                        // 0 = main thread
    NnueStack* nnStack = nullptr;        // helpers only

    Move     killers[MAX_PLY][2];
    int      history[THREAT_SETS][13][64] = {};  // [threatIndex()][piece][to]
    Move     counter[13][64];            // quiet move that refuted [piece][to] last time
    ContHist contHist[13][64] = {};
    int      corrHist[2][CORR_SIZE] = {};  // [side to move][pawn structure]
    int      pieceCorr[2][2][USE_PIECE_CORR ? CORR_SIZE : 1] = {};  // [side to move][colour][its pieces]

    uint64_t searchStack[MAX_PLY * 2];   // positions along the current path, by ply
    // Static eval at each ply of the current path (-INF_SCORE when in check),
    // to tell whether the side to move is doing better than two plies ago.
    int      evalStack[MAX_PLY + 1];
    // Move made at each ply of the current path (EMPTY for a null move)
    struct { Piece piece; int to; } moveStack[MAX_PLY + 1];
    Move     excluded[MAX_PLY + 1];      // singular search: move left out at this ply
    int      doubleExt[MAX_PLY + 1];     // double extensions on the path to this ply
    int      rootDepth = 0;
    bool     timesUp   = false;

    // Principal variation found below each ply of the current path
    Move     pv[MAX_PLY + 1][MAX_PLY + 1];
    int      pvLen[MAX_PLY + 1] = {};
    uint64_t rootNodes[64][64];          // nodes below each root move [from][to], this search
    int      selDepth = 0;               // deepest ply reached in this iteration

    // Only this thread writes it; the main thread reads it for UCI info
    std::atomic<uint64_t> nodes{0};

    // Evaluations of recent positions, so that coming back to one is free
    struct EvalEntry { uint64_t key; int eval; };
    static constexpr size_t EVAL_CACHE = 1 << 14;
    std::vector<EvalEntry> evalCache = std::vector<EvalEntry>(EVAL_CACHE);

    int cachedEval(const Board& board) {
        EvalEntry& e = evalCache[(board.zobristHash >> 32) & (EVAL_CACHE - 1)];
        if (e.key != board.zobristHash) e = {board.zobristHash, evaluate(board)};
        return e.eval;
    }

    // Static eval for the search: the evaluation plus its learned correction
    int staticEvalOf(const Board& board) {
        const int e = cachedEval(board);
        if (!USE_CORR_HIST) return e;
        const Color us = board.sideToMove();
        int c = corrHist[us][pawnIndex(board)];
        if (USE_PIECE_CORR)
            c += (pieceCorr[us][WHITE][pieceIndex(board, WHITE)] +
                  pieceCorr[us][BLACK][pieceIndex(board, BLACK)]) / 2;
        return e + c / CORR_GRAIN;
    }
    void updateCorrection(const Board& board, int depth, int error) {
        const Color us = board.sideToMove();
        const int w = std::min(depth + 1, Tune::CorrWeight);
        error = std::max(-CORR_MAX, std::min(CORR_MAX, error * CORR_GRAIN));
        auto update = [&](int& c) { c = (c * (256 - w) + error * w) / 256; };
        update(corrHist[us][pawnIndex(board)]);
        if (USE_PIECE_CORR) {
            update(pieceCorr[us][WHITE][pieceIndex(board, WHITE)]);
            update(pieceCorr[us][BLACK][pieceIndex(board, BLACK)]);
        }
    }

    // Result: last finished iteration
    Move bestMove;
    int  bestScore      = -INF_SCORE;
    int  completedDepth = 0;

    explicit Worker(int id_) : id(id_) { if (id) nnStack = nnueNewStack(); }
    ~Worker() { if (nnStack) nnueFreeStack(nnStack); }
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    void clear();
    void run(Board& board, int maxDepth, int softLimitMs);

private:
    void countNode() {
        nodes.store(nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }
    // m is the new best move at this ply; the line below it follows
    void updatePV(int ply, const Move& m) {
        pv[ply][0] = m;
        const int n = std::min(pvLen[ply + 1], MAX_PLY);
        std::copy(pv[ply + 1], pv[ply + 1] + n, pv[ply] + 1);
        pvLen[ply] = n + 1;
    }
    std::string pvString(Board& board, int depth) const;
    bool shouldStop() const {
        if (id != 0) return g_stop.load(std::memory_order_relaxed);
        // Always finish depth 1, so that even an instant stop gives a real move
        return isTimesUp() || (completedDepth > 0 && searchStopped());
    }
    ContHist* contHistAt(int ply) {
        if (!USE_CONT_HIST || ply < 0 || moveStack[ply].piece == EMPTY) return nullptr;
        return &contHist[moveStack[ply].piece][moveStack[ply].to];
    }
    int  scoreMoveForOrdering(const Board& board, const Move& m, const Move& ttMove, int ply,
                              const Move& counterMove, const ContHist* c1, const ContHist* c2,
                              uint64_t threats) const;
    void scoreMoves(const MoveList& moves, int* scores,
                    const Board& board, const Move& ttMove, int ply,
                    const Move& counterMove = NULL_MOVE,
                    const ContHist* c1 = nullptr, const ContHist* c2 = nullptr,
                    uint64_t threats = 0) const;
    void orderMoves(MoveList& moves, const Board& board, const Move& ttMove, int ply) const;
    int  quiescence(Board& board, int alpha, int beta, int ply);
    int  alphaBetaSearch(Board& board, int depth, int alpha, int beta,
                         bool inNullMove, int ply, bool cutNode);
    int  searchRoot(Board& board, MoveList& moves, int depth,
                    int alpha, int beta, Move& best);
};

// Worker 0 runs on the caller's thread; the others get a thread per search and
// keep their history tables between searches.
static std::vector<std::unique_ptr<Worker>> makeWorkers(int n) {
    std::vector<std::unique_ptr<Worker>> v;
    for (int i = 0; i < n; ++i) v.push_back(std::make_unique<Worker>(i));
    return v;
}
static std::vector<std::unique_ptr<Worker>> g_workers = makeWorkers(1);

uint64_t lastSearchNodes() {
    uint64_t n = 0;
    for (const auto& w : g_workers) n += w->nodes.load(std::memory_order_relaxed);
    return n;
}

// Order: TT move, winning/equal captures (MVV-LVA), quiet promotions,
// killers, countermove, other quiets by history, losing captures.
int Worker::scoreMoveForOrdering(const Board& board, const Move& m,
                                 const Move& ttMove, int ply,
                                 const Move& counterMove,
                                 const ContHist* c1, const ContHist* c2,
                                 uint64_t threats) const {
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
        if (m == killers[ply][0]) return 80000;
        if (m == killers[ply][1]) return 79000;
    }
    if (m == counterMove) return 78000;

    Piece p = board.squares[m.from];
    if (p != EMPTY && p < 13) {
        return history[threatIndex(threats, m)][(int)p][(int)m.to] + contHistScore(c1, c2, p, m.to);
    }
    return 0;
}

// Score every move once; the search then picks the best remaining move each
// step (cheaper than a full sort when a cutoff comes early).
void Worker::scoreMoves(const MoveList& moves, int* scores,
                        const Board& board, const Move& ttMove, int ply,
                        const Move& counterMove,
                        const ContHist* c1, const ContHist* c2,
                        uint64_t threats) const {
    for (size_t i = 0; i < moves.size(); ++i)
        scores[i] = scoreMoveForOrdering(board, moves[i], ttMove, ply, counterMove, c1, c2, threats);
}

static void pickNext(MoveList& moves, int* scores, size_t i) {
    // Score and place in one number, so that this is a plain maximum, which the
    // compiler can vectorize. Of equal scores the first wins. Scores stay far
    // below 2^23, so nothing overflows.
    const int n = (int)moves.size();
    int top = INT_MIN;
    for (int j = (int)i; j < n; ++j) top = std::max(top, scores[j] * 256 + (255 - j));
    const size_t best = 255 - (top & 255);
    if (best != i) {
        std::swap(moves[i], moves[best]);
        std::swap(scores[i], scores[best]);
    }
}

void Worker::orderMoves(MoveList& moves, const Board& board,
                        const Move& ttMove, int ply) const {
    int scores[MoveList::MAX];
    scoreMoves(moves, scores, board, ttMove, ply);
    for (size_t i = 0; i < moves.size(); ++i) pickNext(moves, scores, i);
}

// Neither side can ever mate: bare kings, one minor piece in all, or only
// bishops that all stand on one colour.
static bool insufficientMaterial(const Board& b) {
    if (b.bb[WP] | b.bb[BP] | b.bb[WR] | b.bb[BR] | b.bb[WQ] | b.bb[BQ]) return false;
    const uint64_t knights = b.bb[WN] | b.bb[BN], bishops = b.bb[WB] | b.bb[BB];
    if (__builtin_popcountll(knights | bishops) <= 1) return true;
    constexpr uint64_t DARK = 0xAA55AA55AA55AA55ULL;
    return !knights && (!(bishops & DARK) || !(bishops & ~DARK));
}

// Captures and promotions only. In check it still stands pat: searching all
// evasions here tested at -9.5 Elo.
int Worker::quiescence(Board& board, int alpha, int beta, int ply) {
    countNode();
    if (ply > selDepth) selDepth = ply;
    if (USE_DRAW_RULES && insufficientMaterial(board)) return 0;

    // Any stored depth will do: it is at least as deep as this search
    TTEntry tte;
    Move bestMove = NULL_MOVE;
    const bool ttHit = TT::probe(board.zobristHash, tte);
    int ttScore = 0;
    if (ttHit) {
        const int s = ttScore = scoreFromTT(tte.score, ply);
        if (USE_QS_TT) bestMove = tte.bestMove;
        if (tte.flag == TT_EXACT ||
            (tte.flag == TT_LOWERBOUND && s >= beta) ||
            (tte.flag == TT_UPPERBOUND && s <= alpha))
            return s;
    }

    int standPat = staticEvalOf(board);
    if (USE_TT_EVAL && ttHit && std::abs(ttScore) < MATE_BOUND &&
        (tte.flag == TT_LOWERBOUND ? ttScore > standPat : ttScore < standPat))
        standPat = ttScore;
    if (standPat >= beta) return USE_FAIL_SOFT ? standPat : beta;
    if (standPat > alpha) alpha = standPat;
    int best = standPat;

    MoveList moves = generateMoves(board, true);  // captures + promotions
    // Without MVV-LVA ordering the quiescence tree explodes
    int scores[MoveList::MAX];
    scoreMoves(moves, scores, board, bestMove, -1);
    for (size_t i = 0; i < moves.size(); ++i) {
        pickNext(moves, scores, i);
        const Move m = moves[i];
        // A capture's score is negative when it loses material (SEE < 0)
        if (m.promotion == EMPTY && scores[i] < 0) continue;

        board.makeMove(m);
        TT::prefetch(board.zobristHash);
        int score = -quiescence(board, -beta, -alpha, ply + 1);
        board.undoMove();

        if (score >= beta) {
            if (USE_QS_TT) TT::store(board.zobristHash, 0, scoreToTT(score, ply), TT_LOWERBOUND, m);
            return USE_FAIL_SOFT ? score : beta;
        }
        if (score > alpha) { alpha = score; bestMove = m; }
        if (score > best)  best  = score;
    }
    // Only ever an upper bound: quiet moves were not searched
    if (USE_QS_TT) TT::store(board.zobristHash, 0, scoreToTT(best, ply), TT_UPPERBOUND, bestMove);
    return USE_FAIL_SOFT ? best : alpha;
}

// Principal variation search, fail-soft: a score outside the window is a bound on
// the true one, and as tight as the search could tell. cutNode: this node is expected
// to fail high, because it answers a move that was not expected to be the best.
int Worker::alphaBetaSearch(Board& board, int depth, int alpha, int beta,
                            bool inNullMove, int ply, bool cutNode) {
    countNode();
    pvLen[ply] = 0;

    if (ply >= MAX_PLY) return quiescence(board, alpha, beta, ply);

    // Check extension: every node in check, without a budget. MAX_PLY above is
    // what bounds the recursion.
    Color us = board.sideToMove();
    bool inCheck = isInCheck(board, us);
    if (inCheck) ++depth;

    if ((ply & 3) == 0 && shouldStop()) {
        timesUp = true;
        return 0;
    }

    // Draws by rule. Mate on the last of the fifty moves still counts.
    if (USE_DRAW_RULES) {
        if (insufficientMaterial(board)) return 0;
        if (board.halfMoveClock >= 100 && (!inCheck || !generateMoves(board).empty())) return 0;
    }

    if (depth <= 0) return quiescence(board, alpha, beta, ply);

    searchStack[ply]   = board.zobristHash;
    doubleExt[ply + 1] = doubleExt[ply];

    int origAlpha = alpha;
    const bool isPV = beta - alpha > 1;

    // Set while a singular search at this node asks "how good is the position
    // without the TT move?"; its result must not reach the TT.
    const Move excludedMove = excluded[ply];
    const bool singularSearch = !excludedMove.isNull();

    Move ttMove = NULL_MOVE;
    int  ttDepth = -1, ttScore = 0;
    uint8_t ttFlag = TT_UPPERBOUND;
    TTEntry tte;
    if (!singularSearch && TT::probe(board.zobristHash, tte)) {
        ttMove  = tte.bestMove;
        ttDepth = tte.depth;
        ttFlag  = tte.flag;
        ttScore = scoreFromTT(tte.score, ply);
        if (tte.depth >= depth && !(USE_PV_NO_CUT && isPV)) {
            int s = scoreFromTT(tte.score, ply);
            if (tte.flag == TT_EXACT)      return s;
            if (tte.flag == TT_LOWERBOUND) { if (s > alpha) alpha = s; }
            if (tte.flag == TT_UPPERBOUND) { if (s < beta)  beta  = s; }
            if (alpha >= beta) return s;
        }
    }

    // Internal iterative reduction. With no TT move, this node is probably not
    // important, and a shallower search fills the TT for next time.
    if (depth >= 4 && ttMove.isNull() && !singularSearch) --depth;

    const bool ttCapture = !ttMove.isNull() &&
                           (board.squares[ttMove.to] != EMPTY || ttMove.isEnPassant);

    const int staticEval = inCheck ? -INF_SCORE
                         : singularSearch ? evalStack[ply] : staticEvalOf(board);
    evalStack[ply] = staticEval;
    // "Improving": our static eval is better than at our previous move
    const bool improving = !inCheck && ply >= 2 && evalStack[ply - 2] != -INF_SCORE &&
                           staticEval > evalStack[ply - 2];

    // For pruning, a TT score is a better guess than the static eval, if it is
    // exact or a bound on the right side
    int eval = staticEval;
    if (USE_TT_EVAL && !inCheck && ttDepth >= 0 && std::abs(ttScore) < MATE_BOUND &&
        (ttFlag == TT_EXACT || (ttFlag == TT_LOWERBOUND ? ttScore > eval : ttScore < eval)))
        eval = ttScore;

    // Reverse futility pruning. Far enough above beta at low depth: assume the
    // opponent can't catch up.
    if (!isPV && !inCheck && !singularSearch && depth <= 8 && std::abs(beta) < MATE_BOUND &&
        eval - Tune::RfpMargin * (depth - improving) >= beta)
        return eval;

    // Razoring. Far below alpha at low depth: unless a capture helps, give up here.
    if (USE_RAZORING && !isPV && !inCheck && !singularSearch && depth <= 3 &&
        std::abs(alpha) < MATE_BOUND && eval + Tune::RazorMul * depth + Tune::RazorBase <= alpha) {
        const int q = quiescence(board, alpha, beta, ply);
        if (q <= alpha) return q;
    }

    // Null move pruning, only with a piece left besides pawns and the king
    // (zugzwang). Done before generating moves, which a cutoff here saves.
    if (!inNullMove && !singularSearch && !isPV && !inCheck && depth >= 3 && eval >= beta) {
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

            moveStack[ply] = {EMPTY, 0};
            int R = (Tune::NmpBase + Tune::NmpDepth * depth) / 1024;
            if (USE_NMP_EVAL) R += std::min((eval - beta) / 200, 3);
            int score = -alphaBetaSearch(board, depth - 1 - R, -beta, -beta + 1,
                                         true, ply + 1, !cutNode);

            board.whiteToMove  = !board.whiteToMove;
            board.zobristHash ^= Zobrist::sideKey;
            board.enPassantSquare = oldEP;
            if (oldEP >= 0)
                board.zobristHash ^= Zobrist::epKeys[fileOf(oldEP)];

            // A mate found after passing is not proven
            if (!timesUp && score >= beta)
                return USE_FAIL_SOFT && score < MATE_BOUND ? score : beta;
        }
    }

    // ProbCut. If a sound capture beats beta by a margin in a search four plies
    // shallower, the full search would very likely fail high too.
    const int probBeta = beta + 180;
    if (USE_PROBCUT && !isPV && !inCheck && !singularSearch && depth >= 5 &&
        std::abs(beta) < MATE_BOUND && !(ttDepth >= depth - 3 && ttScore < probBeta)) {
        MoveList captures = generateMoves(board, true);
        int capScores[MoveList::MAX];
        scoreMoves(captures, capScores, board, ttMove, -1);
        for (size_t i = 0; i < captures.size(); ++i) {
            pickNext(captures, capScores, i);
            const Move m = captures[i];
            if (!seeGE(board, m, probBeta - staticEval)) continue;
            moveStack[ply] = {board.squares[m.from], m.to};
            board.makeMove(m);
            TT::prefetch(board.zobristHash);
            int score = -quiescence(board, -probBeta, -probBeta + 1, ply + 1);
            if (score >= probBeta)
                score = -alphaBetaSearch(board, depth - 4, -probBeta, -probBeta + 1,
                                         false, ply + 1, !cutNode);
            board.undoMove();
            if (timesUp) return 0;
            if (score >= probBeta) {
                TT::store(board.zobristHash, depth - 3, scoreToTT(score, ply), TT_LOWERBOUND, m);
                return std::abs(score) < MATE_BOUND ? score - (probBeta - beta) : beta;
            }
        }
    }

    MoveList moves = generateMoves(board);
    if (moves.empty()) {
        return inCheck ? -MATE_SCORE + ply : 0;  // prefer shorter mates
    }

    // Countermove for the last move played (the piece now standing on its 'to').
    // Null moves are not in board.history, so after one it is our own last move.
    Move counterMove = NULL_MOVE;
    int prevPiece = EMPTY, prevTo = 0;
    if (!board.history.empty()) {
        prevTo    = board.history.back().move.to;
        prevPiece = board.squares[prevTo];
        if (prevPiece != EMPTY) counterMove = counter[prevPiece][prevTo];
    }
    ContHist* const cont1 = contHistAt(ply - 1);
    ContHist* const cont2 = contHistAt(ply - 2);
    int scores[MoveList::MAX];
    uint64_t attacks[2] = {};
    if (USE_THREAT_HIST) attackMaps(board, attacks);
    const uint64_t threats = attacks[opponent(us)];
    scoreMoves(moves, scores, board, ttMove, ply, counterMove, cont1, cont2, threats);
    Move  quietsTried[64];
    Piece quietPieces[64];
    int   nQuiets = 0;

    Move bestMove = NULL_MOVE;
    int  bestScore = -INF_SCORE;
    int moveIdx = 0;

    for (size_t mi = 0; mi < moves.size(); ++mi) {
        pickNext(moves, scores, mi);
        const Move m = moves[mi];
        if (singularSearch && m == excludedMove) continue;
        bool isQuiet = (board.squares[m.to] == EMPTY && !m.isEnPassant
                        && m.promotion == EMPTY);
        Piece movingPiece = board.squares[m.from];

        // Quiet move pruning at shallow depth (non-PV, not in check)
        if (!isPV && !inCheck && isQuiet && moveIdx > 0 && alpha > -MATE_BOUND) {
            // Late move pruning: enough quiet moves tried already
            if (depth <= 6 &&
                moveIdx >= (Tune::LmpBase + Tune::LmpMul * depth * depth) / (100 * (2 - improving))) continue;
            // History pruning: such moves have kept failing
            if (USE_HIST_PRUNE && depth <= 4 &&
                history[threatIndex(threats, m)][(int)movingPiece][(int)m.to] +
                    contHistScore(cont1, cont2, movingPiece, m.to) < -4000 * depth) continue;
            // Futility pruning: even a good quiet move won't reach alpha
            const int futility = eval + Tune::FutBase + Tune::FutMul * depth;
            if (depth <= 6 && futility <= alpha) {
                bestScore = std::max(bestScore, futility);
                continue;
            }
        }
        // SEE pruning: moves that lose too much material at shallow depth
        if (!isPV && !inCheck && moveIdx > 0 && alpha > -MATE_BOUND && depth <= 8 &&
            !seeGE(board, m, -(isQuiet ? Tune::SeeQuiet : Tune::SeeCapture) * depth))
            continue;

        // Singular extension. If every other move fails low against a bound a
        // bit under the TT score, search the TT move deeper.
        int extension = 0;
        if (USE_SINGULAR && !singularSearch && m == ttMove && depth >= 8 &&
            ttDepth >= depth - 3 && ttFlag != TT_UPPERBOUND &&
            std::abs(ttScore) < MATE_BOUND && ply < 2 * rootDepth) {
            const int sBeta = ttScore - Tune::SingMargin * depth / 16;
            excluded[ply] = m;
            // The callee adds the check extension again, so take it off here
            const int s = alphaBetaSearch(board, (depth - 1) / 2 - inCheck, sBeta - 1, sBeta,
                                          inNullMove, ply, cutNode);
            excluded[ply] = NULL_MOVE;
            pvLen[ply] = 0;
            if (timesUp) return 0;
            if (s < sBeta) {
                extension = 1;
                // Far below (needs USE_FAIL_SOFT to show): one ply more, a limited
                // number of times per path
                if (USE_DOUBLE_EXT && !isPV && s < sBeta - Tune::DoubleMargin && doubleExt[ply] < 6)
                    extension = 2;
            }
            else if (sBeta >= beta)   return USE_FAIL_SOFT ? sBeta : beta;     // multi-cut: another move also beats beta
            else if (ttScore >= beta) extension = -1;  // not singular, likely cutoff anyway
        }
        const int newDepth = depth - 1 + extension;
        doubleExt[ply + 1] = doubleExt[ply] + (extension == 2);

        moveStack[ply] = {movingPiece, m.to};
        board.makeMove(m);
        TT::prefetch(board.zobristHash);

        // A position already seen in the game or on the search path counts as a
        // repetition, scored a little below a draw for the side repeating.
        int score;
        {
            uint64_t h = board.zobristHash;
            int reps = countGameRepetitions(h);
            for (int p = ply - 1; p >= 0; p -= 2) if (searchStack[p] == h) ++reps;
            if (reps >= 1) {
                score = -10;
                board.undoMove();
                if (score >= beta) return USE_FAIL_SOFT ? score : beta;
                if (score > bestScore) bestScore = score;
                if (score > alpha) {
                    alpha = score;
                    bestMove = m;
                    pvLen[ply + 1] = 0;
                    if (isPV) updatePV(ply, m);
                }
                ++moveIdx;
                continue;
            }
        }

        // inNullMove only stops two null moves in a row, so children get false.
        if (moveIdx == 0) {
            score = -alphaBetaSearch(board, newDepth, -beta, -alpha,
                                     false, ply + 1, !isPV && !cutNode);
        } else {
            // Late move reductions: quiet moves late in the order get a
            // shallower search, less so at PV nodes, for killers, moves with
            // good history and moves that give check.
            int reduction = 0;
            if (!inCheck && isQuiet && depth >= 3 && moveIdx >= 2) {
                reduction = g_lmr[std::min(depth, 63)][std::min(moveIdx, 63)];
                if (isPV) --reduction;
                if (!improving) ++reduction;
                if (USE_CUTNODE && cutNode) ++reduction;
                if (USE_TTCAP_LMR && ttCapture) ++reduction;
                if (m == killers[ply][0] || m == killers[ply][1]) --reduction;
                if (isInCheck(board, board.sideToMove())) --reduction;
                int hist = history[threatIndex(threats, m)][(int)movingPiece][(int)m.to];
                if (USE_CONT_HIST_LMR) hist += contHistScore(cont1, cont2, movingPiece, m.to);
                reduction -= hist / Tune::LmrHist;
                reduction = std::max(0, std::min(reduction, depth - 2));
            }

            score = -alphaBetaSearch(board, newDepth - reduction, -alpha - 1, -alpha,
                                     false, ply + 1, reduction > 0 || !cutNode);

            if (!timesUp && score > alpha && reduction > 0) {
                int d = newDepth;
                if (USE_LMR_ADJUST && std::abs(score) < MATE_BOUND) {
                    if (score > bestScore + 40 + 2 * newDepth) ++d;
                    else if (score < bestScore + newDepth)     --d;
                }
                if (d > newDepth - reduction)
                    score = -alphaBetaSearch(board, d, -alpha - 1, -alpha,
                                             false, ply + 1, !cutNode);
            }

            if (!timesUp && score > alpha && score < beta) {
                score = -alphaBetaSearch(board, newDepth, -beta, -alpha,
                                         false, ply + 1, false);
            }
        }

        board.undoMove();

        if (timesUp) return 0;

        if (score >= beta) {
            const int result = USE_FAIL_SOFT ? score : beta;
            if (!singularSearch) {
                TT::store(board.zobristHash, depth, scoreToTT(result, ply), TT_LOWERBOUND, m);
                if (USE_CORR_HIST && !inCheck && isQuiet && beta > staticEval && result < MATE_BOUND)
                    updateCorrection(board, depth, result - staticEval);
            }
            if (isQuiet && ply < MAX_PLY) {
                if (!(m == killers[ply][0])) {
                    killers[ply][1] = killers[ply][0];
                    killers[ply][0] = m;
                }
                // Reward the cutoff move, penalise the quiets tried before it
                const int bonus = std::min(Tune::HistBonusMax, Tune::HistBonusMul * depth);
                updateHistory(history[threatIndex(threats, m)][(int)movingPiece][(int)m.to], bonus);
                updateContHist(cont1, movingPiece, m.to, bonus);
                updateContHist(cont2, movingPiece, m.to, bonus);
                for (int q = 0; q < nQuiets; ++q) {
                    const int qp = quietPieces[q], qt = quietsTried[q].to;
                    updateHistory(history[threatIndex(threats, quietsTried[q])][qp][qt], -bonus);
                    updateContHist(cont1, qp, qt, -bonus);
                    updateContHist(cont2, qp, qt, -bonus);
                }
                if (prevPiece != EMPTY) counter[prevPiece][prevTo] = m;
            }
            return result;
        }
        if (isQuiet && nQuiets < 64) {
            quietsTried[nQuiets]   = m;
            quietPieces[nQuiets++] = movingPiece;
        }
        if (score > bestScore) bestScore = score;
        if (score > alpha) {
            alpha    = score;
            bestMove = m;
            if (isPV) updatePV(ply, m);
        }
        ++moveIdx;
    }

    // Alpha may also come from the TT, as a proven lower bound. No move searched
    // at all is only possible in a singular search.
    if (!USE_FAIL_SOFT || alpha > origAlpha || bestScore == -INF_SCORE) bestScore = alpha;
    if (singularSearch) return bestScore;

    uint8_t flag = (alpha > origAlpha) ? TT_EXACT : TT_UPPERBOUND;
    // The result says how wrong the static eval was, unless it is only a bound on
    // the wrong side or came from a capture the eval can't foresee.
    if (USE_CORR_HIST && !inCheck && std::abs(bestScore) < MATE_BOUND &&
        (flag == TT_EXACT ? board.squares[bestMove.to] == EMPTY : bestScore < staticEval))
        updateCorrection(board, depth, bestScore - staticEval);
    if (USE_TT_KEEP_MOVE && bestMove.isNull()) bestMove = ttMove;
    TT::store(board.zobristHash, depth, scoreToTT(bestScore, ply), flag, bestMove);
    return bestScore;
}

void Worker::clear() {
    for (int i = 0; i < MAX_PLY; ++i) {
        killers[i][0] = NULL_MOVE;
        killers[i][1] = NULL_MOVE;
    }
    for (int p = 0; p < 13; ++p)
        for (int sq = 0; sq < 64; ++sq) {
            for (int t = 0; t < THREAT_SETS; ++t) history[t][p][sq] = 0;
            counter[p][sq] = NULL_MOVE;
        }
    std::memset(contHist, 0, sizeof contHist);
    std::memset(corrHist, 0, sizeof corrHist);
    std::memset(pieceCorr, 0, sizeof pieceCorr);
}

void clearSearchState() {
    TT::clear();
    for (auto& w : g_workers) w->clear();
}

void setSearchThreads(int n) { g_workers = makeWorkers(std::max(1, n)); }

// Searches every root move inside (alpha, beta). Returns the best score
// (fail-soft) and sets best to the best move if one beat alpha.
int Worker::searchRoot(Board& board, MoveList& moves, int depth,
                       int alpha, int beta, Move& best) {
    int bestScore = -INF_SCORE;
    for (size_t idx = 0; idx < moves.size(); ++idx) {
        const Move m = moves[idx];
        moveStack[0] = {board.squares[m.from], m.to};
        board.makeMove(m);
        TT::prefetch(board.zobristHash);

        const uint64_t nodesBefore = nodes.load(std::memory_order_relaxed);
        // Entering a position seen before in the game: score as a slight loss
        int score;
        if (countGameRepetitions(board.zobristHash) > 0) {
            score = -10;
            pvLen[1] = 0;
        } else if (idx == 0) {
            score = -alphaBetaSearch(board, depth - 1, -beta, -alpha, false, 1, false);
        } else {
            score = -alphaBetaSearch(board, depth - 1, -alpha - 1, -alpha, false, 1, true);
            if (!timesUp && score > alpha && score < beta)
                score = -alphaBetaSearch(board, depth - 1, -beta, -alpha, false, 1, false);
        }
        board.undoMove();
        rootNodes[m.from][m.to] += nodes.load(std::memory_order_relaxed) - nodesBefore;
        if (timesUp) return bestScore;

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                alpha = score;
                best  = m;
                updatePV(0, m);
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

// The expected line of play, for UCI. A PV cut short by an exact TT score is
// continued from the TT, up to `depth` moves and stopping at a repetition.
std::string Worker::pvString(Board& board, int depth) const {
    MoveList line;
    if (pvLen[0] > 0 && pv[0][0] == bestMove)
        for (int i = 0; i < pvLen[0]; ++i) line.push_back(pv[0][i]);
    else
        line.push_back(bestMove);

    std::string out;
    size_t made = 0;
    std::vector<uint64_t> seen = {board.zobristHash};
    for (size_t i = 0; i < line.size(); ++i) {
        const Move m = line[i];
        MoveList legal = generateMoves(board);
        if (std::find(legal.begin(), legal.end(), m) == legal.end()) break;
        out += (made ? " " : "") + moveToString(m);
        board.makeMove(m);
        ++made;
        if (std::find(seen.begin(), seen.end(), board.zobristHash) != seen.end() ||
            countGameRepetitions(board.zobristHash) > 0) break;
        seen.push_back(board.zobristHash);
        TTEntry tte;
        if (i + 1 == line.size() && (int)line.size() < depth &&
            TT::probe(board.zobristHash, tte) && tte.flag == TT_EXACT && !tte.bestMove.isNull())
            line.push_back(tte.bestMove);
    }
    while (made-- > 0) board.undoMove();
    return out;
}

// Helper threads skip some depths, each in its own pattern, so that the threads
// spread over different depths instead of repeating the same work.
static bool skipDepth(int id, int depth) {
    static const int SIZE[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static const int PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
    if (id == 0) return false;
    const int i = (id - 1) % 20;
    return ((depth + PHASE[i]) / SIZE[i]) % 2 != 0;
}

void Worker::run(Board& board, int maxDepth, int softLimitMs) {
    timesUp        = false;
    std::fill(evalCache.begin(), evalCache.end(), EvalEntry{0, 0});  // the network may have changed
    bestMove       = NULL_MOVE;
    bestScore      = -INF_SCORE;
    completedDepth = 0;
    for (int i = 0; i <= MAX_PLY; ++i) {
        doubleExt[i] = 0;
        evalStack[i] = -INF_SCORE;
        excluded[i]  = NULL_MOVE;
    }

    for (int i = 0; i < MAX_PLY; ++i) {
        killers[i][0] = NULL_MOVE;
        killers[i][1] = NULL_MOVE;
    }
    // Quiet history carries over from the last move at half weight, continuation
    // history and countermoves in full; ucinewgame clears them.
    for (int p = 0; p < 13; ++p)
        for (int sq = 0; sq < 64; ++sq)
            for (int t = 0; t < THREAT_SETS; ++t) history[t][p][sq] /= 2;

    std::memset(rootNodes, 0, sizeof rootNodes);

    Move prevBest = NULL_MOVE;
    int  prevScore = 0;
    int  stableIters = 0;  // iterations the best move has stayed the same

    MoveList moves = generateMoves(board);
    if (moves.empty()) return;
    bestMove = moves[0];

    for (int depth = 1; depth <= maxDepth; ++depth) {
        if (skipDepth(id, depth)) continue;
        rootDepth = depth;
        selDepth  = 0;
        orderMoves(moves, board, prevBest, 0);

        // Aspiration window around the previous iteration's score; widen on
        // a fail low / fail high and search again.
        int delta = Tune::AspDelta;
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
            if (timesUp) {
                // A fail-high move from the unfinished pass is still better.
                if (!passBest.isNull() && score >= beta) bestMove = passBest;
                return;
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
        bestScore = score;
        completedDepth = depth;

        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - g_startTime).count();
        if (id == 0 && !g_silent) {
            const uint64_t total = lastSearchNodes();
            std::ostringstream out;
            out << "info depth " << depth << " seldepth " << std::max(depth, selDepth) << " score ";
            if (score >= MATE_BOUND)
                out << "mate " << (MATE_SCORE - score + 1) / 2;
            else if (score <= -MATE_BOUND)
                out << "mate " << -(MATE_SCORE + score) / 2;
            else
                out << "cp " << score;
            out << " nodes " << total << " time " << ms
                << " nps " << (ms > 0 ? total * 1000 / ms : total)
                << " hashfull " << TT::hashfull() << " pv " << pvString(board, depth) << "\n";
            // One write per line: the input thread may print too
            std::cout << out.str() << std::flush;
        }

        // A forced mate was found; searching deeper won't change the move.
        if (score >= MATE_BOUND || score <= -MATE_BOUND) break;

        if (shouldStop()) break;

        // Soft limit: a stable best move needs less time, a changing one more
        if (id == 0 && softLimitMs >= 0) {
            double scale = stableIters >= 4 ? 0.6 : stableIters >= 2 ? 0.85
                         : stableIters == 0 ? 1.4 : 1.0;
            if (USE_NODE_TM && depth >= 6) {
                const double share = (double)rootNodes[bestMove.from][bestMove.to] /
                                     std::max<uint64_t>(1, nodes.load(std::memory_order_relaxed));
                scale *= std::max(0.6, 1.4 * (1.5 - share));
            }
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - g_startTime).count();
            if (elapsed >= softLimitMs * scale) break;
        }
    }
}

Move iterativeDeepening(Board& board, int maxDepth, int timeLimitMs, int softLimitMs) {
    g_startTime   = Clock::now();
    g_timeLimitMs = timeLimitMs;
    g_stop        = false;
    TT::newSearch();

    g_gameHashes.clear();
    for (const auto& u : board.history)
        g_gameHashes.push_back(u.zobristHash);
    g_gameHashes.push_back(board.zobristHash);
    // A capture or pawn move can't be undone, so only positions since then matter
    const size_t reversible = (size_t)std::max(0, board.halfMoveClock) + 1;
    g_firstReversible = g_gameHashes.size() > reversible ? g_gameHashes.size() - reversible : 0;

    for (auto& w : g_workers) w->nodes = 0;

    // Copy the board for every helper before the main thread starts to change it
    std::vector<Board> boards(g_workers.size() - 1, board);
    std::vector<std::thread> threads;
    for (size_t i = 1; i < g_workers.size(); ++i)
        threads.emplace_back([w = g_workers[i].get(), &b = boards[i - 1], maxDepth] {
            nnueUseStack(w->nnStack);
            nnueResetAccumulators();
            w->run(b, maxDepth, -1);
        });

    g_workers[0]->run(board, maxDepth, softLimitMs);
    g_stop = true;
    for (auto& t : threads) t.join();

    // Take a helper's move if it searched at least as deep and scored better,
    // or deeper and no worse.
    const Worker* best = g_workers[0].get();
    for (const auto& w : g_workers)
        if ((w->completedDepth >  best->completedDepth && w->bestScore >= best->bestScore) ||
            (w->completedDepth >= best->completedDepth && w->bestScore >  best->bestScore))
            best = w.get();
    return best->bestMove;
}
