#include "nnue.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

// ── Network (format version 2) ────────────────────────────────────────────────
// Perspective network:
//   features: 768 per perspective (piece type × own/their × square, with the
//             board flipped vertically for Black's perspective)
//   L1:  768 → H, the same weights for both perspectives (the "accumulator")
//   in:  [acc(side to move), acc(other side)]  → clamp to [0,1]   (2H values)
//   L2:  2H → 32, clamp to [0,1]
//   out: 32 → 1, centipawns from the side to move's point of view
//
// The accumulator is updated incrementally: a move changes only the 2 to 4
// features of the pieces it moves, so we add/subtract those weight rows
// instead of summing all ~32 pieces again.
static constexpr int INPUT_SIZE = 768;
static constexpr int H          = 256;
static constexpr int L2_SIZE    = 32;
static constexpr int NET_VERSION = 2;

alignas(64) static float g_W1[INPUT_SIZE][H];
alignas(64) static float g_B1[H];
alignas(64) static float g_W2[2 * H][L2_SIZE];
alignas(64) static float g_B2[L2_SIZE];
alignas(64) static float g_W3[L2_SIZE];
static float g_B3;

static bool g_loaded  = false;
static bool g_enabled = true;

// ── Feature index ─────────────────────────────────────────────────────────────
// idx = type*128 + (piece is the perspective's own ? 0 : 1)*64 + square',
// where square' = square for White's perspective, square^56 (rank flipped)
// for Black's. Must match fen_to_features() in train/train.py.
static inline int featureIndex(int persp, Piece p, int sq) {
    int type = (p <= WK) ? p - WP : p - BP;
    int rel  = (pieceColor(p) == persp) ? 0 : 1;
    int s    = (persp == WHITE) ? sq : (sq ^ 56);
    return type * 128 + rel * 64 + s;
}

// ── Accumulator stack ─────────────────────────────────────────────────────────
// g_acc[i] holds the accumulator for the position after i moves of the board's
// history (board.history.size() == i). Entries are filled lazily when that
// position is evaluated, and invalidated whenever a new move is made at i.
struct Accumulator {
    alignas(64) float v[2][H];   // [perspective WHITE/BLACK][neuron]
    bool ok = false;
};
static std::vector<Accumulator> g_acc(1024);

static void ensureSize(size_t i) {
    if (i >= g_acc.size()) g_acc.resize(std::max(i + 1, g_acc.size() * 2));
}

void nnueResetAccumulators() {
    for (auto& a : g_acc) a.ok = false;
}

void nnueOnMakeMove(size_t newIndex) {
    ensureSize(newIndex);
    g_acc[newIndex].ok = false;
}

static void refresh(const Board& board, Accumulator& a) {
    for (int c = 0; c < 2; ++c) {
        std::memcpy(a.v[c], g_B1, sizeof(g_B1));
        for (int sq = 0; sq < 64; ++sq) {
            Piece p = board.squares[sq];
            if (p == EMPTY) continue;
            const float* w = g_W1[featureIndex(c, p, sq)];
            for (int j = 0; j < H; ++j) a.v[c][j] += w[j];
        }
    }
    a.ok = true;
}

static void applyDelta(const Accumulator& from, Accumulator& to, const UndoInfo& u) {
    for (int c = 0; c < 2; ++c) {
        float* dst = to.v[c];
        std::memcpy(dst, from.v[c], sizeof(float) * H);
        for (int k = 0; k < u.nnRemoved; ++k) {
            const float* w = g_W1[featureIndex(c, (Piece)u.nnRemPiece[k], u.nnRemSq[k])];
            for (int j = 0; j < H; ++j) dst[j] -= w[j];
        }
        for (int k = 0; k < u.nnAdded; ++k) {
            const float* w = g_W1[featureIndex(c, (Piece)u.nnAddPiece[k], u.nnAddSq[k])];
            for (int j = 0; j < H; ++j) dst[j] += w[j];
        }
    }
    to.ok = true;
}

// Make g_acc[board.history.size()] valid, reusing the nearest valid ancestor.
static const Accumulator& currentAccumulator(const Board& board) {
    const size_t i = board.history.size();
    ensureSize(i);
    if (g_acc[i].ok) return g_acc[i];

    // Walk back to a computed ancestor; past ~16 plies a refresh is cheaper.
    size_t j = i;
    while (j > 0 && !g_acc[j].ok && i - j < 16) --j;
    if (!g_acc[j].ok) {
        refresh(board, g_acc[i]);
        return g_acc[i];
    }
    for (size_t k = j + 1; k <= i; ++k)
        applyDelta(g_acc[k - 1], g_acc[k], board.history[k - 1]);
    return g_acc[i];
}

// ── File loading ──────────────────────────────────────────────────────────────
bool nnueLoad(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;

    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, "NNUE", 4) != 0) return false;

    uint32_t version = 0, hidden = 0;
    if (!f.read(reinterpret_cast<char*>(&version), 4)) return false;
    if (version != NET_VERSION) return false;   // v1 nets must be retrained
    if (!f.read(reinterpret_cast<char*>(&hidden), 4) || hidden != H) return false;

    if (!f.read(reinterpret_cast<char*>(g_W1), sizeof(g_W1))) return false;
    if (!f.read(reinterpret_cast<char*>(g_B1), sizeof(g_B1))) return false;
    if (!f.read(reinterpret_cast<char*>(g_W2), sizeof(g_W2))) return false;
    if (!f.read(reinterpret_cast<char*>(g_B2), sizeof(g_B2))) return false;
    if (!f.read(reinterpret_cast<char*>(g_W3), sizeof(g_W3))) return false;
    if (!f.read(reinterpret_cast<char*>(&g_B3), sizeof(g_B3))) return false;

    g_loaded = true;
    nnueResetAccumulators();
    return true;
}

bool nnueLoaded() { return g_loaded && g_enabled; }
void nnueSetEnabled(bool on) { g_enabled = on; }

// ── Forward pass ──────────────────────────────────────────────────────────────
int nnueEvaluate(const Board& board) {
    const Accumulator& a = currentAccumulator(board);
    const int stm = board.whiteToMove ? WHITE : BLACK;

    alignas(64) float in[2 * H];
    for (int j = 0; j < H; ++j) {
        in[j]     = std::min(std::max(a.v[stm][j],     0.0f), 1.0f);
        in[H + j] = std::min(std::max(a.v[stm ^ 1][j], 0.0f), 1.0f);
    }

    alignas(64) float h2[L2_SIZE];
    std::memcpy(h2, g_B2, sizeof(g_B2));
    for (int i = 0; i < 2 * H; ++i) {
        const float x = in[i];
        if (x == 0.0f) continue;
        const float* w = g_W2[i];
        for (int j = 0; j < L2_SIZE; ++j) h2[j] += x * w[j];
    }

    float out = g_B3;
    for (int j = 0; j < L2_SIZE; ++j)
        out += std::min(std::max(h2[j], 0.0f), 1.0f) * g_W3[j];

    // Keep network scores well away from mate scores
    int score = static_cast<int>(out);
    return std::max(-20000, std::min(20000, score));
}
