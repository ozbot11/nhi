#include "tt.h"
#include <atomic>
#include <memory>
#include <new>

namespace {

struct Slot {
    std::atomic<uint64_t> check;  // key ^ data
    std::atomic<uint64_t> data;
};
static_assert(sizeof(Slot) == 16, "TT slot should be 16 bytes");

// 1M entries of 16 bytes = 16 MB. Always a power of two.
size_t g_size = size_t(1) << 20;
std::unique_ptr<Slot[]> g_table(new Slot[g_size]());

// Data word: score + 2^20 (21 bits), depth (8), flag (2), from (6), to (6),
// promotion (4), castling (1), en passant (1).
constexpr int SCORE_BIAS = 1 << 20;

uint64_t pack(int depth, int score, uint8_t flag, const Move& m) {
    return (uint64_t)(score + SCORE_BIAS)
         | (uint64_t)(depth & 0xFF)  << 21
         | (uint64_t)flag            << 29
         | (uint64_t)m.from          << 31
         | (uint64_t)m.to            << 37
         | (uint64_t)m.promotion     << 43
         | (uint64_t)m.isCastling    << 47
         | (uint64_t)m.isEnPassant   << 48;
}

int depthOf(uint64_t d) { return (int)(d >> 21 & 0xFF); }

}  // namespace

namespace TT {
    bool probe(uint64_t key, TTEntry& out) {
        const Slot& s = g_table[key & (g_size - 1)];
        const uint64_t d = s.data.load(std::memory_order_relaxed);
        if ((s.check.load(std::memory_order_relaxed) ^ d) != key) return false;
        out.score = (int)(d & 0x1FFFFF) - SCORE_BIAS;
        out.depth = depthOf(d);
        out.flag  = (uint8_t)(d >> 29 & 3);
        out.bestMove.from        = (int)(d >> 31 & 63);
        out.bestMove.to          = (int)(d >> 37 & 63);
        out.bestMove.promotion   = (Piece)(d >> 43 & 15);
        out.bestMove.isCastling  = d >> 47 & 1;
        out.bestMove.isEnPassant = d >> 48 & 1;
        return true;
    }

    void store(uint64_t key, int depth, int score, uint8_t flag, const Move& best) {
        Slot& s = g_table[key & (g_size - 1)];
        const uint64_t old = s.data.load(std::memory_order_relaxed);
        const bool same = (s.check.load(std::memory_order_relaxed) ^ old) == key;
        if (!same || depth >= depthOf(old) || flag == TT_EXACT) {
            const uint64_t d = pack(depth, score, flag, best);
            s.data.store(d, std::memory_order_relaxed);
            s.check.store(key ^ d, std::memory_order_relaxed);
        }
    }

    void prefetch(uint64_t key) { __builtin_prefetch(&g_table[key & (g_size - 1)]); }

    int hashfull() {
        int n = 0;
        for (size_t i = 0; i < 1000; ++i) n += g_table[i].data.load(std::memory_order_relaxed) != 0;
        return n;
    }

    void clear() {
        for (size_t i = 0; i < g_size; ++i) {
            g_table[i].data.store(0, std::memory_order_relaxed);
            g_table[i].check.store(0, std::memory_order_relaxed);
        }
    }

    bool resize(size_t mb) {
        size_t n = 1024;
        while (n * 2 * sizeof(Slot) <= mb * 1024 * 1024) n *= 2;
        if (n == g_size) { clear(); return true; }
        Slot* p = new (std::nothrow) Slot[n]();
        if (!p) return false;
        g_table.reset(p);
        g_size = n;
        return true;
    }
}
