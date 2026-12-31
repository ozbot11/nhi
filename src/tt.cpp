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

// A position may be in any slot of its cluster: one cache line, or a single slot.
constexpr size_t WAYS = USE_TT_CLUSTER ? 4 : 1;
struct alignas(WAYS * sizeof(Slot)) Cluster { Slot slot[WAYS]; };

// 1M entries of 16 bytes = 16 MB. Both sizes are always a power of two.
size_t g_size = size_t(1) << 20;
std::unique_ptr<Cluster[]> g_table(new Cluster[g_size / WAYS]());
unsigned g_search = 0;   // search number, 0 to 31

Slot* cluster(uint64_t key) { return g_table[key & (g_size / WAYS - 1)].slot; }
Slot& slotAt(size_t i)      { return g_table[i / WAYS].slot[i % WAYS]; }

// Data word: score + 2^20 (21 bits), depth (8), flag (2), from (6), to (6),
// promotion (4), castling (1), en passant (1), search number (5).
constexpr int SCORE_BIAS = 1 << 20;

uint64_t pack(int depth, int score, uint8_t flag, const Move& m) {
    return (uint64_t)(score + SCORE_BIAS)
         | (uint64_t)(depth & 0xFF)  << 21
         | (uint64_t)flag            << 29
         | (uint64_t)m.from          << 31
         | (uint64_t)m.to            << 37
         | (uint64_t)m.promotion     << 43
         | (uint64_t)m.isCastling    << 47
         | (uint64_t)m.isEnPassant   << 48
         | (uint64_t)g_search        << 49;
}

int depthOf(uint64_t d) { return (int)(d >> 21 & 0xFF); }

// Searches since the entry was written
int ageOf(uint64_t d) { return (int)(g_search - (unsigned)(d >> 49 & 31)) & 31; }

}  // namespace

namespace TT {
    bool probe(uint64_t key, TTEntry& out) {
        const Slot* c = cluster(key);
        uint64_t d = 0;
        size_t i = 0;
        for (; i < WAYS; ++i) {
            d = c[i].data.load(std::memory_order_relaxed);
            if ((c[i].check.load(std::memory_order_relaxed) ^ d) == key) break;
        }
        if (i == WAYS) return false;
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
        // This position's own slot, or else the one least worth keeping: empty,
        // shallow or from an old search
        Slot* c = cluster(key);
        Slot* s = nullptr;
        uint64_t old = 0;
        bool same = false;
        int worst = 0;
        for (size_t i = 0; i < WAYS && !same; ++i) {
            const uint64_t d = c[i].data.load(std::memory_order_relaxed);
            same = (c[i].check.load(std::memory_order_relaxed) ^ d) == key;
            const int worth = d ? depthOf(d) - 4 * ageOf(d) : -1000;
            if (same || !s || worth < worst) { s = &c[i]; old = d; worst = worth; }
        }
        if (!same || depth >= depthOf(old) || (flag == TT_EXACT && depth > 0) ||
            (USE_TT_CLUSTER && ageOf(old) > 0 && depth >= depthOf(old) - 3)) {
            const uint64_t d = pack(depth, score, flag, best);
            s->data.store(d, std::memory_order_relaxed);
            s->check.store(key ^ d, std::memory_order_relaxed);
        }
    }

    void newSearch() { g_search = (g_search + 1) & 31; }

    void prefetch(uint64_t key) { __builtin_prefetch(cluster(key)); }

    int hashfull() {
        int n = 0;
        for (size_t i = 0; i < 1000; ++i) n += slotAt(i).data.load(std::memory_order_relaxed) != 0;
        return n;
    }

    void clear() {
        for (size_t i = 0; i < g_size; ++i) {
            slotAt(i).data.store(0, std::memory_order_relaxed);
            slotAt(i).check.store(0, std::memory_order_relaxed);
        }
    }

    bool resize(size_t mb) {
        size_t n = 1024;
        while (n * 2 * sizeof(Slot) <= mb * 1024 * 1024) n *= 2;
        if (n == g_size) { clear(); return true; }
        Cluster* p = new (std::nothrow) Cluster[n / WAYS]();
        if (!p) return false;
        g_table.reset(p);
        g_size = n;
        return true;
    }
}
