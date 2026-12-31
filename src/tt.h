#pragma once
#include "types.h"
#include <cstddef>
#include <cstdint>

static constexpr uint8_t TT_EXACT      = 0;
static constexpr uint8_t TT_LOWERBOUND = 1;
static constexpr uint8_t TT_UPPERBOUND = 2;

struct TTEntry {
    int     score;     // mate scores are relative to this node (see scoreToTT)
    Move    bestMove;  // best / refutation move (may be NULL_MOVE)
    int     depth;     // remaining depth when stored
    uint8_t flag;      // TT_EXACT / TT_LOWERBOUND / TT_UPPERBOUND
};

// Shared by all search threads without locks. Entries are 16 bytes: the data
// word, and the key XOR the data. If two threads write one entry at the same
// time, the halves don't match and the entry reads as a miss.
#ifndef USE_TT_CLUSTER
#define USE_TT_CLUSTER 0       // four places for each position, the least useful is replaced
#endif

namespace TT {
    // Copies the entry to `out` and returns true if this position is stored.
    bool probe(uint64_t key, TTEntry& out);

    // Replaces a different position, an entry of the same or lower depth, or
    // anything if the new score is exact.
    void store(uint64_t key, int depth, int score, uint8_t flag, const Move& best);

    // Entries of earlier searches are replaced first (with USE_TT_CLUSTER).
    void newSearch();

    // Start loading the entry for `key` into the cache.
    void prefetch(uint64_t key);

    // Share of the table in use, in permille, from a sample.
    int hashfull();

    void clear();

    // Resize to the largest power of two entries that fits in `mb`, and clear.
    // Keeps the old table and returns false if there isn't enough memory.
    bool resize(size_t mb);
}
