#pragma once
#include "types.h"
#include <cstdint>

static constexpr uint8_t TT_EXACT      = 0;
static constexpr uint8_t TT_LOWERBOUND = 1;
static constexpr uint8_t TT_UPPERBOUND = 2;

struct TTEntry {
    uint64_t key;       // full Zobrist key
    int      score;     // mate scores are relative to this node (see scoreToTT)
    Move     bestMove;  // best / refutation move (may be NULL_MOVE)
    int16_t  depth;     // remaining depth when stored
    uint8_t  flag;      // TT_EXACT / TT_LOWERBOUND / TT_UPPERBOUND
    uint8_t  pad;
};

namespace TT {
    // nullptr on a miss.
    TTEntry* probe(uint64_t key);

    // Replaces a different position, an entry of the same or lower depth, or
    // anything if the new score is exact.
    void store(uint64_t key, int depth, int score, uint8_t flag, const Move& best);

    void clear();
}
