#pragma once
#include "board.h"
#include <cstddef>
#include <string>

// Load network weights from a binary file.
// Returns true on success; on failure the NNUE stays unloaded.
bool nnueLoad(const std::string& path);

// Returns true if a network has been loaded and NNUE is enabled.
bool nnueLoaded();

// Turn NNUE use on/off (UCI option UseNNUE). Has no effect if nothing is loaded.
void nnueSetEnabled(bool on);

// Accumulator bookkeeping, called by Board: after loadFEN, and after each
// makeMove with the new history size. Cheap: they only mark entries stale.
void nnueResetAccumulators();
void nnueOnMakeMove(size_t newIndex);

// Evaluate the position. Returns centipawns relative to the side to move
// (positive = good for the side to move), matching the HCE sign convention.
int nnueEvaluate(const Board& board);

// Same evaluation recomputed from scratch with the float weights (slow; for
// checking the incremental int16 path).
int nnueEvaluateFloat(const Board& board);
