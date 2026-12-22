#pragma once
#include "board.h"
#include <cstddef>
#include <string>

// Load a network file (format in nnue.cpp). Returns false if it is missing or
// malformed (the current network stays) or if its weights are too large to
// quantize (no network is loaded then).
bool nnueLoad(const std::string& path);

// True if a network is loaded and NNUE is enabled.
bool nnueLoaded();

// UCI option UseNNUE. Has no effect if nothing is loaded.
void nnueSetEnabled(bool on);

// Accumulator bookkeeping, called by Board: after loadFEN, and after each
// makeMove with the new history size. Cheap: they only mark entries stale.
void nnueResetAccumulators();
void nnueOnMakeMove(size_t newIndex);

// Centipawns from the side to move's view.
int nnueEvaluate(const Board& board);

// Same evaluation recomputed from scratch with the float weights (slow; for
// checking the incremental int16 path).
int nnueEvaluateFloat(const Board& board);
