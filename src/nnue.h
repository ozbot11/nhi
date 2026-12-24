#pragma once
#include "board.h"
#include <cstddef>
#include <string>

// Load a network file (format in nnue.cpp). If the file is missing or malformed,
// returns false and keeps the current network, if any.
bool nnueLoad(const std::string& path);

// Load the network built into the binary. False if it was built without one.
bool nnueLoadEmbedded();

// True if a network is loaded and NNUE is enabled.
bool nnueLoaded();

// UCI option UseNNUE. Has no effect if nothing is loaded.
void nnueSetEnabled(bool on);

// Accumulator bookkeeping, called by Board: after loadFEN, and after each
// makeMove with the new history size. Cheap: they only mark entries stale.
void nnueResetAccumulators();
void nnueOnMakeMove(size_t newIndex);

// Accumulators of one search thread. A thread other than the main one must
// call nnueUseStack with a stack of its own before it touches a Board.
struct NnueStack;
NnueStack* nnueNewStack();
void nnueFreeStack(NnueStack* s);
void nnueUseStack(NnueStack* s);   // for the calling thread; nullptr = main's

// Centipawns from the side to move's view.
int nnueEvaluate(const Board& board);

// Same evaluation recomputed from scratch with the float weights (slow; for
// checking the incremental int16 path).
int nnueEvaluateFloat(const Board& board);
