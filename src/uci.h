#pragma once
#include "board.h"

// Starts the UCI protocol loop (reads from stdin).
void uciLoop();

// Search a fixed set of positions to a fixed depth and print the total node
// count and speed. The node count is a fingerprint of the search: it changes
// only when search behaviour changes.
void runBench(int depth);

// Move format helpers
std::string moveToString(const Move& m);
Move stringToMove(Board& board, const std::string& s);
