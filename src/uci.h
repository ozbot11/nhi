#pragma once
#include "board.h"

// Reads UCI commands from stdin until quit or end of input.
void uciLoop();

// Search a fixed set of positions to a fixed depth and print the total node
// count and speed. The node count is a fingerprint of the search: it changes
// only when search behaviour changes.
void runBench(int depth);

// UCI long algebraic notation. stringToMove returns NULL_MOVE if s is not legal.
std::string moveToString(const Move& m);
Move stringToMove(Board& board, const std::string& s);
