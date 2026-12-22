#pragma once
#include "board.h"

// Centipawns from the side to move's view. Uses the NNUE if one is loaded and
// enabled, else the handcrafted evaluation.
int evaluate(const Board& board);
