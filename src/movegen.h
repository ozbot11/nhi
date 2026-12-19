#pragma once
#include "board.h"
#include <vector>

// Returns all legal moves for the side to move. With capturesOnly, only
// captures (en passant included) and promotions.
std::vector<Move> generateMoves(Board& board, bool capturesOnly = false);

// Returns true if 'square' is attacked by 'byColor'.
bool isSquareAttacked(const Board& board, int square, Color byColor);

// Returns true if 'color' king is in check.
bool isInCheck(Board& board, Color color);

// Static exchange evaluation: true if the sequence of captures on m.to that
// starts with m wins at least 'threshold' centipawns for the side making m.
// Pins are ignored; promotions and en passant count as threshold <= 0.
bool seeGE(const Board& board, const Move& m, int threshold);
