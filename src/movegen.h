#pragma once
#include "board.h"
#include <vector>

// Returns all legal moves for the side to move. With capturesOnly, only
// captures (en passant included) and promotions.
std::vector<Move> generateMoves(Board& board, bool capturesOnly = false);

bool isSquareAttacked(const Board& board, int square, Color byColor);

bool isInCheck(Board& board, Color color);

// Static exchange evaluation: true if the sequence of captures on m.to that
// starts with m wins at least 'threshold' centipawns for the side making m.
// Pins are ignored; castling, promotions and en passant are not computed and
// count as winning exactly 0.
bool seeGE(const Board& board, const Move& m, int threshold);
