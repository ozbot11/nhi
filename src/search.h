#pragma once
#include "board.h"
#include <utility>
#include <vector>

// Run iterative deepening; prints "info depth X score cp Y" each iteration.
// timeLimitMs is the hard limit (the search stops mid-iteration there);
// softLimitMs (if >= 0) is when no new iteration is started, scaled by how
// stable the best move has been.
Move iterativeDeepening(Board& board, int maxDepth, int timeLimitMs = -1,
                        int softLimitMs = -1);

// Clear transposition table and killer tables (call on ucinewgame).
void clearSearchState();

// Suppress "info" output (used by bench).
void setSearchSilent(bool silent);

// Nodes searched by the last iterativeDeepening call.
uint64_t lastSearchNodes();

// Set the list of recent game moves (from,to pairs) for shuffle detection.
void setGameMoves(const std::vector<std::pair<int,int>>& moves);
