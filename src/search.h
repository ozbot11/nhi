#pragma once
#include "board.h"
#include <utility>
#include <vector>

// Iterative deepening; prints a UCI info line per completed iteration.
// timeLimitMs is the hard limit (the search stops mid-iteration there);
// softLimitMs (if >= 0) is when no new iteration is started, scaled by how
// stable the best move has been.
Move iterativeDeepening(Board& board, int maxDepth, int timeLimitMs = -1,
                        int softLimitMs = -1);

// Clear the TT, killers, countermoves and history tables (on ucinewgame).
void clearSearchState();

// Suppress "info" output (used by bench).
void setSearchSilent(bool silent);

// Nodes searched by the last iterativeDeepening call.
uint64_t lastSearchNodes();

// Store the game moves as (from, to) pairs. The search does not read them: the
// check for book moves that repeat or reverse a recent move is in uci.cpp.
void setGameMoves(const std::vector<std::pair<int,int>>& moves);
