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

// Stopping from another thread. Searches are numbered, so that a stop sent for
// one search can never end a later one: stopSearch(n) ends search n and all
// earlier ones, also when search n has not started yet. A search that was given
// no number (bench) can't be stopped.
constexpr uint64_t UNNUMBERED_SEARCH = ~0ULL;
void setSearchNumber(uint64_t n);
void stopSearch(uint64_t n);
bool searchStopped();

// Number of search threads (default 1). Clears what the threads had learned.
void setSearchThreads(int n);

// Clear the TT, killers, countermoves and history tables (on ucinewgame).
void clearSearchState();

// Suppress "info" output (used by bench).
void setSearchSilent(bool silent);

// Nodes searched by the last iterativeDeepening call, all threads together.
uint64_t lastSearchNodes();

// Store the game moves as (from, to) pairs. The search does not read them: the
// check for book moves that repeat or reverse a recent move is in uci.cpp.
void setGameMoves(const std::vector<std::pair<int,int>>& moves);
