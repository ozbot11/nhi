#pragma once
#include "board.h"
#include <string>

// Load a Polyglot opening book. Returns false if it is missing or invalid.
bool bookLoad(const std::string& path);

// A legal book move picked at random by weight, or NULL_MOVE.
Move bookProbe(const Board& board);
