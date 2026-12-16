#pragma once
#include "types.h"
#include <cstdint>
#include <string>
#include <vector>

// ── Undo record ───────────────────────────────────────────────────────────────
struct UndoInfo {
    Move     move;
    Piece    captured;
    bool     castlingRights[4];
    int      enPassantSquare;
    int      halfMoveClock;
    uint64_t zobristHash;      // hash before this move; restored by undoMove

    // Pieces this move took off / put on squares, for incremental NNUE updates
    uint8_t  nnRemoved = 0, nnAdded = 0;
    uint8_t  nnRemPiece[2], nnRemSq[2];
    uint8_t  nnAddPiece[2], nnAddSq[2];
};

// ── Board ────────────────────────────────────────────────────────────────────
struct Board {
    Piece    squares[64];
    bool     whiteToMove;
    bool     castlingRights[4];   // CR_WK, CR_WQ, CR_BK, CR_BQ
    int      enPassantSquare;     // -1 if none
    int      halfMoveClock;
    int      fullMoveNumber;
    uint64_t zobristHash;         // incrementally maintained Zobrist hash

    std::vector<UndoInfo> history;

    // ── Setup ────────────────────────────────────────────────────────────────
    void reset();
    void loadFEN(const std::string& fen);
    std::string toFEN() const;
    void display() const;

    // ── Move execution ───────────────────────────────────────────────────────
    void makeMove(const Move& m);
    void undoMove();

    // ── Helpers ──────────────────────────────────────────────────────────────
    Color    sideToMove()   const { return whiteToMove ? WHITE : BLACK; }
    uint64_t computeHash()  const;  // compute hash from scratch (called by loadFEN)
};
