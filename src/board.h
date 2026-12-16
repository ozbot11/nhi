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

    // Bitboards, kept in sync with squares[]: bit sq set = piece on sq.
    uint64_t bb[13];              // per piece (bb[EMPTY] unused)
    uint64_t occ[3];              // [WHITE], [BLACK], [2] = all pieces

    // Put piece p on sq (EMPTY clears it), updating squares[] and bitboards.
    inline void setSq(int sq, Piece p) {
        uint64_t b = 1ULL << sq;
        Piece old = squares[sq];
        if (old != EMPTY) { bb[old] ^= b; occ[old >= BP] ^= b; occ[2] ^= b; }
        if (p   != EMPTY) { bb[p]   ^= b; occ[p >= BP]   ^= b; occ[2] ^= b; }
        squares[sq] = p;
    }
    void rebuildBitboards();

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
