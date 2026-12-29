// Bitboard move generation.
//
// Knight, king and pawn attacks are lookup tables. Slider attacks use magic
// bitboards: the blockers on a piece's rays times a magic number give, in the
// top bits, an index into a table of attack sets.
//
// Legality is checked without making the move: a move is legal unless, with
// the piece moved, an enemy piece attacks our king.
#include "movegen.h"
#include <cstdlib>

namespace {

inline int popLsb(uint64_t& b) {
    int sq = __builtin_ctzll(b);
    b &= b - 1;
    return sq;
}
inline uint64_t bit(int sq) { return 1ULL << sq; }

uint64_t KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64];

struct Magic {
    uint64_t  mask;     // relevant blocker squares (ray squares, edges excluded)
    uint64_t  magic;
    uint64_t* table;
    int       shift;
    uint64_t attacks(uint64_t occ) const {
        return table[((occ & mask) * magic) >> shift];
    }
};
Magic ROOK_M[64], BISHOP_M[64];
uint64_t ROOK_TABLE[102400], BISHOP_TABLE[5248];

const int ROOK_DIRS[4][2]   = {{1,0},{-1,0},{0,1},{0,-1}};
const int BISHOP_DIRS[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};

// Attacks from sq along dirs, stopping at (and including) the first blocker.
uint64_t slidingAttacks(int sq, uint64_t occ, const int dirs[4][2]) {
    uint64_t att = 0;
    int r0 = sq >> 3, f0 = sq & 7;
    for (int d = 0; d < 4; ++d) {
        int r = r0 + dirs[d][0], f = f0 + dirs[d][1];
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            att |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
            r += dirs[d][0]; f += dirs[d][1];
        }
    }
    return att;
}

// Blocker mask: the ray squares, minus the last square of each ray (a piece
// there can't block anything further).
uint64_t relevantMask(int sq, const int dirs[4][2]) {
    uint64_t m = 0;
    int r0 = sq >> 3, f0 = sq & 7;
    for (int d = 0; d < 4; ++d) {
        int r = r0 + dirs[d][0], f = f0 + dirs[d][1];
        while (r + dirs[d][0] >= 0 && r + dirs[d][0] < 8 &&
               f + dirs[d][1] >= 0 && f + dirs[d][1] < 8 &&
               r >= 0 && r < 8 && f >= 0 && f < 8) {
            m |= bit(r * 8 + f);
            r += dirs[d][0]; f += dirs[d][1];
        }
    }
    return m;
}

uint64_t rngState = 0x9E3779B97F4A7C15ULL;
uint64_t rng() {  // xorshift64*
    rngState ^= rngState >> 12; rngState ^= rngState << 25; rngState ^= rngState >> 27;
    return rngState * 2685821657736338717ULL;
}

// Find a magic for every square by trial (takes a few milliseconds at startup).
void initMagics(Magic* M, uint64_t* table, const int dirs[4][2]) {
    uint64_t occs[4096], atts[4096];
    uint64_t* next = table;
    for (int sq = 0; sq < 64; ++sq) {
        Magic& m = M[sq];
        m.mask  = relevantMask(sq, dirs);
        int bits = __builtin_popcountll(m.mask);
        m.shift = 64 - bits;
        m.table = next;
        int n = 1 << bits;
        // Enumerate every subset of the mask (Carry-Rippler trick).
        uint64_t sub = 0; int k = 0;
        do {
            occs[k] = sub;
            atts[k] = slidingAttacks(sq, sub, dirs);
            ++k;
            sub = (sub - m.mask) & m.mask;
        } while (sub);

        static uint64_t used[4096];
        for (;;) {
            uint64_t magic = rng() & rng() & rng();  // sparse candidates work best
            if (__builtin_popcountll((m.mask * magic) >> 56) < 6) continue;
            for (int i = 0; i < n; ++i) used[i] = 0;
            bool ok = true;
            for (int i = 0; i < n && ok; ++i) {
                uint64_t idx = ((occs[i] & m.mask) * magic) >> m.shift;
                // A slider always attacks at least one square, so 0 means "unused".
                if (used[idx] == 0) used[idx] = atts[i];
                else if (used[idx] != atts[i]) ok = false;
            }
            if (!ok) continue;
            m.magic = magic;
            for (int i = 0; i < n; ++i) m.table[i] = used[i];
            break;
        }
        next += n;
    }
}

struct Init {
    Init() {
        for (int sq = 0; sq < 64; ++sq) {
            int r = sq >> 3, f = sq & 7;
            static const int kn[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
            for (auto& d : kn) {
                int r2 = r + d[0], f2 = f + d[1];
                if (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) KNIGHT_ATT[sq] |= bit(r2 * 8 + f2);
            }
            for (int dr = -1; dr <= 1; ++dr)
                for (int df = -1; df <= 1; ++df) {
                    if (!dr && !df) continue;
                    int r2 = r + dr, f2 = f + df;
                    if (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) KING_ATT[sq] |= bit(r2 * 8 + f2);
                }
            // PAWN_ATT[c][sq]: squares a pawn of colour c on sq attacks
            if (r < 7) {
                if (f > 0) PAWN_ATT[WHITE][sq] |= bit(sq + 7);
                if (f < 7) PAWN_ATT[WHITE][sq] |= bit(sq + 9);
            }
            if (r > 0) {
                if (f > 0) PAWN_ATT[BLACK][sq] |= bit(sq - 9);
                if (f < 7) PAWN_ATT[BLACK][sq] |= bit(sq - 7);
            }
        }
        initMagics(ROOK_M, ROOK_TABLE, ROOK_DIRS);
        initMagics(BISHOP_M, BISHOP_TABLE, BISHOP_DIRS);
    }
} g_init;

inline uint64_t rookAtt(int sq, uint64_t occ)   { return ROOK_M[sq].attacks(occ); }
inline uint64_t bishopAtt(int sq, uint64_t occ) { return BISHOP_M[sq].attacks(occ); }

// Pieces of colour 'by' attacking sq, given occupancy occ and piece sets
// restricted by 'keep' (used to drop a piece that is being captured).
inline uint64_t attackersBy(const Board& b, int sq, Color by, uint64_t occ, uint64_t keep) {
    int base = (by == WHITE) ? WP : BP;   // WP..WK or BP..BK
    uint64_t pawns   = b.bb[base]     & keep;
    uint64_t knights = b.bb[base + 1] & keep;
    uint64_t diag    = (b.bb[base + 2] | b.bb[base + 4]) & keep;
    uint64_t orth    = (b.bb[base + 3] | b.bb[base + 4]) & keep;
    uint64_t king    = b.bb[base + 5];
    return (PAWN_ATT[by ^ 1][sq] & pawns) |
           (KNIGHT_ATT[sq] & knights) |
           (KING_ATT[sq] & king) |
           (bishopAtt(sq, occ) & diag) |
           (rookAtt(sq, occ) & orth);
}

inline int kingSquare(const Board& b, Color c) {
    uint64_t k = b.bb[c == WHITE ? WK : BK];
    return k ? __builtin_ctzll(k) : -1;
}

inline void addPromos(MoveList& mv, int from, int to, Color us) {
    if (us == WHITE) {
        mv.push_back({from, to, WQ, false, false}); mv.push_back({from, to, WR, false, false});
        mv.push_back({from, to, WB, false, false}); mv.push_back({from, to, WN, false, false});
    } else {
        mv.push_back({from, to, BQ, false, false}); mv.push_back({from, to, BR, false, false});
        mv.push_back({from, to, BB, false, false}); mv.push_back({from, to, BN, false, false});
    }
}

} // namespace

void attackMaps(const Board& b, uint64_t att[2]) {
    constexpr uint64_t NOT_A = 0xFEFEFEFEFEFEFEFEULL, NOT_H = 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t all = b.occ[2];
    att[WHITE] = (b.bb[WP] & NOT_A) << 7 | (b.bb[WP] & NOT_H) << 9;
    att[BLACK] = (b.bb[BP] & NOT_A) >> 9 | (b.bb[BP] & NOT_H) >> 7;
    for (int c = WHITE; c <= BLACK; ++c) {
        const int base = (c == WHITE) ? WP : BP;
        uint64_t a = att[c];
        for (uint64_t p = b.bb[base + 1]; p;) a |= KNIGHT_ATT[popLsb(p)];
        for (uint64_t p = b.bb[base + 2] | b.bb[base + 4]; p;) a |= bishopAtt(popLsb(p), all);
        for (uint64_t p = b.bb[base + 3] | b.bb[base + 4]; p;) a |= rookAtt(popLsb(p), all);
        for (uint64_t p = b.bb[base + 5]; p;) a |= KING_ATT[popLsb(p)];
        att[c] = a;
    }
}

bool isSquareAttacked(const Board& board, int square, Color byColor) {
    return attackersBy(board, square, byColor, board.occ[2], ~0ULL) != 0;
}

bool isInCheck(Board& board, Color color) {
    int k = kingSquare(board, color);
    return k >= 0 && isSquareAttacked(board, k, opponent(color));
}

// Swap algorithm: both sides keep recapturing on the target square with
// their least valuable attacker; sliders behind a capturing piece join in.
bool seeGE(const Board& b, const Move& m, int threshold) {
    static constexpr int V[6] = {100, 320, 330, 500, 900, 20000};
    if (m.isCastling || m.isEnPassant || m.promotion != EMPTY) return threshold <= 0;
    const int from = m.from, to = m.to;
    const Piece attacker = b.squares[from], victim = b.squares[to];
    auto typeOf = [](Piece p) { return (p >= BP) ? p - BP : p - WP; };

    int swap = (victim == EMPTY ? 0 : V[typeOf(victim)]) - threshold;
    if (swap < 0) return false;
    swap = V[typeOf(attacker)] - swap;
    if (swap <= 0) return true;

    uint64_t occ = b.occ[2] ^ bit(from) ^ bit(to);
    uint64_t attackers = (attackersBy(b, to, WHITE, occ, ~0ULL) |
                          attackersBy(b, to, BLACK, occ, ~0ULL)) & occ;
    const uint64_t diag = b.bb[WB] | b.bb[BB] | b.bb[WQ] | b.bb[BQ];
    const uint64_t orth = b.bb[WR] | b.bb[BR] | b.bb[WQ] | b.bb[BQ];
    int stm = (attacker >= BP) ? BLACK : WHITE;
    int res = 1;
    for (;;) {
        stm ^= 1;
        attackers &= occ;
        uint64_t mine = attackers & b.occ[stm];
        if (!mine) break;
        res ^= 1;
        const int base = (stm == WHITE) ? WP : BP;
        int pt = 0;
        uint64_t pcs = 0;
        for (; pt < 6; ++pt)
            if ((pcs = mine & b.bb[base + pt])) break;
        if (pt == 5)  // king: only if the other side has nothing left
            return (attackers & ~b.occ[stm]) ? res ^ 1 : res;
        if ((swap = V[pt] - swap) < res) break;
        occ ^= pcs & (0 - pcs);  // remove the least valuable attacker
        if (pt == 0 || pt == 2 || pt == 4) attackers |= bishopAtt(to, occ) & diag;
        if (pt == 3 || pt == 4)            attackers |= rookAtt(to, occ) & orth;
    }
    return res;
}

MoveList generateMoves(Board& board, bool capturesOnly) {
    MoveList moves;

    const Color us = board.sideToMove(), them = opponent(us);
    const int base = (us == WHITE) ? WP : BP;
    const uint64_t own = board.occ[us], enemy = board.occ[them], all = board.occ[2];
    const int ksq = kingSquare(board, us);
    if (ksq < 0) return moves;
    // Squares non-pawn moves may go to
    const uint64_t targets = capturesOnly ? enemy : ~own;

    const uint64_t checkers = attackersBy(board, ksq, them, all, ~0ULL);
    const int nCheckers = __builtin_popcountll(checkers);

    // Squares that could be pinned: anything on a line from our king.
    const uint64_t pinLines = rookAtt(ksq, 0) | bishopAtt(ksq, 0);

    // With the piece on 'from' moved to 'to' (capturing on capSq, if any),
    // is our king (on kAfter) attacked?
    auto leavesKingSafe = [&](int from, int to, int capSq, int kAfter) {
        uint64_t occ = all ^ bit(from);
        uint64_t keep = ~0ULL;
        if (capSq >= 0) { occ &= ~bit(capSq); keep = ~bit(capSq); }
        occ |= bit(to);   // after removing the captured piece: to may equal capSq
        return attackersBy(board, kAfter, them, occ, keep) == 0;
    };

    // Non-king moves: legal for free unless in check or the piece is on a
    // line from the king (possible pin); otherwise do the full test.
    auto push = [&](int from, int to, Piece promo, bool ep) {
        bool needTest = nCheckers > 0 || ep || (pinLines & bit(from));
        if (needTest) {
            int capSq = ep ? (to + (us == WHITE ? -8 : 8))
                           : ((enemy & bit(to)) ? to : -1);
            if (!leavesKingSafe(from, to, capSq, ksq)) return;
        }
        moves.push_back({from, to, promo, false, ep});
    };
    auto pushPromoOrNormal = [&](int from, int to) {
        int rank = to >> 3;
        if (rank == 7 || rank == 0) {
            size_t before = moves.size();
            push(from, to, us == WHITE ? WQ : BQ, false);
            if (moves.size() != before) {
                moves.pop_back();
                addPromos(moves, from, to, us);
            }
        } else {
            push(from, to, EMPTY, false);
        }
    };

    auto kingMoves = [&]() {
        uint64_t t = KING_ATT[ksq] & targets;
        while (t) {
            int to = popLsb(t);
            if (leavesKingSafe(ksq, to, (enemy & bit(to)) ? to : -1, to))
                moves.push_back({ksq, to, EMPTY, false, false});
        }
    };
    if (nCheckers > 1) { kingMoves(); return moves; }  // double check: only the king can move

    // Pawns
    {
        uint64_t pawns = board.bb[base];
        const int fwd = (us == WHITE) ? 8 : -8;
        const int startRank = (us == WHITE) ? 1 : 6;
        while (pawns) {
            int from = popLsb(pawns);
            int one = from + fwd;
            bool promoRank = (one >> 3) == 7 || (one >> 3) == 0;
            if (!(all & bit(one)) && (!capturesOnly || promoRank)) {
                pushPromoOrNormal(from, one);
                if (!capturesOnly && (from >> 3) == startRank && !(all & bit(one + fwd)))
                    push(from, one + fwd, EMPTY, false);
            }
            uint64_t caps = PAWN_ATT[us][from] & enemy;
            while (caps) pushPromoOrNormal(from, popLsb(caps));
            if (board.enPassantSquare >= 0 && (PAWN_ATT[us][from] & bit(board.enPassantSquare)))
                push(from, board.enPassantSquare, EMPTY, true);
        }
    }

    // Knights, bishops, rooks, queens
    for (int pt = 1; pt <= 4; ++pt) {
        uint64_t pcs = board.bb[base + pt];
        while (pcs) {
            int from = popLsb(pcs);
            uint64_t t;
            switch (pt) {
                case 1:  t = KNIGHT_ATT[from]; break;
                case 2:  t = bishopAtt(from, all); break;
                case 3:  t = rookAtt(from, all); break;
                default: t = bishopAtt(from, all) | rookAtt(from, all); break;
            }
            t &= targets;
            while (t) push(from, popLsb(t), EMPTY, false);
        }
    }

    // King moves come after the other pieces: move order breaks ties between
    // equal ordering scores, so changing it changes bench node counts.
    kingMoves();

    // Castling
    if (nCheckers == 0 && !capturesOnly) {
        auto safe = [&](int sq) { return attackersBy(board, sq, them, all, ~0ULL) == 0; };
        if (us == WHITE && ksq == E1) {
            if (board.castlingRights[CR_WK] && board.squares[H1] == WR &&
                !(all & (bit(F1) | bit(G1))) && safe(F1) && safe(G1))
                moves.push_back({E1, G1, EMPTY, true, false});
            if (board.castlingRights[CR_WQ] && board.squares[A1] == WR &&
                !(all & (bit(B1) | bit(C1) | bit(D1))) && safe(D1) && safe(C1))
                moves.push_back({E1, C1, EMPTY, true, false});
        } else if (us == BLACK && ksq == E8) {
            if (board.castlingRights[CR_BK] && board.squares[H8] == BR &&
                !(all & (bit(F8) | bit(G8))) && safe(F8) && safe(G8))
                moves.push_back({E8, G8, EMPTY, true, false});
            if (board.castlingRights[CR_BQ] && board.squares[A8] == BR &&
                !(all & (bit(B8) | bit(C8) | bit(D8))) && safe(D8) && safe(C8))
                moves.push_back({E8, C8, EMPTY, true, false});
        }
    }
    return moves;
}
