#include "nnue.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <istream>
#include <new>
#include <streambuf>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Perspective network:
//   features: per perspective, 768 = piece type × own/their × square, with the
//             board flipped vertically for Black's perspective.
//             Version 3 adds king buckets: the 768 features are repeated for
//             each of NB buckets, and the bucket is chosen by where that
//             perspective's own king stands. With mirroring on, a king on
//             files e-h flips the whole board left-right first, so the
//             bucket map only needs the a-d half.
//   L1:  768*NB → H, the same weights for both perspectives (the "accumulator")
//   in:  [acc(side to move), acc(other side)]  → clamp to [0,1]   (2H values)
//   L2:  2H → 32, clamp to [0,1]
//   out: 32 → 1, centipawns from the side to move's point of view
//
// Version 2 files (H = 256, no buckets, no mirroring) still load.
//
// The accumulator is updated incrementally: a move changes only the 2 to 4
// features of the pieces it moves, so we add/subtract those weight rows
// instead of summing all ~32 pieces again. When a perspective's own king
// changes bucket (or side of the board), every feature of that perspective
// changes, so that perspective is recomputed from scratch.
static constexpr int FEATS   = 768;   // features per bucket
static constexpr int L2_SIZE = 32;
static constexpr int MAX_H   = 1024;
static constexpr int MAX_NB  = 32;

static int  g_H      = 256;
static int  g_NB     = 1;
static bool g_mirror = false;
static int  g_bucketMap[64];          // own-king square (oriented) → bucket

static std::vector<float> g_W1;       // [NB*768][H]
static std::vector<float> g_B1;       // [H]
static std::vector<float> g_W2;       // [2H][32]
static float g_B2[L2_SIZE];
static float g_W3[L2_SIZE];
static float g_B3;

// Quantized copies used at search time (built once in nnueLoad).
//   accumulator: int16, scale g_QA (clamp range [0,1] becomes [0,g_QA])
//   L2 weights:  int16, scale g_QB
// Both scales are chosen per network, as large as possible without int16 or
// int32 overflow, so the integer net tracks the float one closely.
static int   g_QA = 255;
static float g_QB = 64.0f;
static std::vector<int16_t> q_W1;     // [NB*768][H]
static std::vector<int16_t> q_B1;     // [H]
static std::vector<int16_t> q_W2t;    // [32][2H] transposed: one row per L2 unit

static bool g_loaded  = false;
static bool g_enabled = true;

// For perspective c with own king on kingSq:
//   orient(s) = s (White) or s^56 (Black);  if mirroring and the oriented king
//   is on files e-h, also s ^= 7.
//   idx = bucket*768 + type*128 + (own ? 0 : 1)*64 + orient(square)
// Must match fen_to_features() in train/train.py.
struct PerspKey {
    int flip;     // XOR applied to every square: 0, 56, 7 or 63
    int bucket;   // 0..NB-1
    bool operator==(const PerspKey& o) const { return flip == o.flip && bucket == o.bucket; }
};

static inline PerspKey perspKey(int persp, int kingSq) {
    int flip = (persp == WHITE) ? 0 : 56;
    int k = kingSq ^ flip;
    if (g_mirror && fileOf(k) >= 4) { flip ^= 7; k ^= 7; }
    return { flip, g_bucketMap[k] };
}

static inline int featureIndex(int persp, const PerspKey& key, Piece p, int sq) {
    int type = (p <= WK) ? p - WP : p - BP;
    int rel  = (pieceColor(p) == persp) ? 0 : 1;
    return key.bucket * FEATS + type * 128 + rel * 64 + (sq ^ key.flip);
}

static inline int kingSquare(const Board& b, int c) {
    uint64_t k = b.bb[c == WHITE ? WK : BK];
    return k ? __builtin_ctzll(k) : 0;
}

// Accumulator stack. Entry i holds the accumulator for the position after i
// moves of the board's history (board.history.size() == i). Entries are filled
// lazily when that position is evaluated, and invalidated whenever a new move is
// made at i. The two perspectives are tracked separately, since a king move
// refreshes only its own side. Values are stored contiguously, H int16 per
// perspective (no padding to the largest width), to keep the working set small.
static int16_t* newAcc(size_t values) {
    return static_cast<int16_t*>(::operator new(values * sizeof(int16_t), std::align_val_t(64)));
}
static void freeAcc(int16_t* p) { ::operator delete(p, std::align_val_t(64)); }

struct AccMeta {
    PerspKey key[2];
    bool ok[2] = { false, false };
};
struct NnueStack {
    std::vector<AccMeta> meta = std::vector<AccMeta>(1024);
    int16_t* accData = nullptr;
    size_t   accCap  = 0;      // entries allocated
    int      accH    = 0;      // width the buffer was allocated for
    ~NnueStack() { freeAcc(accData); }
};

// Each search thread works on its own stack; the main thread has this one.
static NnueStack g_mainStack;
static thread_local NnueStack* t_stack = &g_mainStack;

NnueStack* nnueNewStack()             { return new NnueStack; }
void nnueFreeStack(NnueStack* s)      { delete s; }
void nnueUseStack(NnueStack* s)       { t_stack = s ? s : &g_mainStack; }

static void allocAcc(size_t cap) {
    int16_t* p = newAcc(cap * 2 * (size_t)g_H);
    if (t_stack->accData && t_stack->accH == g_H)
        std::memcpy(p, t_stack->accData, t_stack->accCap * 2 * (size_t)g_H * sizeof(int16_t));
    freeAcc(t_stack->accData);
    t_stack->accData = p;
    t_stack->accCap  = cap;
    t_stack->accH    = g_H;
}

static inline int16_t* accPtr(size_t i, int c) {
    return t_stack->accData + (i * 2 + (size_t)c) * (size_t)g_H;
}

static void ensureSize(size_t i) {
    if (i < t_stack->accCap && t_stack->accH == g_H) return;
    size_t cap = std::max<size_t>(1024, t_stack->accCap);
    while (cap <= i) cap *= 2;
    allocAcc(cap);
    if (t_stack->meta.size() < cap) t_stack->meta.resize(cap);
}

void nnueResetAccumulators() {
    for (auto& m : t_stack->meta) m.ok[0] = m.ok[1] = false;
}

void nnueOnMakeMove(size_t newIndex) {
    if (newIndex >= t_stack->meta.size()) t_stack->meta.resize(std::max(newIndex + 1, t_stack->meta.size() * 2));
    t_stack->meta[newIndex].ok[0] = t_stack->meta[newIndex].ok[1] = false;
}

// The hot loops are templates on the width HT, so for the common widths the
// compiler sees a constant trip count and unrolls/vectorizes fully. HT = 0 is
// the generic version for any other width.
template <int HT>
static inline int width() { return HT ? HT : g_H; }

template <int HT>
static inline const int16_t* row(int feature) {
    return &q_W1[(size_t)feature * width<HT>()];
}

template <int HT>
static void refreshT(const Board& board, size_t i, int c) {
    const int H = width<HT>();
    const PerspKey key = perspKey(c, kingSquare(board, c));
    int16_t* dst = accPtr(i, c);
    std::memcpy(dst, q_B1.data(), sizeof(int16_t) * H);
    for (uint64_t occ = board.occ[2]; occ; occ &= occ - 1) {
        int sq = __builtin_ctzll(occ);
        const int16_t* w = row<HT>(featureIndex(c, key, board.squares[sq], sq));
        for (int j = 0; j < H; ++j) dst[j] += w[j];
    }
    t_stack->meta[i].key[c] = key;
    t_stack->meta[i].ok[c]  = true;
}

// The key perspective c has after move u, given the key before it.
static inline PerspKey keyAfter(int c, const PerspKey& before, const UndoInfo& u) {
    const Piece myKing = (c == WHITE) ? WK : BK;
    for (int k = 0; k < u.nnAdded; ++k)
        if (u.nnAddPiece[k] == myKing) return perspKey(c, u.nnAddSq[k]);
    return before;
}

// One pass over the row: dst = src - removed rows + added rows. A move takes
// off 1-2 pieces and puts on 1-2 (quiet move 1/1, capture 2/1, castling 2/2).
template <int HT>
static void applyDeltaT(size_t from, size_t to, const UndoInfo& u, int c) {
    const int H = width<HT>();
    const PerspKey key = t_stack->meta[from].key[c];
    const int16_t* src = accPtr(from, c);
    int16_t* dst = accPtr(to, c);
    const int16_t* r0 = row<HT>(featureIndex(c, key, (Piece)u.nnRemPiece[0], u.nnRemSq[0]));
    const int16_t* a0 = row<HT>(featureIndex(c, key, (Piece)u.nnAddPiece[0], u.nnAddSq[0]));
    if (u.nnRemoved == 1 && u.nnAdded == 1) {
        for (int j = 0; j < H; ++j) dst[j] = src[j] - r0[j] + a0[j];
    } else if (u.nnRemoved == 2 && u.nnAdded == 1) {
        const int16_t* r1 = row<HT>(featureIndex(c, key, (Piece)u.nnRemPiece[1], u.nnRemSq[1]));
        for (int j = 0; j < H; ++j) dst[j] = src[j] - r0[j] - r1[j] + a0[j];
    } else {
        std::memcpy(dst, src, sizeof(int16_t) * H);
        for (int k = 0; k < u.nnRemoved; ++k) {
            const int16_t* w = row<HT>(featureIndex(c, key, (Piece)u.nnRemPiece[k], u.nnRemSq[k]));
            for (int j = 0; j < H; ++j) dst[j] -= w[j];
        }
        for (int k = 0; k < u.nnAdded; ++k) {
            const int16_t* w = row<HT>(featureIndex(c, key, (Piece)u.nnAddPiece[k], u.nnAddSq[k]));
            for (int j = 0; j < H; ++j) dst[j] += w[j];
        }
    }
    t_stack->meta[to].key[c] = key;
    t_stack->meta[to].ok[c]  = true;
}

// Make perspective c of entry board.history.size() valid, reusing the
// nearest valid ancestor when no king-bucket change lies in between.
template <int HT>
static void updatePerspective(const Board& board, int c) {
    const size_t i = board.history.size();
    if (t_stack->meta[i].ok[c]) return;

    // Walk back to a computed ancestor; past ~16 plies a refresh is cheaper.
    size_t j = i;
    while (j > 0 && !t_stack->meta[j].ok[c] && i - j < 16) --j;
    if (!t_stack->meta[j].ok[c]) { refreshT<HT>(board, i, c); return; }

    // Any bucket/mirror change on the way means a refresh anyway.
    PerspKey key = t_stack->meta[j].key[c];
    for (size_t k = j + 1; k <= i; ++k) {
        PerspKey next = keyAfter(c, key, board.history[k - 1]);
        if (!(next == key)) { refreshT<HT>(board, i, c); return; }
    }
    for (size_t k = j + 1; k <= i; ++k)
        applyDeltaT<HT>(k - 1, k, board.history[k - 1], c);
}

static inline int16_t q16(float x) {
    float r = std::nearbyint(x);
    return (int16_t)std::max(-32767.0f, std::min(32767.0f, r));
}

static bool quantize() {
    const int H = g_H, rows = g_NB * FEATS;
    // L1: an accumulator value is B1 plus at most 32 piece rows, all from one
    // bucket. Taking the 32 largest rows over every bucket is a safe bound.
    float worstAll = 1e-9f;
    std::vector<float> col(rows);
    for (int j = 0; j < H; ++j) {
        for (int i = 0; i < rows; ++i) col[i] = std::fabs(g_W1[(size_t)i * H + j]);
        std::partial_sort(col.begin(), col.begin() + 32, col.end(), std::greater<float>());
        float worst = std::fabs(g_B1[j]);
        for (int k = 0; k < 32; ++k) worst += col[k];
        worstAll = std::max(worstAll, worst);
    }
    g_QA = (int)std::min(4096.0f, 32767.0f / worstAll);
    if (g_QA < 64) return false;   // weights too large to quantize sensibly
    const int QA = g_QA;
    q_W1.resize((size_t)rows * H);
    q_B1.resize(H);
    for (size_t i = 0; i < q_W1.size(); ++i) q_W1[i] = q16(g_W1[i] * QA);
    for (int j = 0; j < H; ++j) q_B1[j] = q16(g_B1[j] * QA);

    // L2: pick the largest scale with |w|*QB <= 32767 and every unit's
    // worst-case sum (inputs at QA) inside int32.
    float maxW = 1e-9f, maxRow = 1e-9f;
    for (int j = 0; j < L2_SIZE; ++j) {
        float row = 0;
        for (int i = 0; i < 2 * H; ++i) {
            float w = std::fabs(g_W2[(size_t)i * L2_SIZE + j]);
            maxW = std::max(maxW, w);
            row += w;
        }
        maxRow = std::max(maxRow, row);
    }
    g_QB = std::min(32767.0f / maxW, 2.0e9f / (QA * maxRow));
    q_W2t.resize((size_t)L2_SIZE * 2 * H);
    for (int j = 0; j < L2_SIZE; ++j)
        for (int i = 0; i < 2 * H; ++i)
            q_W2t[(size_t)j * 2 * H + i] = q16(g_W2[(size_t)i * L2_SIZE + j] * g_QB);
    return true;
}

// File layout (little-endian):
//   "NNUE", u32 version, u32 H
//   version 3 only: u32 NB, u32 mirror, i32 bucketMap[64]
//   f32 W1[NB*768][H], B1[H], W2[2H][32], B2[32], W3[32], B3
template <typename T>
static bool readVec(std::istream& f, std::vector<T>& v, size_t n) {
    v.resize(n);
    return (bool)f.read(reinterpret_cast<char*>(v.data()), sizeof(T) * n);
}

static bool loadNet(std::istream& f) {
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, "NNUE", 4) != 0) return false;

    uint32_t version = 0, hidden = 0;
    if (!f.read(reinterpret_cast<char*>(&version), 4)) return false;
    if (version != 2 && version != 3) return false;   // v1 nets must be retrained
    if (!f.read(reinterpret_cast<char*>(&hidden), 4)) return false;
    if (hidden == 0 || hidden > (uint32_t)MAX_H || hidden % 16 != 0) return false;

    int nb = 1;
    bool mirror = false;
    int bucketMap[64] = {};
    if (version == 3) {
        uint32_t nbU = 0, mirU = 0;
        if (!f.read(reinterpret_cast<char*>(&nbU), 4)) return false;
        if (!f.read(reinterpret_cast<char*>(&mirU), 4)) return false;
        if (!f.read(reinterpret_cast<char*>(bucketMap), sizeof(bucketMap))) return false;
        if (nbU == 0 || nbU > (uint32_t)MAX_NB) return false;
        nb = (int)nbU;
        mirror = mirU != 0;
        for (int s = 0; s < 64; ++s)
            if (bucketMap[s] < 0 || bucketMap[s] >= nb) return false;
    }

    const int H = (int)hidden;
    std::vector<float> W1, B1, W2;
    float B2[L2_SIZE], W3[L2_SIZE], B3;
    if (!readVec(f, W1, (size_t)nb * FEATS * H)) return false;
    if (!readVec(f, B1, (size_t)H)) return false;
    if (!readVec(f, W2, (size_t)2 * H * L2_SIZE)) return false;
    if (!f.read(reinterpret_cast<char*>(B2), sizeof(B2))) return false;
    if (!f.read(reinterpret_cast<char*>(W3), sizeof(W3))) return false;
    if (!f.read(reinterpret_cast<char*>(&B3), sizeof(B3))) return false;

    g_H = H; g_NB = nb; g_mirror = mirror;
    std::memcpy(g_bucketMap, bucketMap, sizeof(bucketMap));
    g_W1.swap(W1); g_B1.swap(B1); g_W2.swap(W2);
    std::memcpy(g_B2, B2, sizeof(B2));
    std::memcpy(g_W3, W3, sizeof(W3));
    g_B3 = B3;

    if (!quantize()) { g_loaded = false; return false; }
    g_loaded = true;
    nnueResetAccumulators();
    return true;
}

bool nnueLoad(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f && loadNet(f);
}

#ifdef EMBED_NET
// The network file named by EMBED_NET, copied into the binary by the assembler.
#define NNUE_STR2(x) #x
#define NNUE_STR(x) NNUE_STR2(x)
#define NNUE_SYM(name) NNUE_STR(__USER_LABEL_PREFIX__) name
#if defined(_WIN32)
#define NNUE_SECTION ".section .rdata,\"dr\"\n"
#elif defined(__APPLE__)
#define NNUE_SECTION ".const\n"
#else
#define NNUE_SECTION ".section .rodata\n"
#endif
__asm__(NNUE_SECTION
        ".balign 64\n"
        ".globl " NNUE_SYM("nnueNetStart") "\n"
        NNUE_SYM("nnueNetStart") ":\n"
        ".incbin \"" EMBED_NET "\"\n"
        ".globl " NNUE_SYM("nnueNetEnd") "\n"
        NNUE_SYM("nnueNetEnd") ":\n"
        ".byte 0\n"
        ".text\n");
extern "C" const char nnueNetStart[], nnueNetEnd[];

bool nnueLoadEmbedded() {
    struct MemBuf : std::streambuf {
        MemBuf(const char* b, const char* e) {
            setg(const_cast<char*>(b), const_cast<char*>(b), const_cast<char*>(e));
        }
    } buf(nnueNetStart, nnueNetEnd);
    std::istream f(&buf);
    return loadNet(f);
}
#else
bool nnueLoadEmbedded() { return false; }
#endif

bool nnueLoaded() { return g_loaded && g_enabled; }
void nnueSetEnabled(bool on) { g_enabled = on; }

// L2 is most of the evaluation cost: 32 dot products of 2H int16 values. For
// wide networks, with AVX2/AVX-512 they are done 4 rows at a time with
// multiply-add instructions (vpmaddwd), sharing each input load. H is a
// multiple of 16 (checked at load), so 2H is a multiple of 32: no tail.

#if defined(__AVX512BW__)
static inline int32_t hsum512(__m512i v) { return _mm512_reduce_add_epi32(v); }
#endif
#if defined(__AVX2__)
static inline int32_t hsum256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
#endif

// Measured on a Ryzen 9950X3D: for the 256 network (n = 512) the compiler's
// own vectorization of the plain loop is 3-6% faster overall than the
// explicit code below, while for the 512 network (n = 1024) the explicit
// code is 1-2% faster. So the explicit path is used from n = 1024 up.
static constexpr int L2_EXPLICIT_MIN = 1024;

template <int N>
static void l2Sums(const int16_t* in, int n, int32_t* sums) {
    if (N) n = N;
#if defined(__AVX512BW__) && !defined(NNUE_AUTOVEC_L2)
    if (n >= L2_EXPLICIT_MIN && n % 32 == 0) {
        for (int j = 0; j < L2_SIZE; j += 4) {
            const int16_t* w0 = &q_W2t[(size_t)(j + 0) * n];
            const int16_t* w1 = &q_W2t[(size_t)(j + 1) * n];
            const int16_t* w2 = &q_W2t[(size_t)(j + 2) * n];
            const int16_t* w3 = &q_W2t[(size_t)(j + 3) * n];
            __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < n; i += 32) {
                __m512i x = _mm512_load_si512((const void*)(in + i));
                a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(x, _mm512_loadu_si512((const void*)(w0 + i))));
                a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(x, _mm512_loadu_si512((const void*)(w1 + i))));
                a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(x, _mm512_loadu_si512((const void*)(w2 + i))));
                a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(x, _mm512_loadu_si512((const void*)(w3 + i))));
            }
            sums[j] = hsum512(a0); sums[j + 1] = hsum512(a1);
            sums[j + 2] = hsum512(a2); sums[j + 3] = hsum512(a3);
        }
        return;
    }
#endif
#if defined(__AVX2__) && !defined(NNUE_AUTOVEC_L2)
    if (n >= L2_EXPLICIT_MIN && n % 16 == 0) {
        for (int j = 0; j < L2_SIZE; j += 4) {
            const int16_t* w0 = &q_W2t[(size_t)(j + 0) * n];
            const int16_t* w1 = &q_W2t[(size_t)(j + 1) * n];
            const int16_t* w2 = &q_W2t[(size_t)(j + 2) * n];
            const int16_t* w3 = &q_W2t[(size_t)(j + 3) * n];
            __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < n; i += 16) {
                __m256i x = _mm256_load_si256((const __m256i*)(in + i));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i*)(w0 + i))));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i*)(w1 + i))));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i*)(w2 + i))));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i*)(w3 + i))));
            }
            sums[j] = hsum256(a0); sums[j + 1] = hsum256(a1);
            sums[j + 2] = hsum256(a2); sums[j + 3] = hsum256(a3);
        }
        return;
    }
#endif
    for (int j = 0; j < L2_SIZE; ++j) {
        const int16_t* w = &q_W2t[(size_t)j * n];
        int32_t sum = 0;
        for (int i = 0; i < n; ++i) sum += (int32_t)in[i] * (int32_t)w[i];
        sums[j] = sum;
    }
}

template <int HT>
static int evaluateT(const Board& board) {
    const size_t idx = board.history.size();
    ensureSize(idx);
    updatePerspective<HT>(board, WHITE);
    updatePerspective<HT>(board, BLACK);

    const int stm = board.whiteToMove ? WHITE : BLACK;
    const int H = width<HT>();
    const int16_t* us   = accPtr(idx, stm);
    const int16_t* them = accPtr(idx, stm ^ 1);

    // Clamp to [0, QA]; side to move first.
    const int16_t QA = (int16_t)g_QA;
    alignas(64) int16_t in[2 * MAX_H];
    for (int j = 0; j < H; ++j) {
        in[j]     = std::min<int16_t>(std::max<int16_t>(us[j],   0), QA);
        in[H + j] = std::min<int16_t>(std::max<int16_t>(them[j], 0), QA);
    }

    alignas(64) int32_t sums[L2_SIZE];
    l2Sums<2 * HT>(in, 2 * H, sums);

    const float inv = 1.0f / (QA * g_QB);
    float out = g_B3;
    for (int j = 0; j < L2_SIZE; ++j) {
        float h = sums[j] * inv + g_B2[j];
        out += std::min(std::max(h, 0.0f), 1.0f) * g_W3[j];
    }

    // Keep network scores well away from mate scores
    int score = static_cast<int>(out);
    return std::max(-20000, std::min(20000, score));
}

int nnueEvaluate(const Board& board) {
    switch (g_H) {
        case 256: return evaluateT<256>(board);
        case 384: return evaluateT<384>(board);
        case 512: return evaluateT<512>(board);
        case 768: return evaluateT<768>(board);
        default:  return evaluateT<0>(board);
    }
}

// Reference for the UCI `evalcheck` command: float weights, no accumulator.
int nnueEvaluateFloat(const Board& board) {
    const int H = g_H;
    std::vector<float> acc[2];
    for (int c = 0; c < 2; ++c) {
        const PerspKey key = perspKey(c, kingSquare(board, c));
        acc[c].assign(g_B1.begin(), g_B1.end());
        for (uint64_t occ = board.occ[2]; occ; occ &= occ - 1) {
            int sq = __builtin_ctzll(occ);
            const float* w = &g_W1[(size_t)featureIndex(c, key, board.squares[sq], sq) * H];
            for (int j = 0; j < H; ++j) acc[c][j] += w[j];
        }
    }
    const int stm = board.whiteToMove ? WHITE : BLACK;
    std::vector<float> in(2 * H);
    for (int j = 0; j < H; ++j) {
        in[j]     = std::min(std::max(acc[stm][j], 0.0f), 1.0f);
        in[H + j] = std::min(std::max(acc[stm ^ 1][j], 0.0f), 1.0f);
    }
    float out = g_B3;
    for (int j = 0; j < L2_SIZE; ++j) {
        float h = g_B2[j];
        for (int i = 0; i < 2 * H; ++i) h += in[i] * g_W2[(size_t)i * L2_SIZE + j];
        out += std::min(std::max(h, 0.0f), 1.0f) * g_W3[j];
    }
    return (int)out;
}
