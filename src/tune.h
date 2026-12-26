#pragma once

// Search constants that scripts/spsa.py can tune: name, value, lowest and highest
// value to try, and step (how far apart the tuner's two versions are at the end).
// A normal build compiles them in as constants. With -DTUNE=ON in CMake each one
// is a UCI option instead.
#define SEARCH_PARAMS(X) \
    X(AspDelta,     25,   8,    60,    4)    /* aspiration window, half width in cp */ \
    X(RfpMargin,    79,   30,   160,   10)   /* reverse futility pruning, per depth */ \
    X(RazorBase,    52,   0,    400,   40)   \
    X(RazorMul,     231,  100,  450,   30)   /* per depth */ \
    X(NmpBase,      3029, 1536, 5120,  300)  /* null move reduction, in 1/1024 plies */ \
    X(NmpDepth,     349,  150,  600,   40)   /* same, per depth */ \
    X(LmrBase,      85,   0,    200,   15)   /* late move reductions, in 1/100 */ \
    X(LmrDiv,       208,  130,  400,   20)   \
    X(LmrHist,      7271, 3000, 16384, 1000) /* history worth one ply */ \
    X(LmpBase,      433,  0,    900,   80)   /* late move pruning, in 1/100 moves */ \
    X(LmpMul,       101,  40,   220,   12)   /* same, times depth squared */ \
    X(FutBase,      97,   0,    300,   25)   \
    X(FutMul,       98,   40,   200,   12)   /* per depth */ \
    X(SeeQuiet,     51,   10,   120,   8)    /* material a move may lose, per depth */ \
    X(SeeCapture,   91,   30,   200,   12)   \
    X(SingMargin,   31,   8,    80,    6)    /* singular extensions, 1/16 cp per depth */ \
    X(DoubleMargin, 20,   0,    80,    6)    /* extra margin for two plies, in cp */ \
    X(CorrWeight,   16,   4,    40,    3)    /* correction history, highest weight */ \
    X(HistBonusMax, 1569, 500,  3500,  200)  \
    X(HistBonusMul, 174,  50,   350,   20)   /* per depth */

namespace Tune {
#ifdef TUNE
#define X(name, value, lo, hi, step) extern int name;
#else
#define X(name, value, lo, hi, step) constexpr int name = value;
#endif
SEARCH_PARAMS(X)
#undef X
}

#ifdef TUNE
#include <string>
void tunePrintOptions();                               // as UCI "option" lines
bool tuneSet(const std::string& name, int value);      // false: no such constant
#endif
