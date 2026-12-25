#include "uci.h"
#include "book.h"
#include "nnue.h"
#include "eval.h"
#include "movegen.h"
#include "search.h"
#include "tt.h"
#include "tune.h"
#include "perft.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <chrono>
#include <deque>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static std::vector<std::pair<int,int>> g_gameMoves;
static const char* const ENGINE_NAME   = "Nhi 1.0";
static const char* const ENGINE_AUTHOR = "ozbot11";

// EvalFile value that stands for the network built into the binary
static const char* const EMBEDDED_NET = "<built-in>";

static bool g_ownBook = true;
static int  g_moveOverhead = 30;   // ms kept back on the clock for GUI and OS delays

// Input thread
// Commands are read on their own thread, so that "stop", "quit" and "isready"
// work during a search. All other commands wait in a queue for the main thread.
namespace {
class CommandReader {
public:
    CommandReader() : thread_([this] { read(); }) {}
    ~CommandReader() { thread_.join(); }

    std::string next() {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return !queue_.empty(); });
        std::string line = std::move(queue_.front());
        queue_.pop_front();
        return line;
    }

    // Called by the main thread around every "go"
    void searchStarts()   { setSearchNumber(++started_); }
    void searchFinished() { setSearchNumber(UNNUMBERED_SEARCH); finished_ = started_; }

private:
    void read() {
        uint64_t searches = 0;       // "go" commands read so far
        bool     infinite = false;   // the last one was "go infinite"
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream ss(line);
            std::string cmd;
            if (!(ss >> cmd)) continue;

            if (cmd == "stop") {
                stopSearch(searches);
                continue;
            }
            if (cmd == "isready" && finished_ < searches) {
                std::cout << "readyok\n" << std::flush;
                continue;
            }
            if (cmd == "go") {
                ++searches;
                infinite = false;
                for (std::string t; ss >> t;) infinite |= (t == "infinite");
            }
            const bool quit = (cmd == "quit" || cmd == "exit");
            if (quit) stopSearch(searches);
            push(line);
            if (quit) return;
        }
        // End of input: let a limited search finish, but nobody can stop an
        // infinite one any more.
        if (infinite) stopSearch(searches);
        push("quit");
    }

    void push(const std::string& line) {
        { std::lock_guard<std::mutex> lock(mutex_); queue_.push_back(line); }
        ready_.notify_one();
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> queue_;
    uint64_t started_ = 0;                 // main thread only
    std::atomic<uint64_t> finished_{0};
    std::thread thread_;                   // last, so it starts after the rest exists
};
}

std::string moveToString(const Move& m) {
    char buf[6] = {};
    buf[0] = 'a' + fileOf(m.from);
    buf[1] = '1' + rankOf(m.from);
    buf[2] = 'a' + fileOf(m.to);
    buf[3] = '1' + rankOf(m.to);
    if (m.promotion != EMPTY) {
        static const char promoChar[] = ".pnbrqkpnbrqk";   // indexed by Piece: WP..WK = 1..6, BP..BK = 7..12
        buf[4] = promoChar[m.promotion];
        buf[5] = '\0';
    } else {
        buf[4] = '\0';
    }
    return std::string(buf);
}

Move stringToMove(Board& board, const std::string& s) {
    if (s.size() < 4) return NULL_MOVE;

    int fromFile = s[0] - 'a';
    int fromRank = s[1] - '1';
    int toFile   = s[2] - 'a';
    int toRank   = s[3] - '1';

    if (fromFile < 0 || fromFile > 7 || fromRank < 0 || fromRank > 7 ||
        toFile   < 0 || toFile   > 7 || toRank   < 0 || toRank   > 7)
        return NULL_MOVE;

    int from = makeSquare(fromRank, fromFile);
    int to   = makeSquare(toRank,   toFile);

    Piece promo = EMPTY;
    if (s.size() >= 5) {
        bool white = board.whiteToMove;
        switch (s[4]) {
            case 'q': promo = white ? WQ : BQ; break;
            case 'r': promo = white ? WR : BR; break;
            case 'b': promo = white ? WB : BB; break;
            case 'n': promo = white ? WN : BN; break;
        }
    }

    MoveList moves = generateMoves(board);
    for (const Move& m : moves) {
        if (m.from == from && m.to == to && m.promotion == promo)
            return m;
    }
    return NULL_MOVE;
}

static void handlePosition(Board& board, const std::string& line) {
    g_gameMoves.clear();

    std::istringstream ss(line);
    std::string token;
    ss >> token;  // "position"

    ss >> token;
    if (token == "startpos") {
        board.reset();
        ss >> token;  // might be "moves" or eof
    } else if (token == "fen") {
        std::string fen;
        while (ss >> token && token != "moves") {
            if (!fen.empty()) fen += ' ';
            fen += token;
        }
        board.loadFEN(fen);
    }

    if (token == "moves") {
        while (ss >> token) {
            Move m = stringToMove(board, token);
            if (!m.isNull()) {
                g_gameMoves.emplace_back((int)m.from, (int)m.to);
                board.makeMove(m);
            }
        }
    }
}

static void handleGo(Board& board, const std::string& line) {
    std::istringstream ss(line);
    std::string token;
    ss >> token;  // "go"

    int depth       = -1;   // -1 = not given
    int movetime    = -1;
    int wtime       = -1, btime = -1;
    int winc        = 0,  binc  = 0;
    int movestogo   = 0;    // 0 = the rest of the game on this clock
    bool infinite   = false;
    bool perftMode  = false;
    int perftDepth  = 1;

    while (ss >> token) {
        if      (token == "depth")    { ss >> depth; }
        else if (token == "movetime") { ss >> movetime; }
        else if (token == "wtime")    { ss >> wtime; }
        else if (token == "btime")    { ss >> btime; }
        else if (token == "winc")     { ss >> winc; }
        else if (token == "binc")     { ss >> binc; }
        else if (token == "movestogo") { ss >> movestogo; }
        else if (token == "infinite") { infinite = true; }
        else if (token == "perft")    { perftMode = true; ss >> perftDepth; }
    }

    if (perftMode) {
        uint64_t nodes = perft(board, perftDepth);
        std::cout << "nodes " << nodes << "\n";
        return;
    }

    // Time management: a soft limit (don't start another iteration) of 1/25 of
    // the remaining time plus most of the increment, and a hard limit (abort the
    // search) of up to 4x that, never more than a quarter of the clock. With
    // fewer than 25 moves to the next time control, the clock is split between
    // those moves instead, with one move's share left over as a reserve. The
    // overhead is then set aside for every move still to play, not just this one.
    int timeLimit = movetime;
    int softLimit = -1;
    if (timeLimit < 0) {
        int myTime = board.whiteToMove ? wtime : btime;
        int myInc  = board.whiteToMove ? winc  : binc;
        if (myTime > 0) {
            const int moves = movestogo > 0 ? std::min(movestogo + 1, 25) : 25;
            const int share = movestogo > 0 ? std::min(movestogo + 1, 4) : 4;
            int usable = myTime;
            if (movestogo > 0) {
                const long long reserve = (long long)g_moveOverhead * (std::min(movestogo, 100) + 2);
                usable = (int)std::max<long long>(myTime - reserve, myTime / 2);
            }
            softLimit = usable / moves + myInc * 3 / 4;
            timeLimit = std::min(softLimit * 4, usable / share + myInc);
            timeLimit = std::max(1, std::min(timeLimit, myTime - g_moveOverhead));
            softLimit = std::min(softLimit, timeLimit);
        }
    }

    // Depth: explicit "go depth N" wins. With a time limit, search as deep as
    // time allows; with neither, fall back to a fixed depth of 6.
    // "go infinite" ignores every limit and runs until "stop".
    if (infinite) { depth = 64; timeLimit = softLimit = -1; }
    if (depth <= 0) depth = (timeLimit >= 0) ? 64 : 6;

    // Book move, unless it would repeat a position or replay or reverse one of
    // the last six game moves
    Move best = (g_ownBook && !infinite) ? bookProbe(board) : NULL_MOVE;
    if (!best.isNull()) {
        board.makeMove(best);
        uint64_t newHash = board.zobristHash;
        board.undoMove();

        bool wouldRepeat = false;
        for (const auto& u : board.history) {
            if (u.zobristHash == newHash) { wouldRepeat = true; break; }
        }

        if (!wouldRepeat) {
            int sz = (int)g_gameMoves.size();
            for (int back = 1; back <= 6 && back <= sz; ++back) {
                auto [pfrom, pto] = g_gameMoves[sz - back];
                bool isReversal = ((int)best.from == pto   && (int)best.to == pfrom);
                bool isSameMove = ((int)best.from == pfrom && (int)best.to == pto);
                if (isReversal || isSameMove) { wouldRepeat = true; break; }
            }
        }

        if (!wouldRepeat) {
            std::cout << "bestmove " << moveToString(best) << "\n";
            return;
        }
    }

    setGameMoves(g_gameMoves);
    best = iterativeDeepening(board, depth, timeLimit, softLimit);
    // UCI: no bestmove for "go infinite" before "stop", even if the search has
    // nothing left to do (a mate was found, or the maximum depth was reached).
    while (infinite && !searchStopped())
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::cout << "bestmove " << moveToString(best) << "\n";
}

static const char* BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bqkbnr/1pppp1pp/p1n5/6p1/8/2NP4/PPP1PPPP/1R1QKBNR w Kkq - 0 5",
    "8/2p5/1p2pk2/6R1/p5Bp/4P2P/6PK/2r5 w - - 1 37",
    "r1b2rk1/p2n1ppp/2p5/q3p3/P1PPp3/4Q1P1/3NNPBP/R3K2R b KQ - 3 19",
    "3kn3/7Q/1P4P1/4P1rP/4b3/8/4K3/8 w - - 5 46",
    "r2q2kr/pp3pp1/2bp1n1p/2p1pB2/n3P2P/3PNQP1/PPPNRP2/4R1K1 w - - 14 25",
    "2kr1b1r/1ppbnpp1/p3p2p/4P3/1PB1q3/PRQ1PN2/3P2PP/2B1K2R w K - 5 16",
    "5k2/8/p7/6P1/b3BK2/2B5/P7/8 w - - 5 46",
    "4r1k1/1p3p1p/p5p1/3r1bP1/2nN1B2/2P3R1/P4P1P/2R3K1 b - - 8 29",
    "4r2k/Qpq3bp/2ppb1p1/5p2/1pP2P2/1P2PB2/3P2PP/3R3K w - - 4 25",
    "2rb2k1/1p5p/p3p1pP/3pP3/b7/2PBB1K1/PP1R1PP1/8 b - - 8 31",
    "r1bq1bkr/p1p1n1p1/1pnp1p2/4p2B/4P2p/1PNP1Q1P/P1PBNPP1/2KR3R b - - 3 11",
    "1k3b1r/pp1rp3/2p1q3/2B1Pp1p/P1Pp1Pp1/3P4/1RP1Q1PP/1R4K1 b - - 2 25",
    "r1r3k1/bp1n1p1p/p1n1b1pP/4p3/QP1qP3/2NP1P2/PR1B2P1/4KBNR w K - 9 18",
    "5r1k/Rp3q1p/3p1prQ/8/4pP2/1P2R3/1B4P1/6K1 w - - 1 35",
    "1rb1kbnr/pppp1p2/6np/3P2p1/3P4/8/PPPBNPPP/R3KB1R b KQk - 2 10",
    "8/1p3k2/p4npp/B3Rb2/8/1P1r4/PK4BP/8 b - - 1 50",
    "6k1/5pp1/5b1p/4p3/2NnP1BP/6P1/r4PK1/1r6 w - - 2 51",
    "r1bqkb2/1ppp1npr/2n3N1/pN2p2p/P3PB2/3Q3P/1PP2PP1/R3KB1R w KQq - 0 13",
    "2r5/Qpk3p1/p1q4p/2Bb1R2/3Pp2P/2P1P3/P5PK/8 b - - 9 44",
    "r4bk1/3p1p2/2bnp1p1/2p4p/p7/P3PN1P/1qB2PP1/R2Q1RK1 b - - 5 36",
    "2rk1b1r/ppp1pp2/3q1n2/3p1b1p/1n1P4/PBN1PpP1/1PP1QN1P/R1B1K1R1 w Q - 0 14",
    "r1b1kbr1/1p1pnp1p/pqn2B2/2p1P3/7P/2N5/PPPQPPP1/R3KBNR w KQq - 7 9",
    "1nbqkb1r/1p1pppp1/r7/p1p4p/2P1P1n1/2N2N2/PP1PB1PP/R1BQK2R w KQk - 0 9",
    "8/3k4/6pp/4R3/5K2/6P1/1P4b1/8 w - - 0 55",
    "r7/ppp2ppp/3k3r/4p3/2R1P3/P2P4/1P2KPPP/5R2 w - - 2 27",
    "6k1/6pp/3K1p2/8/5P2/4r3/2R5/8 b - - 0 47",
    "4k3/3n1p2/1n2p3/3p4/p2P2r1/P4N2/3N1P2/R4K2 b - - 0 38",
    "r2q1rk1/p4n1p/1ppbbpp1/n2pp3/8/2NPPNP1/PPPB1PBP/R3QRK1 w - - 0 14",
    "r1bqkbnr/1p2pppp/p1n5/2pp4/4PP2/3P3N/PPP3PP/RNBQKB1R w KQkq - 0 5",
    "r2qk2r/pp3p1p/2p3n1/1Nbpp1P1/5p2/5B2/PPP1P2P/R1BQ1R1K b kq - 0 14",
    "r1b1kb1r/2p3pp/P4p1n/1pn1p3/3q2P1/4P2P/PN1P1P1R/R1BQKBN1 b Qkq - 0 13",
    "8/4R3/3r1pk1/ppr3p1/2n5/6P1/P3PPK1/2B4R w - - 2 51",
    "2r5/7p/5ppk/pp6/3nR3/3P2P1/PP3P1P/R5K1 b - - 1 35",
    "5r2/1pp4k/p3P2p/6pQ/8/P1P2RK1/1P6/3q4 w - - 0 58",
    "r1b3rk/pppqbp2/1n2p2p/1P1pPn1P/3P1PQ1/2NB2N1/P1P2BP1/KR5R w - - 1 24",
    "4r3/pp1N3p/2r2pk1/3Rp3/6P1/P3N1K1/1PP3P1/8 b - - 2 32",
    "r1b1k2r/p1np3p/2pbpp2/q4p2/1p1P4/1Q1BPP1N/PPP3PP/R2N1R1K b kq - 5 13",
    "2k3rr/2p2p2/2ppp3/8/4P2p/3PKN2/PP3N2/R7 b - - 0 25",
};

// nn.bin in the working directory wins over the built-in network, so that
// another network can be tested without a rebuild. Returns what was loaded.
static const char* loadDefaultNet() {
    if (nnueLoad("nn.bin")) return "nn.bin";
    return nnueLoadEmbedded() ? EMBEDDED_NET : nullptr;
}

void runBench(int depth) {
    if (depth <= 0) depth = 10;
    if (!nnueLoaded()) loadDefaultNet();
    setSearchSilent(true);
    uint64_t total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        Board board;
        board.loadFEN(fen);
        clearSearchState();
        setGameMoves({});
        iterativeDeepening(board, depth, -1);
        total += lastSearchNodes();
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    setSearchSilent(false);
    std::cout << "bench depth " << depth << " (" << (nnueLoaded() ? "nnue" : "handcrafted") << ")\n"
              << total << " nodes " << (ms > 0 ? total * 1000 / ms : total) << " nps "
              << ms << " ms\n";
}

void runEvalCheck(int games) {
    if (!nnueLoaded()) { std::cout << "evalcheck: no network loaded\n"; return; }
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    long n = 0, big = 0;
    double sumDiff = 0;
    int maxDiff = 0;
    for (int g = 0; g < games; ++g) {
        Board board;
        board.reset();
        for (int ply = 0; ply < 120; ++ply) {
            auto moves = generateMoves(board);
            if (moves.empty()) break;
            board.makeMove(moves[next() % moves.size()]);
            int a = nnueEvaluate(board), b = nnueEvaluateFloat(board);
            if (std::abs(b) >= 20000) continue;
            int d = std::abs(a - b);
            sumDiff += d; ++n;
            maxDiff = std::max(maxDiff, d);
            if (d > 20) ++big;
            // Sometimes take moves back, so stale stack entries get reused
            if (ply > 4 && next() % 4 == 0) { board.undoMove(); board.undoMove(); ply -= 2; }
        }
    }
    std::cout << "evalcheck " << n << " positions  mean diff "
              << (n ? sumDiff / n : 0) << " cp  max diff " << maxDiff
              << " cp  over 20cp: " << big << "\n";
}

void uciLoop() {
    Board board;
    board.reset();

    // The files are looked up in the working directory
    if (bookLoad("book.bin"))
        std::cerr << "info string Book loaded: book.bin\n";
    else
        std::cerr << "info string No book found, playing without book\n";

    const char* const defaultNet = loadDefaultNet();
    if (defaultNet)
        std::cerr << "info string NNUE loaded: " << defaultNet << "\n";
    else
        std::cerr << "info string No NNUE found, using handcrafted eval\n";

    CommandReader input;
    for (;;) {
        const std::string line = input.next();
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name " << ENGINE_NAME << "\n";
            std::cout << "id author " << ENGINE_AUTHOR << "\n";
            std::cout << "option name OwnBook type check default true\n";
            std::cout << "option name UseNNUE type check default true\n";
            std::cout << "option name EvalFile type string default " << (defaultNet ? defaultNet : "nn.bin") << "\n";
            std::cout << "option name Threads type spin default 1 min 1 max 256\n";
            std::cout << "option name Hash type spin default 16 min 1 max 65536\n";
            std::cout << "option name Move Overhead type spin default 30 min 0 max 5000\n";
#ifdef TUNE
            tunePrintOptions();
#endif
            std::cout << "uciok\n";
        } else if (cmd == "isready") {
            std::cout << "readyok\n";
        } else if (cmd == "ucinewgame") {
            board.reset();
            clearSearchState();
        } else if (cmd == "position") {
            handlePosition(board, line);
        } else if (cmd == "go") {
            input.searchStarts();
            handleGo(board, line);
            std::cout.flush();
            input.searchFinished();
        } else if (cmd == "setoption") {
            // "setoption name X value Y"; only the name may contain spaces
            std::string tok, name, value;
            ss >> tok;
            while (ss >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
            ss >> value;
            if (name == "OwnBook") g_ownBook = (value == "true");
            else if (name == "UseNNUE") nnueSetEnabled(value == "true");
            else if (name == "EvalFile") {
                if (value == EMBEDDED_NET ? nnueLoadEmbedded() : nnueLoad(value))
                    std::cout << "info string NNUE loaded: " << value << "\n";
                else
                    std::cout << "info string could not load " << value << "\n";
            } else if (name == "Threads") {
                setSearchThreads(std::max(1, std::min(256, std::atoi(value.c_str()))));
            } else if (name == "Move Overhead") {
                g_moveOverhead = std::max(0, std::min(5000, std::atoi(value.c_str())));
            } else if (name == "Hash") {
                if (!TT::resize(std::max(1, std::min(65536, std::atoi(value.c_str())))))
                    std::cout << "info string not enough memory for Hash " << value << "\n";
            }
#ifdef TUNE
            else tuneSet(name, std::atoi(value.c_str()));
#endif
        } else if (cmd == "eval") {
            std::cout << "eval " << evaluate(board)
                      << (nnueLoaded() ? " (nnue)" : " (handcrafted)") << "\n";
        } else if (cmd == "evalcheck") {
            // Random games: incremental int16 eval against nnueEvaluateFloat
            int games = 200;
            ss >> games;
            runEvalCheck(games);
        } else if (cmd == "display" || cmd == "d") {
            board.display();
        } else if (cmd == "bench") {
            int d = 0;
            ss >> d;
            runBench(d);
        } else if (cmd == "perft") {
            int d = 5;
            ss >> d;
            runPerftSuite();
        } else if (cmd == "quit" || cmd == "exit") {
            break;
        }

        std::cout.flush();
    }
}
