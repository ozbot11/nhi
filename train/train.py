"""
Train an NNUE network on labelled chess positions.

Usage:
    python train/train.py --data train/data.csv \
                          --out nn.bin \
                          --epochs 30 \
                          --batch 16384

    # 512 wide, 8 king buckets with mirroring (format v3)
    python train/train.py --data train/data_sp4.csv --out nn_big.bin \
                          --hidden 512 --buckets 8 --cache train/sp4_b8.npz

Requires:  pip install torch numpy

    # 384 wide, with attack inputs (format v4)
    python train/train.py --data train/data_sp4.csv --out nn_att.bin \
                          --hidden 384 --attacks --factorizer

Input CSV:  fen,score_cp[,result]  (White's POV; result is 1, 0.5, 0 or empty).
            Files with and without results can be joined. With --result-weight W,
            a row that has one is trained towards (1-W) * score + W * result,
            both as win probabilities.
Output:     nn.bin in the engine's binary format (magic "NNUE", version 2 for
            the plain 256 network, version 3 with king buckets, version 4
            with attack inputs)

Architecture (perspective network, matches src/nnue.cpp):
    features   768 per side: piece type x own/their x square, with the board
               flipped vertically when seen from Black's side. With king
               buckets (v3) the 768 are repeated per bucket, picked by where
               that side's own king stands; with mirroring, a king on files
               e-h flips the board left-right first. With attack inputs (v4)
               the 768 are repeated for the four combinations of "an enemy
               piece attacks it" and "a piece of its own side defends it".
    L1         768*buckets -> H, shared by both sides ("feature transformer")
    input      [L1(side to move), L1(other side)], clamped to [0, 1] -> 2H
    L2         2H -> 32, clamped to [0, 1]
    output     32 -> 1, centipawns for the side to move

FENs become feature indices once, up front, and the dataset stays on the GPU as
int16 tensors. L1 is an EmbeddingBag, which sums the active weight rows instead
of multiplying a mostly-zero input. The weights of the epoch with the best
validation loss are exported.
"""
import argparse
import csv
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Labels are clamped to this range; huge scores (won/lost positions) would
# otherwise dominate the loss.
SCORE_CLAMP = 2000
# The network outputs pawns during training (multiplied by OUT_SCALE to get
# centipawns); the scale is folded into the last layer when exporting, so the
# engine still reads centipawns. Loss is measured after squashing scores to a
# win probability, so a 200cp error matters more near equality than at +1500.
OUT_SCALE = 100.0
SIGMOID_SCALE = 400.0
# Old data files stored mates as ~900000 (or 30000); drop anything this large.
MATE_LIKE = 20000

L2 = 32

# Bucket of the side's own king, indexed by its square as that side sees it
# (rank flipped for Black, and file flipped when mirroring puts it on a-d).
# Rank 1 gets a bucket per square (castled kings, king walks), rank 2 two,
# ranks 3-4 one, ranks 5-8 one.
def _bucket_map(n: int):
    if n == 1:
        return [0] * 64
    if n == 8:
        half = [0, 1, 2, 3,
                4, 4, 5, 5,
                6, 6, 6, 6,
                6, 6, 6, 6,
                7, 7, 7, 7,
                7, 7, 7, 7,
                7, 7, 7, 7,
                7, 7, 7, 7]
    elif n == 4:
        half = [0, 0, 1, 1,
                2, 2, 2, 2] + [3] * 24
    else:
        raise SystemExit(f"unsupported --buckets {n} (use 1, 4 or 8)")
    m = [0] * 64
    for r in range(8):
        for f in range(4):
            m[r * 8 + f] = half[r * 4 + f]
            m[r * 8 + (7 - f)] = half[r * 4 + f]   # files e-h (unused when mirroring)
    return m


class Arch:
    def __init__(self, hidden: int, buckets: int, mirror: bool, attacks: bool = False):
        if attacks and buckets != 1:
            raise SystemExit("--attacks works only without king buckets")
        self.H = hidden
        self.attacks = attacks
        self.NB = buckets
        self.mirror = mirror and buckets > 1
        self.bucket_map = _bucket_map(buckets)
        self.PAD = 768 * (4 if attacks else buckets)   # dummy feature index for padding
        self.version = 4 if attacks else 2 if (buckets == 1 and not self.mirror and hidden == 256) else 3

    def tag(self):
        return (self.H, self.NB, int(self.mirror))


# idx = bucket*768 + type*128 + (own piece ? 0 : 1)*64 + square', square' =
# square seen from that side (rank flipped for Black, file flipped when
# mirroring). Square = rank*8 + file, A1 = 0. Must match src/nnue.cpp.
TYPE = {c: i for i, c in enumerate("pnbrqk")}
MAX_PIECES = 32


def fen_to_features(fen: str, arch: "Arch"):
    """Return (side-to-move features, other-side features, stm_is_white)."""
    parts = fen.split(" ", 2)
    stm_white = parts[1] == "w"
    pieces = []          # (type, is_white, square)
    kings = [0, 0]       # [white, black]
    rank, file = 7, 0
    for c in parts[0]:
        if c == "/":
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            t = TYPE[c.lower()]
            sq = rank * 8 + file
            pieces.append((t, c.isupper(), sq))
            if t == 5:
                kings[0 if c.isupper() else 1] = sq
            file += 1

    def persp(white: bool):
        flip = 0 if white else 56
        k = kings[0 if white else 1] ^ flip
        if arch.mirror and (k & 7) >= 4:
            flip ^= 7
            k ^= 7
        base = arch.bucket_map[k] * 768
        return [base + t * 128 + (0 if pw == white else 1) * 64 + (sq ^ flip)
                for t, pw, sq in pieces]

    fw, fb = persp(True), persp(False)
    if stm_white:
        return fw, fb, True
    return fb, fw, False


def _signed(x: int):
    return x - (1 << 64) if x >> 63 else x


def _shift(x, n: int):
    """Bitboards (int64) shifted by n bits up (n > 0) or down, dropping what
    wraps around the a/h files."""
    dfile = (n + 9) % 8 - 1                      # -1, 0 or +1 files
    keep = {0: 2**64 - 1, 1: 0xFEFEFEFEFEFEFEFE, -1: 0x7F7F7F7F7F7F7F7F}[dfile]
    if n > 0:
        return (x << n) & _signed(keep)
    return (x >> -n) & _signed(keep & ((1 << (64 + n)) - 1))     # >> keeps the sign


def _slide(x, empty, n: int):
    """Squares attacked from x along one direction, up to the first piece."""
    g = x
    for _ in range(6):
        g = g | (_shift(g, n) & empty)
    return _shift(g, n)


def attack_states(idx):
    """For stm features [N,32] (plain 768 indices, 768 = padding): the state of
    each piece, 1 if an enemy piece attacks it + 2 if its own side defends it.
    It is the same from both sides. Pins are ignored, as in attackMaps() in
    src/movegen.cpp."""
    idx = idx.long()
    sq, piece = idx % 64, idx // 64              # piece = type*2 + (0 own, 1 their)
    bits = torch.ones_like(idx) << sq
    bb = torch.zeros(len(idx), 13, dtype=torch.long, device=idx.device)
    bb.scatter_add_(1, piece, bits)              # padding goes to column 12
    empty = ~bb[:, :12].sum(1)
    att = []
    for side in (0, 1):
        pawn, knight, bishop, rook, queen, king = (bb[:, 2 * t + side] for t in range(6))
        up = 8 if side == 0 else -8
        a = _shift(pawn, up - 1) | _shift(pawn, up + 1)
        for n in (8, -8):
            for s in (1, -1):
                a = a | _shift(_shift(_shift(knight, n), n), s) | _shift(_shift(_shift(knight, n), s), s)
        for n in (1, -1, 8, -8):
            a = a | _shift(king, n) | _slide(rook | queen, empty, n)
        for n in (7, 9, -7, -9):
            a = a | _shift(king, n) | _slide(bishop | queen, empty, n)
        att.append(a)
    own, their = att[0][:, None], att[1][:, None]
    is_their = piece % 2 == 1
    attacker, defender = torch.where(is_their, own, their), torch.where(is_their, their, own)
    return ((attacker >> sq) & 1) + 2 * ((defender >> sq) & 1)


def add_attack_states(xs, xn, device, batch: int = 1 << 20):
    """Turn plain features (int16 [N,32]) into attack inputs, in place."""
    for s in range(0, len(xs), batch):
        a, b = xs[s:s + batch].to(device).long(), xn[s:s + batch].to(device).long()
        st, pad = attack_states(a) * 768, a == 768
        xs[s:s + batch] = torch.where(pad, 3072, a + st).to(torch.int16).cpu()
        xn[s:s + batch] = torch.where(pad, 3072, b + st).to(torch.int16).cpu()


def _parse_chunk(job):
    """Worker: parse CSV lines into padded int16 feature arrays."""
    lines, arch_tag = job
    arch = Arch(arch_tag[0], arch_tag[1], bool(arch_tag[2]))
    n = len(lines)
    xs = np.full((n, MAX_PIECES), arch.PAD, dtype=np.int16)
    xn = np.full((n, MAX_PIECES), arch.PAD, dtype=np.int16)
    y = np.empty(n, dtype=np.float32)
    res = np.empty(n, dtype=np.float32)     # NaN = unknown
    k = skipped = 0
    for line in lines:
        fen, sc, r = (line.split(",") + ["", ""])[:3]
        try:
            s = float(sc)
            r = float(r) if r else float("nan")
        except ValueError:
            skipped += 1
            continue
        if not fen or abs(s) >= MATE_LIKE:
            skipped += 1
            continue
        a, b, white = fen_to_features(fen, arch)
        a, b = a[:MAX_PIECES], b[:MAX_PIECES]
        xs[k, :len(a)] = a
        xn[k, :len(b)] = b
        s = max(-SCORE_CLAMP, min(SCORE_CLAMP, s))
        y[k] = s if white else -s
        res[k] = r if white else 1 - r
        k += 1
    return xs[:k], xn[:k], y[:k], res[:k], skipped


def load_dataset(path: str, arch: "Arch", max_rows: int = 0, workers: int = 0,
                 cache: str = ""):
    """Return (stm int16 [N,32], nstm int16 [N,32], score float32 [N,1],
    result float32 [N,1], NaN where unknown), with scores and results converted to the side to move's point of view.

    Parsing runs in parallel worker processes and goes straight into numpy
    arrays (a 30M-row file needs about 4 GB). With --cache, the parsed arrays
    are saved to an .npz file and reused next time (with --max-rows taking the
    first rows of the cache)."""
    import multiprocessing as mp
    import os

    if cache and os.path.exists(cache):
        print(f"Loading cached features from {cache} ...")
        d = np.load(cache)
        # Features depend on buckets and mirroring only, not on the width
        if tuple(int(v) for v in d["arch"])[1:] != arch.tag()[1:]:
            raise SystemExit(f"{cache} was built for a different architecture "
                             f"{tuple(d['arch'])}; delete it or use another --cache")
        n = len(d["y"]) if not max_rows else min(max_rows, len(d["y"]))
        xs = torch.from_numpy(d["xs"][:n])
        xn = torch.from_numpy(d["xn"][:n])
        y = torch.from_numpy(d["y"][:n]).unsqueeze(1)
        # Caches from before the result column hold no results
        res = (torch.from_numpy(d["res"][:n]).unsqueeze(1) if "res" in d.files
               else torch.full_like(y, float("nan")))
        print(f"  {n:,} positions")
        return xs, xn, y, res

    print(f"Loading {path} ...")
    t0 = time.time()
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    CHUNK = 200_000

    def jobs():
        with open(path) as f:
            header = f.readline()
            if not header.startswith("fen"):
                f.seek(0)
            buf, total = [], 0
            for line in f:
                line = line.strip()
                if not line:
                    continue
                buf.append(line)
                total += 1
                if len(buf) == CHUNK:
                    yield (buf, arch.tag())
                    buf = []
                if max_rows and total >= max_rows:
                    break
            if buf:
                yield (buf, arch.tag())

    parts, skipped, done = [], 0, 0
    with mp.Pool(workers) as pool:
        for xs_c, xn_c, y_c, res_c, sk in pool.imap(_parse_chunk, jobs()):
            parts.append((xs_c, xn_c, y_c, res_c))
            skipped += sk
            done += len(y_c) + sk
            if done % 2_000_000 < CHUNK:
                print(f"  {done:,} rows ...", flush=True)
    xs = np.concatenate([p[0] for p in parts])
    xn = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    res = np.concatenate([p[3] for p in parts])
    del parts
    print(f"  {len(y):,} positions loaded ({skipped} mate-like/bad rows skipped) "
          f"in {time.time() - t0:.1f}s")
    if cache:
        np.savez(cache, xs=xs, xn=xn, y=y, res=res, arch=np.array(arch.tag()))
        print(f"  saved feature cache to {cache}")
    return (torch.from_numpy(xs), torch.from_numpy(xn), torch.from_numpy(y).unsqueeze(1),
            torch.from_numpy(res).unsqueeze(1))


class NNUE(nn.Module):
    def __init__(self, arch: "Arch", factorize: bool = True):
        super().__init__()
        H, PAD = arch.H, arch.PAD
        self.PAD = PAD
        # Row PAD exists only so padded slots contribute nothing
        self.ft = nn.EmbeddingBag(PAD + 1, H, mode="sum", padding_idx=PAD)
        self.ft_bias = nn.Parameter(torch.zeros(H))
        self.l2 = nn.Linear(2 * H, L2)
        self.out = nn.Linear(L2, 1)
        # Factorizer (training only): with king buckets or attack states (called
        # buckets below), every feature also gets a weight row shared by all buckets, so what a piece on a square
        # means in general is learned from all positions, and the bucket rows
        # only learn the king-dependent corrections. At export the shared row
        # is added into each bucket's row, so the engine never sees it.
        self.factorize = factorize and arch.PAD > 768
        nn.init.normal_(self.ft.weight, std=0.01 if self.factorize else 0.05)
        if self.factorize:
            self.ft_f = nn.EmbeddingBag(769, H, mode="sum", padding_idx=768)
            nn.init.normal_(self.ft_f.weight, std=0.05)
            with torch.no_grad():
                self.ft_f.weight[768].zero_()
        with torch.no_grad():
            self.ft.weight[PAD].zero_()

    def transform(self, idx):
        idx = idx.long()
        a = self.ft(idx)
        if self.factorize:
            fidx = torch.where(idx == self.PAD, torch.full_like(idx, 768), idx % 768)
            a = a + self.ft_f(fidx)
        return a + self.ft_bias

    def merged_ft_weight(self):
        """Bucket rows with the factorizer folded in: [NB*768][H]."""
        w = self.ft.weight[:self.PAD]
        if self.factorize:
            nb = self.PAD // 768
            w = w + self.ft_f.weight[:768].repeat(nb, 1)
        return w

    def forward(self, stm_idx, nstm_idx):
        a = self.transform(stm_idx)
        b = self.transform(nstm_idx)
        x = torch.clamp(torch.cat([a, b], dim=1), 0.0, 1.0)
        x = torch.clamp(self.l2(x), 0.0, 1.0)
        return self.out(x)


def export_nnue(state: dict, path: str, arch: "Arch"):
    """
    Binary layout (little-endian):
      magic[4]  'N','N','U','E'
      u32       version (2, 3 with buckets/mirroring/other widths, 4 with attacks)
      u32       H
      v4 only:  u32 4 (attack states, the NB below)
      v3 only:  u32 NB, u32 mirror, i32 bucket_map[64]
      f32       W1[NB*768][H]   feature transformer rows
      f32       B1[H]
      f32       W2[2H][32]      input-major
      f32       B2[32]
      f32       W3[32]          (OUT_SCALE folded in)
      f32       B3              (OUT_SCALE folded in)
    """
    f32 = lambda t: t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()
    W1 = state["ft.merged"]                       # [NB*768][H], factorizer folded in
    B1 = state["ft_bias"]
    W2 = state["l2.weight"].T                     # PyTorch [32][2H] -> [2H][32]
    B2 = state["l2.bias"]
    W3 = state["out.weight"].squeeze(0) * OUT_SCALE
    B3 = state["out.bias"] * OUT_SCALE

    with open(path, "wb") as f:
        f.write(b"NNUE")
        f.write(struct.pack("<II", arch.version, arch.H))
        if arch.version == 3:
            f.write(struct.pack("<II", arch.NB, int(arch.mirror)))
            f.write(struct.pack("<64i", *arch.bucket_map))
        if arch.version == 4:
            f.write(struct.pack("<I", 4))
        for t in (W1, B1, W2, B2, W3):
            f.write(f32(t))
        f.write(struct.pack("<f", B3.item()))
    print(f"Exported model to {path} (format v{arch.version}, H={arch.H}, "
          f"buckets={arch.NB}, mirror={arch.mirror})")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    arch = Arch(args.hidden, args.buckets, not args.no_mirror, args.attacks)
    print(f"Network: H={arch.H}, king buckets={arch.NB}, mirror={arch.mirror}, "
          f"attack inputs={arch.attacks}, format v{arch.version}")
    xs_all, xn_all, y_all, res_all = load_dataset(args.data, arch, max_rows=args.max_rows,
                                         workers=args.workers, cache=args.cache)
    if arch.attacks:
        t0 = time.time()
        add_attack_states(xs_all, xn_all, device)
        print(f"  attack states added in {time.time() - t0:.1f}s")
    n = len(y_all)
    if n < 10:
        raise SystemExit("Not enough positions to train on.")
    # The training target: a win probability from the score, mixed with the
    # game's result where it is known
    t_all = torch.sigmoid(y_all / SIGMOID_SCALE)
    if args.result_weight > 0:
        known = ~torch.isnan(res_all)
        print(f"  {known.sum().item():,} positions have a game result, weight {args.result_weight}")
        t_all = torch.where(known, torch.lerp(t_all, res_all, args.result_weight), t_all)
    del res_all

    g = torch.Generator().manual_seed(0)
    if args.val_split == "blocks":
        # generate.py writes each game's rows together, so holding out blocks
        # of consecutive rows keeps most validation games out of training. It
        # reduces leakage but does not rule it out: a game that crosses a block
        # boundary has rows on both sides, and games can share positions. A random row split leaks nearly every game
        # and flatters a network that memorises them.
        B = 4096
        n_blocks = (n + B - 1) // B
        n_vb = max(1, int(n_blocks * args.val_frac))
        bperm = torch.randperm(n_blocks, generator=g)
        is_val = torch.zeros(n, dtype=torch.bool)
        for b in bperm[:n_vb].tolist():
            is_val[b * B:(b + 1) * B] = True
        idx = torch.arange(n)
        va, tr = idx[is_val], idx[~is_val]
        n_val = len(va)
    else:
        perm = torch.randperm(n, generator=g)
        n_val = max(1, int(n * args.val_frac))
        va, tr = perm[:n_val], perm[n_val:]
    xs_tr, xn_tr, y_tr = xs_all[tr].to(device), xn_all[tr].to(device), y_all[tr].to(device)
    xs_va, xn_va, y_va = xs_all[va].to(device), xn_all[va].to(device), y_all[va].to(device)
    t_tr, t_va = t_all[tr].to(device), t_all[va].to(device)
    n_tr = len(y_tr)
    print(f"  train={n_tr:,}  validation={n_val:,}")

    model = NNUE(arch, factorize=args.factorizer).to(device)
    if model.factorize:
        print("  factorizer on (shared rows folded into the buckets at export)")
    # Start the output at the average label and the L2 units in the middle of
    # their [0, 1] range. Without this, the first steps push every L2 unit to
    # 0 or past 1, where the clamp has no gradient, and the net collapses to a
    # constant output.
    with torch.no_grad():
        model.out.bias.fill_(y_tr.mean().item() / OUT_SCALE)
        model.l2.bias.fill_(0.5)
    if args.wd > 0:
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mse = nn.MSELoss()

    def loss_fn(pred_cp, target):
        return mse(torch.sigmoid(pred_cp / SIGMOID_SCALE), target)

    def evaluate_val():
        """Returns (loss, typical error in centipawns) on the held-out set."""
        model.eval()
        total, total_cp = 0.0, 0.0
        with torch.no_grad():
            for s in range(0, n_val, args.batch):
                e = s + args.batch
                pred = model(xs_va[s:e], xn_va[s:e]) * OUT_SCALE
                yb = y_va[s:e]
                total += loss_fn(pred, t_va[s:e]).item() * len(yb)
                total_cp += mse(pred, yb).item() * len(yb)
        return total / n_val, (total_cp / n_val) ** 0.5

    best_val, best_state = float("inf"), None
    print(f"\nTraining for {args.epochs} epochs, batch={args.batch}, lr={args.lr}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        order = torch.randperm(n_tr, device=device)
        total_loss = 0.0
        for s in range(0, n_tr, args.batch):
            bi = order[s:s + args.batch]
            loss = loss_fn(model(xs_tr[bi], xn_tr[bi]) * OUT_SCALE, t_tr[bi])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bi)
        scheduler.step()
        val, val_cp = evaluate_val()
        mark = ""
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_state["ft.merged"] = model.merged_ft_weight().detach().clone()
            mark = "  *best"
        print(f"  Epoch {epoch:3d}/{args.epochs}  train_loss={total_loss / n_tr:.5f}  "
              f"val_loss={val:.5f}  val_err={val_cp:6.1f}cp  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"{time.time() - t0:.1f}s{mark}", flush=True)

    export_nnue(best_state, args.out, arch)
    if args.save_pt:
        torch.save({"state": best_state, "arch": arch.tag(),
                    "factorize": model.factorize}, args.out + ".pt")
        print(f"Saved PyTorch weights to {args.out}.pt")


def main():
    parser = argparse.ArgumentParser(description="Train NNUE from labelled positions")
    parser.add_argument("--data",     default="train/data.csv")
    parser.add_argument("--out",      default="nn.bin")
    parser.add_argument("--epochs",   type=int,   default=30)
    parser.add_argument("--batch",    type=int,   default=16384)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--val-frac", type=float, default=0.02,
                        help="Fraction of positions held out for validation")
    parser.add_argument("--max-rows", type=int,   default=0,
                        help="Limit dataset size (0 = no limit)")
    parser.add_argument("--hidden",   type=int,   default=256,
                        help="L1 width per perspective (multiple of 32, at most 1024)")
    parser.add_argument("--buckets",  type=int,   default=1, choices=[1, 4, 8],
                        help="King buckets (1 = none)")
    parser.add_argument("--no-mirror", action="store_true",
                        help="With buckets, don't mirror kings on files e-h")
    parser.add_argument("--attacks", action="store_true",
                        help="Also tell the network which pieces are attacked and defended "
                             "(format v4, no king buckets)")
    parser.add_argument("--factorizer", action="store_true",
                        help="With buckets or --attacks, also train rows shared by all of them "
                             "(folded in at export)")
    parser.add_argument("--val-split", choices=["blocks", "random"], default="blocks",
                        help="blocks: hold out runs of consecutive rows (most games whole); "
                             "random: individual rows (older behaviour)")
    parser.add_argument("--result-weight", type=float, default=0.0,
                        help="How much the game result counts against the score, 0 to 1 "
                             "(validation losses compare only at the same weight)")
    parser.add_argument("--wd",       type=float, default=0.0,
                        help="AdamW weight decay (0 = plain Adam)")
    parser.add_argument("--save-pt",  action="store_true",
                        help="Also save the best weights as OUT.pt")
    parser.add_argument("--workers",  type=int,   default=0,
                        help="Parser processes (0 = CPU count - 2)")
    parser.add_argument("--cache",    default="",
                        help="Save/load parsed features in this .npz file")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
