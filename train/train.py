"""
train.py — Train an NNUE network on labelled chess positions.

Usage:
    python train/train.py --data train/data.csv \
                          --out nn.bin \
                          --epochs 30 \
                          --batch 16384

Requires:  pip install torch numpy

Input CSV:  fen,score_cp  (White's POV centipawns)
Output:     nn.bin in the engine's binary format (magic "NNUE", version 2)

Architecture (perspective network, matches src/nnue.cpp):
    features   768 per side: piece type x own/their x square, with the board
               flipped vertically when seen from Black's side
    L1         768 -> 256, shared by both sides ("feature transformer")
    input      [L1(side to move), L1(other side)], clamped to [0, 1] -> 512
    L2         512 -> 32, clamped to [0, 1]
    output     32 -> 1, centipawns for the side to move

Speed: every FEN is turned into feature indices once, up front, and the whole
dataset lives on the GPU as small integer tensors. L1 is an EmbeddingBag, which
sums the ~32 active weight rows directly instead of multiplying a mostly-zero
768-wide input. A slice of the data is held out to report validation loss
each epoch, and the weights with the best validation loss are exported.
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

H = 256          # L1 size per perspective (must match nnue.cpp)
L2 = 32
NET_VERSION = 2

# ── Feature encoding ──────────────────────────────────────────────────────────
# idx = type*128 + (own piece ? 0 : 1)*64 + square', square' = square seen from
# that side (rank flipped for Black). Square = rank*8 + file, A1 = 0.
TYPE = {c: i for i, c in enumerate("pnbrqk")}
MAX_PIECES = 32
PAD = 768  # dummy feature index for padding (its weight row is ignored)


def fen_to_features(fen: str):
    """Return (side-to-move features, other-side features, stm_is_white)."""
    parts = fen.split(" ", 2)
    stm_white = parts[1] == "w"
    own_w, own_b = [], []  # features from White's and from Black's perspective
    rank, file = 7, 0
    for c in parts[0]:
        if c == "/":
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            t = TYPE[c.lower()]
            white_piece = c.isupper()
            sq = rank * 8 + file
            own_w.append(t * 128 + (0 if white_piece else 1) * 64 + sq)
            own_b.append(t * 128 + (1 if white_piece else 0) * 64 + (sq ^ 56))
            file += 1
    if stm_white:
        return own_w, own_b, True
    return own_b, own_w, False


def pad(f):
    f = f[:MAX_PIECES]
    return f + [PAD] * (MAX_PIECES - len(f))


def load_dataset(path: str, max_rows: int = 0):
    """Return (stm int16 [N,32], nstm int16 [N,32], score float32 [N,1]),
    with scores converted to the side to move's point of view."""
    print(f"Loading {path} ...")
    t0 = time.time()
    stm, nstm, scores = [], [], []
    skipped = 0
    with open(path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if max_rows and i >= max_rows:
                break
            s = float(row["score_cp"])  # White's point of view
            if abs(s) >= MATE_LIKE:
                skipped += 1
                continue
            a, b, white = fen_to_features(row["fen"])
            stm.append(pad(a))
            nstm.append(pad(b))
            s = max(-SCORE_CLAMP, min(SCORE_CLAMP, s))
            scores.append(s if white else -s)
            if (i + 1) % 1_000_000 == 0:
                print(f"  {i + 1:,} rows ...", flush=True)
    xs = torch.from_numpy(np.asarray(stm, dtype=np.int16))
    xn = torch.from_numpy(np.asarray(nstm, dtype=np.int16))
    y = torch.from_numpy(np.asarray(scores, dtype=np.float32)).unsqueeze(1)
    print(f"  {len(scores):,} positions loaded ({skipped} mate-like rows skipped) "
          f"in {time.time() - t0:.1f}s")
    return xs, xn, y


# ── Model ─────────────────────────────────────────────────────────────────────
class NNUE(nn.Module):
    def __init__(self):
        super().__init__()
        # Row PAD exists only so padded slots contribute nothing
        self.ft = nn.EmbeddingBag(PAD + 1, H, mode="sum", padding_idx=PAD)
        self.ft_bias = nn.Parameter(torch.zeros(H))
        self.l2 = nn.Linear(2 * H, L2)
        self.out = nn.Linear(L2, 1)
        nn.init.normal_(self.ft.weight, std=0.05)
        with torch.no_grad():
            self.ft.weight[PAD].zero_()

    def forward(self, stm_idx, nstm_idx):
        a = self.ft(stm_idx.long()) + self.ft_bias
        b = self.ft(nstm_idx.long()) + self.ft_bias
        x = torch.clamp(torch.cat([a, b], dim=1), 0.0, 1.0)
        x = torch.clamp(self.l2(x), 0.0, 1.0)
        return self.out(x)


# ── Export to nn.bin ──────────────────────────────────────────────────────────
def export_nnue(state: dict, path: str):
    """
    Binary layout (little-endian):
      magic[4]  'N','N','U','E'
      u32       version (2)
      u32       H (256)
      f32       W1[768][H]      feature transformer rows
      f32       B1[H]
      f32       W2[2H][32]      input-major
      f32       B2[32]
      f32       W3[32]          (OUT_SCALE folded in)
      f32       B3              (OUT_SCALE folded in)
    """
    f32 = lambda t: t.detach().cpu().contiguous().numpy().astype("<f4").tobytes()
    W1 = state["ft.weight"][:PAD]                 # [768][H]
    B1 = state["ft_bias"]
    W2 = state["l2.weight"].T                     # PyTorch [32][2H] -> [2H][32]
    B2 = state["l2.bias"]
    W3 = state["out.weight"].squeeze(0) * OUT_SCALE
    B3 = state["out.bias"] * OUT_SCALE

    with open(path, "wb") as f:
        f.write(b"NNUE")
        f.write(struct.pack("<II", NET_VERSION, H))
        for t in (W1, B1, W2, B2, W3):
            f.write(f32(t))
        f.write(struct.pack("<f", B3.item()))
    print(f"Exported model to {path}")


# ── Training loop ─────────────────────────────────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    xs_all, xn_all, y_all = load_dataset(args.data, max_rows=args.max_rows)
    n = len(y_all)
    if n < 10:
        raise SystemExit("Not enough positions to train on.")

    # Shuffle once, hold out a validation slice
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    n_val = max(1, int(n * args.val_frac))
    va, tr = perm[:n_val], perm[n_val:]
    xs_tr, xn_tr, y_tr = xs_all[tr].to(device), xn_all[tr].to(device), y_all[tr].to(device)
    xs_va, xn_va, y_va = xs_all[va].to(device), xn_all[va].to(device), y_all[va].to(device)
    n_tr = len(y_tr)
    print(f"  train={n_tr:,}  validation={n_val:,}")

    model = NNUE().to(device)
    # Start the output at the average label and the L2 units in the middle of
    # their [0, 1] range. Without this, the first steps push every L2 unit to
    # 0 or past 1, where the clamp has no gradient, and the net collapses to a
    # constant output.
    with torch.no_grad():
        model.out.bias.fill_(y_tr.mean().item() / OUT_SCALE)
        model.l2.bias.fill_(0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mse = nn.MSELoss()

    def loss_fn(pred_cp, y_cp):
        return mse(torch.sigmoid(pred_cp / SIGMOID_SCALE), torch.sigmoid(y_cp / SIGMOID_SCALE))

    def evaluate_val():
        """Returns (loss, typical error in centipawns) on the held-out set."""
        model.eval()
        total, total_cp = 0.0, 0.0
        with torch.no_grad():
            for s in range(0, n_val, args.batch):
                e = s + args.batch
                pred = model(xs_va[s:e], xn_va[s:e]) * OUT_SCALE
                yb = y_va[s:e]
                total += loss_fn(pred, yb).item() * len(yb)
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
            loss = loss_fn(model(xs_tr[bi], xn_tr[bi]) * OUT_SCALE, y_tr[bi])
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
            mark = "  *best"
        print(f"  Epoch {epoch:3d}/{args.epochs}  train_loss={total_loss / n_tr:.5f}  "
              f"val_loss={val:.5f}  val_err={val_cp:6.1f}cp  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"{time.time() - t0:.1f}s{mark}", flush=True)

    export_nnue(best_state, args.out)


# ── Entry point ───────────────────────────────────────────────────────────────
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
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
