"""
Compare the engine's static eval of a network file with the same evaluation in
Python, using train.py's feature encoding. This catches any disagreement between
engine and trainer on bucket map, mirroring, perspective order or feature index.
Positions come from random games with extra king moves.

    python scripts/check_net.py --engine build/chess_engine --net nn.bin [--n 400]

Needs numpy, torch and python-chess. Prints mean/max |engine - python| in cp; expect
about 1 cp mean (int16 rounding), a few cp max.
"""
import argparse
import os
import random
import struct
import subprocess
import sys

import numpy as np
import chess
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import train as T  # noqa: E402


def load_net(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"NNUE"
    version, H = struct.unpack_from("<II", data, 4)
    off = 12
    if version == 3:
        NB, mirror = struct.unpack_from("<II", data, off); off += 8
        bmap = list(struct.unpack_from("<64i", data, off)); off += 256
    else:
        NB, mirror, bmap = 1, 0, [0] * 64
    if version == 4:
        off += 4
    arch = T.Arch(H, NB, bool(mirror), version == 4)
    if arch.bucket_map != bmap:
        print("WARNING: bucket map in the file differs from train.py's map for "
              f"{NB} buckets: the file's map is used by the engine")
    arch.bucket_map = bmap

    def take(count):
        nonlocal off
        a = np.frombuffer(data, dtype="<f4", count=count, offset=off)
        off += 4 * count
        return a
    W1 = take(arch.PAD * H).reshape(arch.PAD, H)
    B1 = take(H)
    W2 = take(2 * H * 32).reshape(2 * H, 32)
    B2 = take(32)
    W3 = take(32)
    B3 = take(1)[0]
    return arch, (W1, B1, W2, B2, W3, B3)


def ref_eval(arch, w, fen):
    W1, B1, W2, B2, W3, B3 = w
    a, b, _ = T.fen_to_features(fen, arch)
    if arch.attacks:
        xs = torch.full((1, 32), 768, dtype=torch.int16)
        xs[0, :len(a)] = torch.tensor(a, dtype=torch.int16)
        state = T.attack_states(xs)[0, :len(a)].numpy() * 768
        a, b = np.array(a) + state, np.array(b) + state
    x = np.clip(np.concatenate([B1 + W1[a].sum(0), B1 + W1[b].sum(0)]), 0, 1)
    h = np.clip(x @ W2 + B2, 0, 1)
    return float(h @ W3 + B3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    arch, w = load_net(args.net)
    print(f"net: v{arch.version} H={arch.H} buckets={arch.NB} mirror={arch.mirror}")
    rnd = random.Random(args.seed)
    fens = []
    while len(fens) < args.n:
        bd = chess.Board()
        for _ in range(rnd.randint(4, 140)):
            ms = list(bd.legal_moves)
            if not ms:
                break
            km = [m for m in ms if bd.piece_type_at(m.from_square) == chess.KING]
            bd.push(rnd.choice(km) if km and rnd.random() < 0.3 else rnd.choice(ms))
        if not bd.is_game_over():
            fens.append(bd.fen())

    cmds = [f"setoption name EvalFile value {os.path.abspath(args.net)}"]
    for f in fens:
        cmds += [f"position fen {f}", "eval"]
    out = subprocess.run([args.engine], input="\n".join(cmds + ["quit"]) + "\n",
                         capture_output=True, text=True).stdout
    eng = [int(l.split()[1]) for l in out.splitlines() if l.startswith("eval ")]
    if len(eng) != len(fens):
        sys.exit(f"engine returned {len(eng)} evals for {len(fens)} positions:\n{out[:500]}")
    ref = np.array([max(-20000, min(20000, int(ref_eval(arch, w, f)))) for f in fens])
    d = np.abs(np.array(eng) - ref)
    print(f"{len(fens)} positions: mean |engine - python| {d.mean():.2f} cp, "
          f"max {d.max()} cp, spread of evals {ref.std():.0f} cp")
    worst = np.argsort(-d)[:3]
    for i in worst:
        print(f"  {d[i]:4d} cp  engine {eng[i]:6d}  python {ref[i]:6d}  {fens[i]}")


if __name__ == "__main__":
    main()
