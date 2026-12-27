"""Pack the taught model and the pronunciation list into the files the robot uses.

    python build_assets.py MODEL.npz LEXICON.txt TALK.json LIMITS.json OUT_DIR

MODEL.npz comes from train.py, LEXICON.txt is the LibriSpeech lexicon, TALK.json the
sentences of a LibriSpeech set (written by train.py), and LIMITS.json measured
examples of how strict a name has to be: {"mixed": 41x41, "limits": [[sounds, score], ...]}.
"""

import re
import sys
import json
import lzma
import math
from pathlib import Path
from collections import Counter

import numpy as np

from reachy_mini_conversation_app import name_listener as nl


def lexicon(path):
    """Read the pronunciation list: the first way each word is said."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.split()
        if len(w) > 1:
            out.setdefault(w[0].lower(), [nl.PHONES.index(p.rstrip("012")) for p in w[1:]])
    return out


def split_by_letter(words, rounds=4):
    """Find which letters make which sounds: every letter makes none, one or two."""
    chance, out = None, []
    for _ in range(rounds):
        count, total, out = Counter(), Counter(), []
        for w, said in words:
            n, m = len(w), len(said)
            best = [[-1e9] * (m + 1) for _ in range(n + 1)]
            took = [[0] * (m + 1) for _ in range(n + 1)]
            best[0][0] = 0.0
            for i in range(1, n + 1):
                for j in range(m + 1):
                    for k in range(min(j, 2) + 1):
                        if best[i - 1][j - k] > -1e8:
                            if chance is None:
                                s = -abs(j / m - i / n) * 3 - (k != 1) - (k == 2) * 1.5
                            else:
                                s = math.log(chance.get((w[i - 1], tuple(said[j - k : j])), 1e-6))
                            if best[i - 1][j - k] + s > best[i][j]:
                                best[i][j], took[i][j] = best[i - 1][j - k] + s, k
            if best[n][m] < -1e8:
                continue
            j, parts = m, []
            for i in range(n, 0, -1):
                parts.append(tuple(said[j - took[i][j] : j]))
                j -= took[i][j]
            out.append((w, parts[::-1]))
            for a, s in zip(w, parts[::-1]):
                count[a, s] += 1
                total[a] += 1
        chance = {k: v / total[k[0]] for k, v in count.items()}
    return out


def main(model, lex_path, talk, limits, out):
    """Write model.npz, sounds.xz and talk.npz."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    packed = {}
    with np.load(model) as z:
        for k in z.files:
            v = z[k]
            if k in ("mel", "win"):
                continue
            if v.ndim > 1:  # one byte a number, with a scale for every row
                scale = np.abs(v).max(axis=tuple(range(1, v.ndim)), keepdims=True) / 127
                packed[k], packed[f"{k}/scale"] = np.round(v / scale).astype(np.int8), scale.astype(np.float32)
            else:
                packed[k] = v.astype(np.float32)
    np.savez_compressed(out / "model.npz", **packed)

    lex = lexicon(lex_path)
    words = sorted((w, s) for w, s in lex.items() if re.fullmatch("[a-z]{2,16}", w))
    lines = [w + " " + ",".join("".join(chr(64 + s) for s in p) for p in parts) for w, parts in split_by_letter(words)]
    (out / "sounds.xz").write_bytes(
        lzma.compress(("\n" + "\n".join(lines) + "\n").encode("ascii"), preset=9 | lzma.PRESET_EXTREME)
    )

    three = np.zeros((41, 41, 41))
    for _, _, _, text in json.loads(Path(talk).read_text()):
        run = [nl.WORD]
        for w in text.lower().split():
            if w in lex:
                run += [*lex[w], nl.WORD]
        r = np.array(run)
        np.add.at(three, (r[:-2], r[1:-1], r[2:]), 1)
    given = json.loads(Path(limits).read_text())
    mixed = np.array(given["mixed"])
    np.savez_compressed(
        out / "talk.npz", three=np.sqrt(three).astype(np.float16), mixed=mixed.astype(np.float16), fit=np.zeros(8)
    )
    # Now fit how strict to be from the measured examples.
    nl.ASSETS = out
    t = nl._Talk()
    rows = []
    for sounds, _ in given["limits"]:
        a, b, n = t._chance(tuple(sounds), 1.0), t._chance(tuple(sounds), 0.5), len(sounds)
        rows.append([1.0, a, b, a / n, b / n, 1 / n, n, sum(s in nl.VOWELS for s in sounds) / n])
    x, y = np.array(rows), np.clip([s for _, s in given["limits"]], -3, 1)
    fit = np.linalg.solve(x.T @ x + np.diag([0] + [1e-3] * 7), x.T @ y)
    print("strictness is off by", round(float(np.std(x @ fit - y)), 3), "on", len(y), "examples")
    np.savez_compressed(
        out / "talk.npz", three=np.sqrt(three).astype(np.float16), mixed=mixed.astype(np.float16), fit=fit
    )
    for f in sorted(out.iterdir()):
        print(f.name, round(f.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:6])
