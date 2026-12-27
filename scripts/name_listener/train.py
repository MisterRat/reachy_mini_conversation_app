"""Teach the name listener's sound model. Run once, before a release; users never run this.

Everything is kept in the folder this file is in. Safe to stop and start again.
"""
import hashlib, io, json, math, os, random, sys, tarfile, time, urllib.request
from pathlib import Path
import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "result2"
SMALL = os.environ.get("NL_SMALL") == "1"
EPOCHS = int(os.environ.get("NL_EPOCHS", 24))
SECONDS = float(os.environ.get("NL_BATCH_SECONDS", 600))
MIRRORS = ["https://www.openslr.org/resources/", "https://openslr.trmal.net/resources/", "https://openslr.elda.org/resources/"]
TRAIN = ["train-clean-100", "train-clean-360"]
SETS = ["test-clean", "dev-clean"] + TRAIN
FIRST = HERE / "result" / "model.npz"  # the first model, used only to find where each word is
PHONES = "<> AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH |".split()  # "|" marks where a word begins
WORD = len(PHONES) - 1
SR, HOP, WIN, NFFT, MELS = 16000, 160, 400, 512, 40


def say(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(OUT / "progress.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- the recordings ----------
def download(rel, dest, md5=None):
    """Fetch a file, continuing a half-finished one, and check it is intact."""
    if dest.exists():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    speed = {}  # try every server for a short while, then stay with the fastest
    for attempt in range(60):
        trying = attempt < 2 * len(MIRRORS)
        m = attempt % len(MIRRORS) if trying or not speed else max(speed, key=speed.get)
        url = MIRRORS[m] + rel
        have = part.stat().st_size if part.exists() else 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "name-listener"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                last = begun = time.time(); start = have
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk); have += len(chunk)
                        if time.time() - last > 20:
                            say(f"downloading {dest.name}: {have/1e9:.2f} of {total/1e9:.2f} GB"); last = time.time()
                        if time.time() - begun > 40:
                            speed[m] = (have - start) / (time.time() - begun) / 1e6
                            if trying and speed[m] < 6: raise OSError(f"this server is slow, {speed[m]:.1f} MB a second")
            if total and have < total:
                raise OSError("connection ended early")
        except Exception as e:  # network trouble: try the next mirror
            if getattr(e, "code", None) != 416:
                say(f"changing server ({e})"); speed.setdefault(m, 0) if not trying else None; speed.update({m: speed.get(m, 0) * .5} if not trying else {}); time.sleep(3); continue
        if md5:
            h = hashlib.md5()
            with open(part, "rb") as f:
                while b := f.read(1 << 22):
                    h.update(b)
            if h.hexdigest() != md5:
                say(f"{dest.name} arrived damaged; downloading it again"); part.unlink(); continue
        part.rename(dest); return
    sys.exit("Could not download " + dest.name)


def unpack(name):
    """Turn one archive into a single sound file plus a list of sentences."""
    pcm, idx = DATA / f"{name}.pcm", DATA / f"{name}.json"
    if idx.exists():
        return
    say("unpacking", name); text, where, pos = {}, [], 0
    with tarfile.open(DATA / f"{name}.tar.gz", "r|gz") as t, open(pcm, "wb") as f:
        for m in t:
            if m.name.endswith(".trans.txt"):
                for l in t.extractfile(m).read().decode().splitlines():
                    k, _, v = l.partition(" "); text[k] = v
            elif m.name.endswith(".flac"):
                a, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="int16")
                assert sr == SR and a.ndim == 1
                f.write(a.tobytes()); where.append((Path(m.name).stem, pos, len(a))); pos += len(a)
                if len(where) % 5000 == 0: say(f"unpacked {len(where)} sentences")
    idx.write_text(json.dumps([[k, p, n, text[k]] for k, p, n in where if k in text]))
    say(name, len(where), "sentences,", round(pos / SR / 3600, 1), "hours")


def prepare():
    DATA.mkdir(exist_ok=True)
    if not all((DATA / f"{s}.json").exists() for s in SETS):
        download("12/md5sum.txt", DATA / "md5sum.txt")
        sums = {l.split()[1].lstrip("*"): l.split()[0] for l in (DATA / "md5sum.txt").read_text().splitlines() if l.strip()}
        for s in SETS:
            if not (DATA / f"{s}.json").exists():
                download(f"12/{s}.tar.gz", DATA / f"{s}.tar.gz", sums[f"{s}.tar.gz"]); unpack(s)
                (DATA / f"{s}.tar.gz").unlink(missing_ok=True)  # unpacked now, frees the space
    download("11/librispeech-lexicon.txt", DATA / "librispeech-lexicon.txt")


def lexicon():
    d, pid = {}, {p: i for i, p in enumerate(PHONES)}
    for l in (DATA / "librispeech-lexicon.txt").read_text(encoding="utf-8").splitlines():
        w = l.split()
        if len(w) > 1 and w[0] not in d:
            d[w[0]] = [pid[p.rstrip("012")] for p in w[1:]]
    return d


class Speech:
    def __init__(self, names, lex):
        self.pcm = [np.memmap(DATA / f"{n}.pcm", dtype=np.int16, mode="r") for n in names]; self.items = []; self.cuts = {}
        for f, name in enumerate(names):
            for k, p, n, t in json.loads((DATA / f"{name}.json").read_text()):
                if all(w in lex for w in t.split()):
                    self.items.append((p, n, [x for w in t.split() for x in [WORD] + lex[w]], k, f))

    def pieces(self, rng, seconds):
        """Batches of one to three words cut out of sentences: a name is often said on its own."""
        out, n = [], int(seconds / 3.2)
        for _ in range(max(1, int(.15 * len(self.items) * 12.5 / SECONDS))):
            one = []
            while len(one) < n:
                i = rng.randrange(len(self.items)); c = self.cuts.get(self.items[i][3])
                if not c or len(c) < 2: continue
                w = min(rng.choice([1, 1, 1, 2, 3]), len(c) - 1); j = rng.randrange(len(c) - w)
                st, en = c[j], c[j + w]
                if en - st > 1.7 * SR or en - st < .18 * SR: continue
                starts = [q for q, x in enumerate(self.items[i][2]) if x == WORD] + [None]
                one.append((i, st, en, self.items[i][2][starts[j]:starts[j + w]]))
            out.append(one)
        return out

    def batches(self, seconds, rng=None):
        order = sorted(range(len(self.items)), key=lambda i: self.items[i][1] + (rng.uniform(0, SR) if rng else 0))
        out, cur, longest = [], [], 0
        for i in order:
            longest = max(longest, self.items[i][1])
            if cur and longest * (len(cur) + 1) > seconds * SR:
                out.append(cur); cur, longest = [], self.items[i][1]
            cur.append(i)
        out.append(cur)
        if rng: rng.shuffle(out)
        return out

    def load(self, ids, rng=None):
        parts = []
        for i in ids:
            st, en, ph = 0, None, None
            if isinstance(i, tuple): i, st, en, ph = i
            p, n, whole, _, f = self.items[i]; en = en or n; ph = ph or whole
            a = np.array(self.pcm[f][p + st:p + en], dtype=np.float32) / 32768
            if en - st < n: e = np.linspace(0, 1, 160, dtype=np.float32); a[:160] *= e; a[-160:] *= e[::-1]
            # random quiet before and after, so a name on its own is not a surprise
            pre, post = (int(rng.uniform(.1, 1.5) * SR), int(rng.uniform(.3, 1) * SR)) if rng else (SR // 2, SR // 2)
            parts.append((np.pad(a, (pre, post)), ph))
        T = max(len(a) for a, _ in parts); x = np.zeros((len(parts), T), np.float32)
        for j, (a, _) in enumerate(parts): x[j, :len(a)] = a
        return torch.from_numpy(x), torch.tensor([len(a) for a, _ in parts]), torch.tensor([q for _, p in parts for q in p]), torch.tensor([len(p) for _, p in parts])


# ---------- making it sound like a real room ----------
def spoil(x, n):
    """Echo, hiss, hum, other people talking, other microphones and volumes."""
    B, T = x.shape; dev = x.device; rnd = lambda lo, hi: torch.rand(B, 1, device=dev) * (hi - lo) + lo
    r = random.uniform(.87, 1.15); x = F.interpolate(x[:, None], scale_factor=r, mode="linear", recompute_scale_factor=True)[:, 0]
    n = (n * r).long().clamp(max=x.shape[1]); T = x.shape[1]; N = 2 ** math.ceil(math.log2(T + 8000))
    f = torch.fft.rfftfreq(N, 1 / SR, device=dev)[None]
    t = torch.arange(8000, device=dev)[None] / SR; rt = rnd(.08, .55)
    ir = torch.randn(B, 8000, device=dev) * torch.exp(-6.9 * t / rt); ir[:, :int(.002 * SR)] = 0
    ir = ir / ir.norm(dim=1, keepdim=True) * 10 ** (rnd(-20, 12) / 20) * (torch.rand(B, 1, device=dev) < .75); ir[:, 0] = 1
    X = torch.fft.rfft(x, N) * torch.fft.rfft(ir, N)
    tilt = torch.exp((rnd(-.35, .35)) * torch.log2(f.clamp(min=60) / 1000)); cut = torch.sigmoid((rnd(3500, 9000) - f) / 200) * torch.sigmoid((f - rnd(20, 250)) / 25)
    y = torch.fft.irfft(X * tilt * cut, N)[:, :T]; p = y.pow(2).mean(1, keepdim=True).clamp(min=1e-9)
    noise = torch.fft.irfft(torch.fft.rfft(torch.randn(B, T, device=dev), N) * (f.clamp(min=40) / 1000) ** (-rnd(0, 1.3)), N)[:, :T]
    wob = F.interpolate(torch.rand(B, 1, max(2, T // 8000), device=dev), size=T, mode="linear")[:, 0]; noise = noise * (.3 + wob)
    add = lambda y, z, lo, hi, prob: y + z * (p / z.pow(2).mean(1, keepdim=True).clamp(min=1e-9)).sqrt() * 10 ** (-rnd(lo, hi) / 20) * (torch.rand(B, 1, device=dev) < prob)
    y = add(y, noise, 0, 32, .85)
    if B > 3:
        many = sum(torch.roll(x, (k, random.randrange(T)), (0, 1)) for k in (1, 2, 3)); y = add(y, many, 5, 25, .35)
        y = add(y, torch.roll(x, (2, random.randrange(T)), (0, 1)), 10, 25, .15)
    tt = torch.arange(T, device=dev)[None, None] / SR; fr = 110 * 2 ** (torch.randint(0, 48, (B, 6, 1), device=dev) / 12)
    tune = (torch.sin(2 * math.pi * fr * tt) * (torch.sin(2 * math.pi * tt * torch.rand(B, 6, 1, device=dev) * 3) > 0)).sum(1); y = add(y, tune, 5, 25, .25)
    y = y / y.abs().amax(1, keepdim=True).clamp(min=1e-5) * 10 ** (rnd(-34, 0) / 20)
    return y.clamp(-1, 1), n


# ---------- the model ----------
def mel_table():
    m = lambda f: 2595 * np.log10(1 + f / 700); e = 700 * (10 ** (np.linspace(m(60), m(7600), MELS + 2) / 2595) - 1); f = np.fft.rfftfreq(NFFT, 1 / SR)
    return np.maximum(0, np.minimum((f[None] - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f[None]) / (e[2:] - e[1:-1])[:, None])).astype(np.float32)


class Listener(nn.Module):
    """Sound in, one guess of the speech sound every 20 ms out. Never looks more than 80 ms ahead."""
    def __init__(self, w=300, outs=len(PHONES)):
        super().__init__(); self.register_buffer("mel", torch.from_numpy(mel_table())); self.register_buffer("win", torch.hann_window(WIN, periodic=False))
        self.c1 = nn.Conv1d(MELS, 160, 5, stride=2); self.n1 = nn.LayerNorm(160); self.c2 = nn.Conv1d(160, w, 5); self.n2 = nn.LayerNorm(w)
        self.g = nn.ModuleList(nn.GRU(w, w, batch_first=True) for _ in range(3)); self.n = nn.ModuleList(nn.LayerNorm(w) for _ in range(3)); self.out = nn.Linear(w, outs)

    def feats(self, x):
        fr = x.unfold(1, WIN, HOP) * self.win; s = torch.fft.rfft(fr, NFFT); p = s.real ** 2 + s.imag ** 2
        return (torch.log(p @ self.mel.T + 1e-6) + 5) / 4

    def forward(self, x, drop=0.0, mask=False):
        h = self.feats(x)
        if mask:
            B, T, M = h.shape
            for _ in range(2):
                a = torch.randint(0, M, (B, 1), device=h.device); k = torch.arange(M, device=h.device)[None]; h = h.masked_fill(((k >= a) & (k < a + 5))[:, None], h.mean())
            a = torch.randint(0, T, (B, 1), device=h.device); k = torch.arange(T, device=h.device)[None]; h = h.masked_fill(((k >= a) & (k < a + 8))[..., None], h.mean())
        h = F.gelu(self.n1(self.c1(F.pad(h.transpose(1, 2), (4, 0))).transpose(1, 2)))
        h = F.gelu(self.n2(self.c2(F.pad(h.transpose(1, 2), (1, 3))).transpose(1, 2)))
        for g, n in zip(self.g, self.n): h = h + F.dropout(g(n(h))[0], drop, self.training)
        return self.out(h).float().log_softmax(-1)


def frames(n): return ((n - WIN) // HOP + 1 + 1) // 2


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, d[0] = d[0], i
        for j, y in enumerate(b, 1): q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (x != y))
    return d[-1]


def room(x, n):
    """The fixed test room: strong echo and rumbling noise 10 dB below the voice."""
    g = torch.Generator(x.device).manual_seed(7); B, T = x.shape; N = 2 ** math.ceil(math.log2(T + 4800)); rn = lambda k: torch.randn(B, k, device=x.device, generator=g)
    ir = torch.exp(-torch.arange(4800, device=x.device) / 900) * rn(4800); ir[:, 0] = 6; ir = ir / ir.norm(dim=1, keepdim=True)
    y = torch.fft.irfft(torch.fft.rfft(x, N) * torch.fft.rfft(ir, N), N)[:, :T]; w = rn(T).cumsum(1); w = w - F.avg_pool1d(w[:, None], 401, 1, 200, count_include_pad=False)[:, 0]
    return y + w * (y.pow(2).sum(1, keepdim=True) / n[:, None].to(x.device) / w.pow(2).mean(1, keepdim=True) / 10).sqrt()


@torch.no_grad()
def find_words(data, dev):
    """Line every sentence up with its sound, to know where each word starts and ends."""
    keep = DATA / ("words_small.json" if SMALL else "words.json")
    if keep.exists(): data.cuts = json.loads(keep.read_text()); return
    z = np.load(FIRST); m = Listener(z["out.weight"].shape[1], z["out.weight"].shape[0]).to(dev); m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}); m.eval()
    todo = data.batches(SECONDS * 3); last = time.time()
    for bi, ids in enumerate(todo):
        x, n, _, _ = data.load(ids); lp = m(x.to(dev)); T = frames(n); seq = [[k for k in data.items[i][2] if k != WORD] for i in ids]
        S = 2 * max(map(len, seq)) + 1; B = len(ids); lab = torch.zeros(B, S, dtype=torch.long)
        for b, q in enumerate(seq): lab[b, 1:2 * len(q):2] = torch.tensor(q)
        lab = lab.to(dev); far = -1e9; e = lp.gather(2, lab[:, None].expand(-1, lp.shape[1], -1)); skip = torch.zeros(B, S, dtype=torch.bool, device=dev)
        skip[:, 3::2] = lab[:, 3::2] != lab[:, 1:-2:2]
        v = torch.full((B, S), far, device=dev); v[:, 0] = e[:, 0, 0]; v[:, 1] = e[:, 0, 1]; back = torch.zeros(lp.shape[1], B, S, dtype=torch.uint8, device=dev)
        for t in range(1, lp.shape[1]):
            c = torch.stack([v, F.pad(v, (1, 0), value=far)[:, :S], F.pad(v, (2, 0), value=far)[:, :S].masked_fill(~skip, far)]); v, back[t] = c.max(0)[0], c.max(0)[1].to(torch.uint8); v = v + e[:, t]
        # sentences end in silence, so the last blank state is a safe end point after padding
        back = back.cpu().numpy()
        for b, i in enumerate(ids):
            s = 2 * len(seq[b]); at = {}
            for t in range(lp.shape[1] - 1, -1, -1):
                if s % 2: at[(s - 1) // 2] = t
                s -= int(back[t, b, s]) if t else 0
            if len(at) < len(seq[b]): continue
            cuts, q, prev = [], 0, None
            for k in data.items[i][2] + [WORD]:
                if k == WORD:
                    mid = (at[q - 1] + 1 + at[q]) / 2 if 0 < q < len(seq[b]) else (at[0] - 5 if q == 0 else at[q - 1] + 14)
                    cuts.append(int(min(max((mid * .02 - .5 - .055) * SR, 0), data.items[i][1])))
                else: q += 1
            data.cuts[data.items[i][3]] = cuts
        if time.time() - last > 30: say(f"finding words: {bi+1} of {len(todo)}"); last = time.time()
    keep.write_text(json.dumps(data.cuts)); say("found the words in", len(data.cuts), "sentences")


def ahead(jobs, make, n=6):
    """Prepare the next batches on a second thread while the card is busy."""
    import queue, threading
    q = queue.Queue(n)
    def work():
        try:
            for j in jobs: q.put(make(j))
            q.put(None)
        except Exception as e: q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not None:
        if isinstance(x, Exception): raise x
        yield x


@torch.no_grad()
def check(model, data, dev, keep=None, hard=False):
    model.eval(); err = tot = 0; kept = {}
    for ids in data.batches(SECONDS):
        x, n, _, _ = data.load(ids); x = x.to(dev); lp = model(room(x, n) if hard else x).cpu(); fl = frames(n)
        for j, i in enumerate(ids):
            q = lp[j, :fl[j]]; g = [k for k, _ in __import__("itertools").groupby(q.argmax(-1).tolist()) if k not in (0, WORD)]
            want = [k for k in data.items[i][2] if k != WORD]; err += distance(g, want); tot += len(want)
            if keep: kept[data.items[i][3]] = q.numpy().astype(np.float16)
    if keep: np.savez(OUT / keep, **kept)
    model.train(); return 100 * err / tot


def main():
    OUT.mkdir(exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not SMALL: say("No usable NVIDIA graphics card was found, so I stopped."); sys.exit(1)
    say("using", torch.cuda.get_device_name(0) if dev == "cuda" else "processor"); prepare(); lex = lexicon()
    train, devs, test = Speech(TRAIN, lex), Speech(["dev-clean"], lex), Speech(["test-clean"], lex); find_words(train, dev)
    model = Listener().to(dev); size = sum(p.numel() for p in model.parameters()); rng = random.Random(1)
    per = len(train.batches(SECONDS)) + len(train.pieces(rng, SECONDS)); steps = int(EPOCHS * per * 1.03) + 10
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=.01, betas=(.9, .98))
    def pace(k):  # warm up, then slow down gently
        k = min(k / steps, 1); return 2.5e-3 * (max(k / .1, .04) if k < .1 else .01 + .99 * .5 * (1 + math.cos(math.pi * (k - .1) / .9)))
    first, ck = 0, OUT / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=True); model.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); first = c["e"]; say("continuing after round", first)
    say(f"{size/1e6:.2f} million numbers in the model, {len(train.items)} sentences, {per} steps a round, {EPOCHS} rounds")
    for ep in range(first, EPOCHS):
        rng.seed(100 + ep); random.seed(ep); torch.manual_seed(ep); t0 = time.time(); tot = cnt = 0; b = train.batches(SECONDS, rng) + train.pieces(rng, SECONDS); rng.shuffle(b); last = t0; sizes = random.Random(ep)
        for k, (x, n, y, yl) in enumerate(ahead(b, lambda ids: train.load(ids, sizes))):
            x, n = spoil(x.to(dev), n)
            lp = model(x, .1, True)
            loss = F.ctc_loss(lp.transpose(0, 1), y.to(dev), frames(n).to(dev), yl.to(dev), zero_infinity=True)
            for q in opt.param_groups: q['lr'] = pace(ep * per + k)
            opt.zero_grad(); loss.backward(); norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if torch.isfinite(norm): opt.step()
            tot += loss.item(); cnt += 1
            if time.time() - last > 60: say(f"round {ep+1}: step {k+1} of {len(b)}, loss {tot/cnt:.3f}"); last = time.time()
        e = check(model, devs, dev) if (ep % 2 == 1 or ep == EPOCHS - 1) else None; took = time.time() - t0
        tmp = OUT / "checkpoint.tmp"; torch.save({"m": model.state_dict(), "o": opt.state_dict(), "e": ep + 1}, tmp); os.replace(tmp, ck)
        np.savez(OUT / "model.npz", **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
        say(f"round {ep+1} of {EPOCHS} done, loss {tot/cnt:.3f}" + (f", sounds wrong on new voices {e:.1f}%" if e else "") + f", about {took*(EPOCHS-ep-1)/60:.0f} minutes left")
    say(f"final check: {check(model, test, dev, 'test.npz'):.1f}% of sounds wrong on new voices"); check(model, devs, dev, "dev.npz")
    say(f"in the hard test room: {check(model, test, dev, 'test_hard.npz', True):.1f}% of sounds wrong")
    for s in ("test-clean", "dev-clean"): (OUT / f"{s}.json").write_text((DATA / f"{s}.json").read_text())
    say("FINISHED. You can close this window.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback; say("STOPPED BY A PROBLEM\n" + traceback.format_exc()); sys.exit(1)
