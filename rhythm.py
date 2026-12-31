"""Tempo, beat, bar and rhythm decisions, from note starts, the bass end of the mix and chords."""
import math
from fractions import Fraction

import numpy as np

TEMPO_RATIOS = (1, 3 / 2, 2 / 3, 4 / 3, 3 / 4, 2, 1 / 2)   # what beat trackers get wrong


def on_grid(onsets, bpm):
    """(how tightly onsets sit on 8th-note lines, 0-1; time of a line)."""
    eighth = 30.0 / bpm
    z = np.exp(2j * np.pi * np.asarray(onsets, dtype=float) / eighth).mean()
    return abs(z), (np.angle(z) / (2 * np.pi)) % 1 * eighth


def pulse(env, fps, bpm):
    """How strongly the bass end moves at this tempo, 0-1."""
    t = np.arange(len(env)) / fps
    return abs(np.sum(env * np.exp(-2j * np.pi * t * bpm / 60))) / (env.sum() + 1e-9)


def fix_tempo(onsets, bpm, env, fps, better=0.2):
    """A beat tracker can lock on to a related tempo (100 for 150). Try those, and switch if the
    onsets fit that one's 8th notes clearly better and the bass end moves with it. (Swung 8ths
    also fit a tempo 3/2 as fast, but nothing lands on its beats.)"""
    def fit(b):
        # The finest step the length of the song can tell apart.
        return max((on_grid(onsets, x)[0], x) for x in np.arange(b * 0.96, b * 1.04, 0.05))
    if len(onsets) < 16:
        return bpm
    base = fit(bpm)
    options = [fit(bpm * r) for r in TEMPO_RATIOS[1:5] if 60 <= bpm * r <= 185]
    best = max(options, default=base)
    return best[1] if best[0] > base[0] + better and pulse(env, fps, best[1]) > pulse(env, fps, base[1]) else bpm


def double_time(starts, bpm, offset, fastest=95.0, off=0.05, gap=1.5):
    """Whether a slow song was counted twice as fast: hardly a note starts between the beats, and
    they come about two beats apart. Even plain tunes put a tenth of their notes off the beat."""
    if bpm < fastest or len(starts) < 16:
        return False
    beats = (np.sort(np.asarray(starts, float)) - offset) * bpm / 60
    between = np.abs((beats + 0.5) % 1 - 0.5) > 0.2
    return bool(between.mean() < off and np.median(np.diff(beats)) >= gap)


def bass_accents(y, sr, hop=256):
    """Onset strength of the bottom end (kick drum, bass notes), which marks the beats."""
    import librosa

    low = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=12, fmin=30, fmax=180)
    env = np.maximum(np.diff(np.log1p(100 * low / (low.max() + 1e-9)), axis=1, prepend=0), 0).sum(0)
    return env, sr / hop


def chord_changes(probs, frame_s, sure=0.4):
    """Times at which a chord the model is sure of gives way to one on another root."""
    best = probs.argmax(1)
    out, last = [], None
    for i, k in enumerate(best):
        if k >= 168 or probs[i, k] < sure:
            continue
        if last is not None and k // 14 != last:
            out.append(i * frame_s)
        last = k // 14
    return np.array(out)


def beat_phase(offset, bpm, tracked, env, fps, changes):
    """The 8th-note grid is known; which of its lines are the beats? The bass end, chord changes
    and the beat tracker each vote for one of the two halves."""
    beat = 60.0 / bpm

    def near(times, off, tol=0.17):
        return np.mean(np.abs(((np.asarray(times) - off) / beat + 0.5) % 1 - 0.5) < tol) if len(times) else 0.0

    def bass(off):
        t = np.arange(off % beat, len(env) / fps - 0.1, beat)
        i = (t * fps).astype(int)
        return float(np.mean([env[max(k - 3, 0):k + 4].max() for k in i])) if len(i) else 0.0
    half = offset + beat / 2
    a, b = bass(offset), bass(half)
    votes = 1.5 * (b - a) / (a + b + 1e-9)
    if len(changes) >= 4:
        votes += near(changes, half) - near(changes, offset)
    if len(tracked) >= 8:
        votes += 0.4 * (near(tracked, half) - near(tracked, offset))
    return half if votes > 0 else offset


def beats_per_bar(roots, min_changes=6):
    """3 if the chords change every 3 beats (or multiples), else 4. `roots`: chord root per beat."""
    known = [(i, r) for i, r in enumerate(roots) if r is not None]
    at = np.array([b[0] for a, b in zip(known, known[1:]) if a[1] != b[1] and b[0] - a[0] <= 2])
    if len(at) < min_changes:
        return 4
    share = {n: max(np.mean(at % n == k) for k in range(n)) for n in (3, 4)}
    return 3 if share[3] >= 0.65 and share[3] > share[4] + 0.2 else 4


# ------------------------------------------------------------------- writing one line's rhythm

# How a beat can be divided: (note positions, price). Prices are in the same units as timing
# errors: a plainer rhythm wins unless the notes clearly aren't where it says.
EIGHTHS = ((Fraction(0), Fraction(1, 2)), 0.0)
TRIPLET = ((Fraction(0), Fraction(1, 3), Fraction(2, 3)), 6.0)
SIXTEENTHS = ((Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)), 6.0)


def place_notes(starts, extra=1.0, loose=0.085, lost=9.0):
    """Written positions (Fractions, in beats) for note starts (in beats) of a single line.

    Goes beat by beat choosing the cheapest division (see above) that holds the notes in order,
    each on a place of its own: the square of each note's timing error (in units of `loose`
    beats) plus the division's price (times `extra`). Exact, by dynamic programming over how
    many notes the beats so far have used. Returns (positions, set of triplet beats); a note
    there's no room for shares the place of the one before."""
    n = len(starts)
    if not n:
        return [], set()
    first, last = math.floor(min(starts)) - 1, math.floor(max(starts)) + 2
    best = {0: (0.0, None)}   # notes used -> (cost, trail)
    for b in range(first, last + 1):
        nxt = {}
        for used, (cost, trail) in best.items():
            # Notes that could go in this beat, and ones that have to (they'd be late otherwise).
            top = used
            while top < n and starts[top] < b + 1.3:
                top += 1
            for upto in range(used, top + 1):
                if upto < n and starts[upto] < b + 0.6:   # left for the next beat: over 0.4 late
                    continue
                notes = starts[used:upto]
                for kind, (slots, price) in enumerate((EIGHTHS, TRIPLET, SIXTEENTHS)):
                    if kind and len(notes) < (2 if kind == 1 else 1):
                        continue
                    c, places = _fit(notes, b, slots, loose, lost)
                    if kind == 1 and len(set(places)) < 2:
                        continue
                    total = cost + c + price * extra
                    if upto not in nxt or total < nxt[upto][0]:
                        nxt[upto] = (total, (trail, b, kind, places))
                    if not notes:
                        break
        best = nxt or best
    trail = min((v for k, v in best.items() if k == n), default=(0, None), key=lambda v: v[0])[1]
    out, trips = [], set()
    while trail:
        trail, b, kind, places = trail
        out = [b + p for p in places] + out
        if kind == 1:
            trips.add(b)
    return (out, trips) if len(out) == n else ([Fraction(round(s * 4), 4) for s in starts], set())


def _fit(notes, b, slots, loose, lost):
    """Cheapest way to put notes on slots in order. Returns (cost, slot per note)."""
    if not notes:
        return 0.0, []
    m = len(slots)
    cost = [[(((x - b - float(s)) / loose) ** 2) for s in slots] for x in notes]
    row = [(cost[0][k], [k]) for k in range(m)]
    for i in range(1, len(notes)):
        new = []
        for k in range(m):
            opts = [(row[j][0] + cost[i][k], row[j][1] + [k]) for j in range(k)]
            opts.append((row[k][0] + lost, row[k][1] + [k]))   # no room: shares the slot
            new.append(min(opts, key=lambda o: o[0]))
        row = new
    c, path = min(row, key=lambda o: o[0])
    return c, [slots[k] for k in path]
