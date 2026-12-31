"""A song's repeats settle its doubtful spots: where the same tune comes round again (a chorus, a
verse), what most of the other times agree on decides what one unclear time leaves open. The audio
of that spot has to allow it, so a verse that's really sung differently stays different."""
import numpy as np

STEPS = 8          # grid steps per beat for comparing passages
WINDOW = 16        # beats compared at a time


def find_repeats(notes, bpm, least=0.72, most=6):
    """{beat window start: [lag in beats]}: where else the same tune is sung (same pitch for
    at least `least` of the singing), closest match first."""
    q = bpm / 60
    beats = int(max(n[1] for n in notes) * q) + WINDOW + 2
    grid = np.zeros(beats * STEPS, int)
    for s, e, p, *_ in notes:
        grid[int(round(max(s, 0) * q * STEPS)):int(round(e * q * STEPS))] = p
    size = WINDOW * STEPS
    starts = np.arange(0, beats - WINDOW)
    views = np.stack([grid[b * STEPS:b * STEPS + size] for b in starts])
    found = {}
    for w in range(0, beats - WINDOW, 4):
        a = views[w]
        if (a > 0).mean() < 0.35 or len(set(a[a > 0])) < 3:
            continue
        either = (a > 0) | (views > 0)
        same = ((a == views) & (a > 0)).sum(1) / np.maximum(either.sum(1), 1)
        same[np.abs(starts - w) < WINDOW] = 0
        lags = []
        for x in np.argsort(-same):
            if same[x] < least or len(lags) == most:
                break
            if all(abs(x - w - lag) >= 4 for lag in lags):
                lags.append(int(x) - w)
        found[w] = lags
    return found


def lags_at(found, beat):
    """The repeats of the passage around `beat`, from every window it's inside of."""
    lags = {}
    for w in range(int(beat) // 4 * 4 - WINDOW + 4, int(beat) // 4 * 4 + 1, 4):
        for lag in found.get(w, ()):
            lags[lag] = lags.get(lag, 0) + 1
    return [lag for lag, n in lags.items() if n >= 2]


def settle(notes, bpm, db, midi, hop=0.01, dip=0.5, share=0.6, near=0.2, unsure=0.6):
    """Split and re-pitch notes as their repeats say. `db`: loudness, `midi`: sung pitch (NaN where
    not singing), both every `hop` s on the notes' clock. Notes [start, end, midi, conf, connected]."""
    notes = sorted([list(n) for n in notes], key=lambda n: n[0])
    if len(notes) < 20:
        return notes, 0, 0
    q = bpm / 60
    found = find_repeats(notes, bpm)
    on, off, pitch = (np.array([n[i] for n in notes]) for i in (0, 1, 2))
    onq, offq = on * q, off * q

    def there(beat):
        """Index of the note sounding at this beat, or None."""
        i = int(np.searchsorted(onq, beat, "right")) - 1
        return i if i >= 0 and offq[i] > beat else None

    moved = 0
    for i, n in enumerate(notes):
        if n[3] >= unsure:
            continue
        mid = (onq[i] + offq[i]) / 2
        others = [there(mid + lag) for lag in lags_at(found, mid)]
        said = [int(pitch[j]) for j in others if j is not None and notes[j][3] >= unsure]
        if len(said) < 2:
            continue
        p = max(set(said), key=said.count)
        heard = midi[int(n[0] / hop):int(n[1] / hop)]
        heard = heard[~np.isnan(heard)]
        if p != n[2] and said.count(p) >= max(2, share * len(said)) and len(heard) >= 5 \
                and np.mean(np.abs(heard - p) < 0.75) >= np.mean(np.abs(heard - n[2]) < 0.75):
            n[2] = p
            moved += 1

    out, split = [], 0
    for i, n in enumerate(notes):
        cuts = []
        if n[1] - n[0] >= 0.25:
            lags = lags_at(found, (onq[i] + offq[i]) / 2)
            votes = []    # (beat, lag) of the same pitch struck again inside this note's span
            asked = 0
            for lag in lags:
                a, b = onq[i] + lag, offq[i] + lag
                inside = [j for j in range(max(int(np.searchsorted(onq, a)) - 1, 0), len(notes)) if onq[j] < b - 0.1 and offq[j] > a + 0.1]
                if not inside or any(pitch[j] != n[2] for j in inside):
                    continue
                asked += 1
                votes += [(onq[j] - lag, lag) for j in inside if onq[j] > a + 0.3]
            for t, _ in sorted(votes):
                who = {g for u, g in votes if abs(u - t) <= near}
                if len(who) < max(2, share * asked):
                    continue
                t = float(np.median([u for u, g in votes if abs(u - t) <= near])) / q
                lo, hi = int((t - 0.1) / hop), int((t + 0.08) / hop)
                if lo < 12 or hi + 12 >= len(db) or (cuts and t - cuts[-1] < 0.12):
                    continue
                k = lo + int(np.argmin(db[lo:hi]))
                deep = min(db[k - 12:k].max(), db[k + 1:k + 13].max()) - db[k]
                if deep >= dip and k * hop - n[0] > 0.1 and n[1] - k * hop > 0.1:
                    cuts.append(k * hop)
        ends = cuts + [n[1]]
        out.append([n[0], ends[0], *n[2:]])
        for a, b in zip(ends, ends[1:]):
            out.append([a, b, n[2], n[3], False])
            split += 1
    return out, split, moved
