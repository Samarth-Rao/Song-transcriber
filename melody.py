"""Main melody of an instrumental recording (orchestra, band, solo piano...), from the full mix.

There's no voice to follow, so this picks the line a listener would hum: Basic Pitch hears every
note, and a smoothed best path (Viterbi) through them favours loud, high notes and small steps,
and rests where nothing stands out. It's an approximation: in thick passages the tune can jump
between instruments.
"""
import numpy as np

HOP = 0.02            # seconds per step of the path
LOW, HIGH = 48, 100   # C3-E7: below is accompaniment, above is mostly overtones


def pick_melody(notes, hop=HOP):
    """[(start, end, midi, amplitude)] of everything heard -> the same for one line."""
    notes = [n for n in drop_overtones(notes) if LOW <= n[2] <= HIGH]
    if not notes:
        return []
    n_frames = int(max(n[1] for n in notes) / hop) + 1
    active = [[] for _ in range(n_frames)]
    for i, (s, e, *_) in enumerate(notes):
        for t in range(int(s / hop), max(int(e / hop), int(s / hop) + 1)):
            if t < n_frames:
                active[t].append(i)
    pitch = np.array([n[2] for n in notes], dtype=float)
    amp = np.array([n[3] for n in notes], dtype=float)
    # Loudness relative to what's playing within a few seconds: a quiet solo counts as much
    # as a loud tutti.
    level = np.array([max((amp[i] for i in a), default=0.0) for a in active])
    w = int(4 / hop)
    ref = np.array([np.percentile(seg[seg > 0], 80) if (seg := level[max(0, t - w):t + w:5]).any() else 1.0
                    for t in range(0, n_frames, 25)])

    REST = -1
    states, back = [], []
    prev_ids, prev_score = np.array([REST]), np.array([0.0])
    for t in range(n_frames):
        ids = np.array(active[t] + [REST])
        real = ids[:-1]
        gain = np.empty(len(ids))
        if len(real):
            top = pitch[real].max()
            gain[:-1] = (np.minimum(amp[real] / ref[t // 25], 1.3)    # loud
                         - 0.015 * np.minimum(top - pitch[real], 24)   # and on top
                         - 0.02 * np.maximum(60 - pitch[real], 0))
        gain[-1] = 0.35   # resting beats a note that's this faint
        # Cost of moving from each previous state to each current one.
        a, b = prev_ids[:, None], ids[None, :]
        step = np.abs(pitch[a] - pitch[b])
        cost = np.where(a == b, 0.0, 0.6 + 0.12 * np.minimum(step, 24) + 1.0 * (step > 12))
        cost = np.where((a == REST) ^ (b == REST), 0.8, cost)
        total = prev_score[:, None] - cost
        best = total.argmax(0)
        states.append(ids)
        back.append(best)
        prev_ids, prev_score = ids, total[best, np.arange(len(ids))] + gain
    path, j = [], int(prev_score.argmax())
    for t in range(n_frames - 1, -1, -1):
        path.append(states[t][j])
        j = back[t][j]
    path.reverse()

    out = []
    for t, i in enumerate(path):
        if i == REST:
            continue
        if out and out[-1][0] == i and out[-1][2] == t:
            out[-1][2] = t + 1
        else:
            out.append([i, t, t + 1])
    line = []
    for i, a, b in out:
        s, e, p, v = notes[i]
        s, e = max(s, a * hop), min(e, b * hop)
        # A wobble in a held note splits it in two without a new attack.
        if line and line[-1][2] == p and s - line[-1][1] < 0.03 and v < 0.9 * line[-1][3]:
            line[-1] = (line[-1][0], e, p, line[-1][3])
        elif e - s >= 0.07:
            line.append((s, e, p, v))
    return line


def drop_overtones(notes):
    """Remove notes that are just a lower note's overtone: they start with it (or after it),
    end by the time it does, and are weaker."""
    order = sorted(notes)
    starts = np.array([n[0] for n in order])
    out = []
    for n in order:
        s, e, p, a = n
        lo = np.searchsorted(starts, s - 8)
        hi = np.searchsorted(starts, s + 0.06)
        ghost = any(p - m[2] in (12, 19, 24, 28, 31) and m[1] >= e - 0.15 and a < 0.75 * m[3]
                    for m in order[lo:hi] if m is not n)
        if not ghost:
            out.append(n)
    return out


def join_wobbles(notes, y, sr, dip_db=6.0):
    """Join same-pitch neighbours unless the sound really drops between them: vibrato (a cor
    anglais, a string section) makes Basic Pitch hear one held note as many short ones."""
    import librosa

    hop = 256
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def level(p, s, e):
        """Loudness (dB) of pitch p and its next two harmonics, between two times."""
        a, b = max(int(s * sr / hop), 0), int(e * sr / hop) + 1
        f = 440 * 2 ** ((p - 69) / 12)
        rows = np.zeros(len(freqs), dtype=bool)
        for h in (1, 2, 3):
            rows |= np.abs(freqs - h * f) < max(h * f * 0.05, sr / 2048)
        return 10 * np.log10(spec[rows, a:b].sum(0) + 1e-9)

    out = []
    for s, e, p, v in notes:
        if out and out[-1][2] == p and s - out[-1][1] < 0.06:
            before, after = level(p, max(out[-1][0], s - 0.2), s), level(p, s, min(e, s + 0.2))
            gap = level(p, s - 0.05, s + 0.05)
            if len(gap) and len(before) and len(after) \
                    and min(before.max(), after.max()) - gap.min() < dip_db:
                out[-1] = (out[-1][0], e, p, max(v, out[-1][3]))
                continue
        out.append((s, e, p, v))
    return out


def tidy_leaps(notes, heard, near=3.0):
    """Notes far from the tune around them: an octave slip (the overtone was louder) moves back,
    a short stray from the accompaniment goes. A tune does leap, though, so a note only moves
    if the lower octave was `heard` (everything Basic Pitch found) sounding under it, and a
    high one only goes if it's fainter than the tune."""
    def under(s, e, p, v):
        return any(m[2] == p and m[3] >= 0.5 * v and min(m[1], e) - max(m[0], s) >= 0.5 * (e - s) for m in heard)

    usual = float(np.median([n[3] for n in notes])) if notes else 0.0
    out = []
    for i, (s, e, p, v) in enumerate(notes):
        # Median pitch of the few seconds around it, weighted by length.
        around = [(m[2], m[1] - m[0]) for m in notes[max(0, i - 6):i + 7]
                  if m is not notes[i] and m[0] < e + near and m[1] > s - near]
        if len(around) >= 3:
            around.sort()
            half, run = sum(w for _, w in around) / 2, 0.0
            for centre, w in around:
                run += w
                if run >= half:
                    break
            if abs(p - centre) > 8 and e - s < 1.0:
                moved = p - 12 * round((p - centre) / 12)
                if moved % 12 in {q % 12 for q, _ in around} and moved != p and abs(moved - centre) <= 5 \
                        and p > centre and under(s, e, moved, v):
                    p = moved
                elif p < centre or (e - s < 0.5 and v < 0.8 * usual):
                    continue
        out.append((s, e, p, v))
    return out


def beat_strength(notes, y, sr, fps=50):
    """How much each moment sounds like a beat, 0-1: note starts (which soft strings and winds
    have even where there's no percussive attack) plus the usual onset strength."""
    import librosa
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

    n = int(len(y) / sr * fps) + 1
    starts = np.zeros(n)
    for s, e, p, a in notes:
        if int(round(s * fps)) < n:
            starts[int(round(s * fps))] += a * min(e - s, 0.5) * (1.5 if p < 55 else 1.0)   # bass marks the beat
    starts = gaussian_filter1d(starts, 1.2)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=sr // fps)[:n]
    env = np.pad(env, (0, n - len(env)))
    total = np.zeros(n)
    for x in (starts, env):   # each relative to the loudest nearby, so quiet passages count
        x = np.maximum(x - uniform_filter1d(x, fps), 0)
        total += x / (maximum_filter1d(x, 6 * fps) + 0.05 * x.max() + 1e-9)
    return np.clip(total / 2, 0, 1)


def track_beats(strength, fps=50, bpm=None, change=80.0):
    """Best path (Viterbi) through (tempo, position in the beat), the "bar pointer" model: the
    tempo may drift from beat to beat but pays for it, so it can't jump about. Returns times."""
    lo, hi = (bpm * 0.75, bpm * 1.33) if bpm else (50, 170)
    periods = np.arange(int(np.floor(60 * fps / hi)), int(np.ceil(60 * fps / lo)) + 1)
    first = np.concatenate([[0], np.cumsum(periods)[:-1]])
    last = first + periods - 1
    size = int(periods.sum())
    on = np.concatenate([np.arange(p) < max(1, p / 12) for p in periods])
    # Changing period between beats; and a mild preference for everyday tempos.
    ratio = periods[None, :] / periods[:, None]
    move = -change * np.abs(np.log(ratio))
    move -= np.log(np.exp(move).sum(1, keepdims=True))
    prior = -0.5 * (np.log2(60 * fps / periods / (bpm or 95)) / 0.7) ** 2 * 0.3
    x = np.clip(strength, 0.02, 0.98)
    yes, no = np.log(x), np.log((1 - x) / 11)
    score = np.zeros(size)
    came = np.zeros((len(x), len(periods)), dtype=np.int16)
    for t in range(len(x)):
        enter = score[last][:, None] + move
        best = enter.argmax(0)
        came[t] = best
        nxt = np.empty(size)
        nxt[1:] = score[:-1]
        nxt[first] = enter[best, np.arange(len(periods))] + prior
        score = nxt + np.where(on, yes[t], no[t])
        score -= score.max()
    state = int(score.argmax())
    k = int(np.searchsorted(first, state, side="right") - 1)
    pos, t, beats = state - first[k], len(x) - 1, []
    while t - pos >= 0:
        t -= pos
        beats.append(t / fps)
        k = came[t][k]
        t -= 1
        pos = periods[k] - 1
    return np.array(beats[::-1])


def follow_beats(notes, y, sr, bpm=None):
    """Beat times that follow the tempo as it changes, covering the whole recording, or None if
    the tempo is steady (one tempo throughout, as for songs, then gives cleaner rhythms)."""
    from scipy.ndimage import gaussian_filter1d

    beats = track_beats(beat_strength(notes, y, sr), bpm=bpm)
    if len(beats) < 8:
        return None
    even = np.polyval(np.polyfit(np.arange(len(beats)), beats, 1), np.arange(len(beats)))
    if np.abs(beats - even).max() < 0.12:
        return None
    beats = gaussian_filter1d(beats - even, 0.7, mode="nearest") + even   # 20 ms steps -> smooth
    end, a, b = len(y) / sr, beats[1] - beats[0], beats[-1] - beats[-2]
    head = beats[0] - a * np.arange(int(np.ceil(max(beats[0], 0) / a)), 0, -1)
    tail = beats[-1] + b * np.arange(1, int(max(end - beats[-1], 0) / b) + 3)
    return np.concatenate([head, beats, tail])
