"""Singing -> notes with GAME (https://github.com/openvpi/GAME, MIT), run from its ONNX release.

GAME is a model trained specifically to transcribe singing into note boundaries and pitches.
The upstream repo only ships a PyTorch inference path; this follows its documented ONNX
workflow (ONNX.md): encoder -> segmenter (D3PM refinement loop) -> estimator.

Model files: models/GAME-1.0.3-medium-onnx (release v1.0.3, sha256-verified on download).
"""
import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "GAME-1.0.3-medium-onnx"
MODEL_URL = "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip"
MODEL_SHA256 = "5b7a21e64c6310efac399f5d12838fffa70565be162436b5a4a65f290721e7d8"  # GitHub release digest


def ensure_model(model_dir: Path = MODEL_DIR):
    """Download the release once; refuse it unless its sha256 matches the pinned digest."""
    import hashlib
    import io
    import urllib.request
    import zipfile

    if (model_dir / "config.json").exists():
        return model_dir
    with urllib.request.urlopen(MODEL_URL, timeout=600) as r:
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f"GAME model checksum mismatch ({digest}); not using it")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        expected = {"config.json", "encoder.onnx", "segmenter.onnx", "estimator.onnx", "dur2bd.onnx", "bd2dur.onnx"}
        if {Path(n).name for n in names} != expected or any(".." in n or n.startswith("/") for n in names):
            raise RuntimeError(f"unexpected files in GAME model archive: {names}")
        z.extractall(model_dir.parent)
    return model_dir


def seeded(path: Path, seed: float = 1234.0) -> bytes:
    """The model with a fixed seed on its random ops (the segmenter's D3PM loop starts from
    random noise), so the same audio always gives the same notes. The file isn't modified."""
    import onnx

    model = onnx.load(str(path))
    for node in model.graph.node:
        if node.op_type.startswith("Random") or node.op_type in ("Bernoulli", "Multinomial"):
            node.attribute.extend([onnx.helper.make_attribute("seed", seed)])
    return model.SerializeToString()


READINGS = 5    # how many times each slice is read (see Game.run_chunk)
LEVEL = 0.15    # loudness (RMS) of the loud parts that recordings are brought to


def shorten(wav, sr, longest=25.0, least=10.0):
    """Cut a slice with no silence in it (a minute of unbroken singing needs over 10 GB) into
    pieces of at most `longest` seconds, at the quietest moments. Yields (start_s, piece)."""
    start, step = 0, int(0.02 * sr)
    while len(wav) - start > longest * sr:
        a, b = start + int(least * sr), min(start + int(longest * sr), len(wav) - int(2 * sr))
        loud = np.convolve(wav[a:b] ** 2, np.ones(4 * step), "same")[::step]
        cut = a + int(np.argmin(loud)) * step
        yield start / sr, wav[start:cut]
        start = cut
    yield start / sr, wav[start:]


def agree(heard, dur, hop=0.01, near=0.06):
    """What most readings of the same audio agree on: note starts that at least half of them
    have (within `near` seconds, at their median time), and for each stretch between those, the
    pitch (or rest) most of them hear there."""
    n = int(dur / hop) + 1
    pitch = np.full((len(heard), n), np.nan)
    for row, notes in zip(pitch, heard):
        for s, e, p in notes:
            row[int(round(s / hop)):max(int(round(e / hop)), int(round(s / hop)) + 1)] = p
    # Changes: note starts, and ends that lead into a rest.
    edges = sorted((t, r) for r, notes in enumerate(heard)
                   for t in {round(x, 3) for s, e, _ in notes for x in (s, e)})
    cuts, used = [], np.zeros(len(edges), bool)
    times = np.array([t for t, _ in edges])
    while len(edges):   # the most agreed-on cut first
        lo, hi = np.searchsorted(times, times - near / 2), np.searchsorted(times, times + near / 2, side="right")
        votes = [len({edges[k][1] for k in range(a, b) if not used[k]}) if not used[i] else 0
                 for i, (a, b) in enumerate(zip(lo, hi))]
        i = int(np.argmax(votes))
        if votes[i] * 2 < len(heard):
            break
        group = [k for k in range(lo[i], hi[i]) if not used[k]]
        cuts.append(float(np.median(times[group])))
        used[(times > cuts[-1] - near) & (times < cuts[-1] + near)] = True
    out = []
    cuts = sorted({0.0, *cuts, dur})
    for s, e in zip(cuts, cuts[1:]):
        part = pitch[:, int(round(s / hop)):int(round(e / hop))]
        if not part.size:
            continue
        sung = part[~np.isnan(part)]
        if len(sung) * 2 < part.size:
            continue
        semis, count = np.unique(np.round(sung), return_counts=True)
        best = semis[count.argmax()]
        out.append((s, e, float(np.median(sung[np.abs(sung - best) <= 0.75]))))
    return out


class Game:
    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort

        self.config = json.loads((model_dir / "config.json").read_text())
        self.sr = self.config["samplerate"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        load = lambda name: ort.InferenceSession(str(model_dir / f"{name}.onnx"), opts,
                                                 providers=["CPUExecutionProvider"])
        self.encoder, self.estimator = load("encoder"), load("estimator")
        self.segmenter = ort.InferenceSession(seeded(model_dir / "segmenter.onnx"), opts,
                                              providers=["CPUExecutionProvider"])
        self.dur2bd, self.bd2dur = load("dur2bd"), load("bd2dur")

    def run_chunk(self, wav, known_durations=None, language="en", steps=1,
                  seg_threshold=0.2, seg_radius=0.02, est_threshold=0.2, readings=1):
        """One slice -> notes [(start_s, end_s, pitch)]. Where notes begin is worked out from
        random noise, so two readings of the same audio differ (4-9% of pitches): with
        `readings` > 1 it's read that many times and the readings vote (see agree). Several
        readings of one step each settle on the same notes as many of the usual 8 steps, in
        the time of one."""
        f32 = np.float32
        dur = len(wav) / self.sr
        x_seg, x_est, mask_t = self.encoder.run(None, {"waveform": wav[None].astype(f32),
                                                       "duration": np.array([dur], f32)})
        known = np.array([known_durations or [dur]], f32)
        known_bd = self.dur2bd.run(None, {"durations": known, "maskT": mask_t})[0]
        lang = np.array([self.config["languages"].get(language, 0) if self.config["languages"] else 0], np.int64)
        heard = []
        for _ in range(readings):   # one after another: memory grows fast with a slice's length
            bd = known_bd
            for i in range(steps if self.config.get("loop") else 1):   # D3PM: t from 0 (noise) towards 1
                feeds = {"x_seg": x_seg, "language": lang, "known_boundaries": known_bd, "maskT": mask_t,
                         "threshold": np.array(seg_threshold, f32),
                         "radius": np.array(round(seg_radius / self.config["timestep"]), np.int64)}
                if self.config.get("loop"):
                    feeds.update(prev_boundaries=bd, t=np.array([i / steps], f32))
                bd = self.segmenter.run(None, feeds)[0]
            durations, mask_n = self.bd2dur.run(None, {"boundaries": bd, "maskT": mask_t})
            presence, scores = self.estimator.run(None, {
                "x_est": x_est, "boundaries": bd, "maskT": mask_t, "maskN": mask_n,
                "threshold": np.array(est_threshold, f32)})
            notes, t = [], 0.0
            for d, valid, voiced, pitch in zip(durations[0], mask_n[0], presence[0], scores[0]):
                if not valid:
                    break
                if voiced:
                    notes.append((t, t + float(d), float(pitch)))
                t += float(d)
            heard.append(notes)
        return heard[0] if readings == 1 else agree(heard, dur)

    def transcribe(self, path: Path, language="en", readings=READINGS):
        """Whole file: sliced at silences like upstream, notes in seconds from the file start."""
        import librosa
        from game_slicer import Slicer

        wav, _ = librosa.load(str(path), sr=self.sr, mono=True)
        # The slicer's idea of silence and the model's hearing both depend on the level, so a quiet
        # recording is brought up to a usual one (by its loud parts: silence stays silent).
        level = librosa.feature.rms(y=wav, frame_length=2048, hop_length=1024)[0]
        wav = wav * min(LEVEL / (np.percentile(level, 90) + 1e-9), 100.0)
        slicer = Slicer(sr=self.sr, threshold=-40., min_length=1000, min_interval=200, max_sil_kept=100)
        notes = []
        pieces = [(c["offset"] + at, part) for c in slicer.slice(wav) for at, part in shorten(c["waveform"], self.sr)]
        for off, part in pieces:
            notes += [(s + off, e + off, p) for s, e, p in self.run_chunk(part, language=language, readings=readings)]
        return notes
