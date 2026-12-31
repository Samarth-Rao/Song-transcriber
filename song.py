#!/usr/bin/env python3
"""Turn a song (file or link) into sheet music for one isolated part, or split it into parts.

Pipeline: yt-dlp (optional) -> Demucs (stem separation) -> Basic Pitch (audio -> notes)
          -> quantize to a beat grid -> music21 (MusicXML) -> Verovio + cairosvg (PDF)

When done it opens a local viewer (viewer.py) with transpose buttons, e.g. for alto sax.
"""
import argparse
import copy
import contextlib
import io
import json
import logging
import tempfile
import math
import re
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path

import viewer

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent
PARTS = ["vocals", "bass", "other", "guitar", "piano", "melody"]   # melody: instrumental music
MONOPHONIC = {"vocals", "bass", "melody"}
# Rough pitch ranges (Hz) per part, to cut down on junk notes.
FREQ_RANGE = {"vocals": (80, 1100), "bass": (30, 400)}


class PipelineError(Exception):
    """A user-facing failure (bad link, no notes found...)."""


log_sink = None  # set by the viewer to collect progress messages for the web page


def log(msg):
    print(f"==> {msg}", flush=True)
    if log_sink is not None:
        log_sink.append(msg)


# ---------------------------------------------------------------- input / separation

YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def clean_url(url: str) -> str:
    """Reduce a YouTube link to just its video, dropping &list=, &start_radio=, &t=, etc.

    Pasted links from a mix or radio otherwise risk pulling the whole playlist.
    Non-YouTube links are returned unchanged (yt-dlp still gets --no-playlist).
    """
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        parts = parsed.path.strip("/").split("/")
        if parts[0] == "watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif parts[0] in ("shorts", "embed", "live", "v") and len(parts) > 1:
            video_id = parts[1]
        else:
            video_id = ""
    else:
        return url.strip()
    if not YOUTUBE_ID.match(video_id):
        raise PipelineError("That link doesn't point to a single video (is it a playlist?). "
                            "Open the song itself on YouTube and copy that link.")
    return f"https://www.youtube.com/watch?v={video_id}"


def run_ffmpeg(args: list, **kw) -> subprocess.CompletedProcess:
    """Run ffmpeg or ffprobe (output captured), saying so plainly when the tool itself is
    missing or won't start, instead of blaming the file. It won't start when Homebrew has
    upgraded a library it links to (x265, say) without rebuilding it: macOS kills it
    before it reads anything."""
    try:
        result = subprocess.run(args, capture_output=True, **kw)
    except FileNotFoundError:
        raise PipelineError(f"{args[0]} isn't installed. Install it with: brew install ffmpeg") from None
    err = result.stderr if isinstance(result.stderr, str) else result.stderr.decode(errors="replace")
    if result.returncode < 0 or "Library not loaded" in err:
        why = next((line.strip() for line in err.splitlines() if "Library not loaded" in line),
                   f"it stopped with signal {-result.returncode}")
        raise PipelineError(f"{args[0]} won't start on this computer ({why}).\n\n"
                            "Updating it usually fixes this: brew upgrade ffmpeg")
    return result


def decode_clean(src: Path, dest: Path, headroom_db=1.0) -> Path:
    """Decode any audio file to a 16-bit WAV without clipping.

    Lossy formats (YouTube's Opus, MP3, AAC) often decode to peaks above full scale; a plain
    16-bit conversion chops those off, which sounds like clicks and crackle. Decode at full
    precision first and, if needed, turn the whole track down so its peak sits `headroom_db`
    below full scale.
    """
    import numpy as np
    import soundfile as sf

    has_audio = run_ffmpeg(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=codec_type", "-of", "csv=p=0", str(src)], text=True).stdout.strip()
    if not has_audio:
        raise PipelineError(f"{src.name} has no audio track (or isn't an audio/video file).")
    # Any format ffmpeg reads (it reads nearly all of them), as 44.1 kHz stereo float.
    out = run_ffmpeg(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0", "-f", "f32le",
                      "-ac", "2", "-ar", "44100", "-"])
    if out.returncode != 0 or not out.stdout:
        raise PipelineError(f"Couldn't decode {src.name}: {out.stderr.decode().strip()[-300:]}")
    rate = 44100
    x = np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, 2)
    peak = float(np.abs(x).max()) or 1.0
    gain = min(1.0, 10 ** (-headroom_db / 20) / peak)
    if gain < 1.0:
        log(f"Lowered the level {-20 * np.log10(gain):.1f} dB so the decoded audio doesn't clip")
    sf.write(str(dest), x * gain, rate, subtype="PCM_16")
    return dest


# Sites yt-dlp (the open-source downloader used here) downloads from reliably, by host -
# each checked working. Only links to these are accepted; anything else gets a clear message.
DOWNLOAD_SITES = {
    "youtube.com": "YouTube", "youtu.be": "YouTube", "music.youtube.com": "YouTube Music",
    "youtube-nocookie.com": "YouTube", "soundcloud.com": "SoundCloud", "on.soundcloud.com": "SoundCloud",
    "bandcamp.com": "Bandcamp", "dailymotion.com": "Dailymotion", "dai.ly": "Dailymotion",
    "archive.org": "Internet Archive", "mixcloud.com": "Mixcloud",
}
# Streaming services that don't allow downloads: their links are looked up by title and artist
# and the same song is fetched from YouTube instead.
LOOKUP_SITES = {"open.spotify.com": "Spotify", "music.apple.com": "Apple Music",
                "deezer.com": "Deezer", "tidal.com": "TIDAL", "listen.tidal.com": "TIDAL"}


def single_song_path(site: str, path: str, query: str) -> bool:
    """Whether a link's path is one song (not a playlist, album or profile) on that site."""
    seg = [p for p in path.split("/") if p]
    if site == "SoundCloud":     # /<user>/<track>; /<user>/sets/<set> is a playlist
        return len(seg) >= 2 and seg[1] not in ("sets", "albums", "tracks", "likes", "reposts")
    if site == "Bandcamp":
        return "track" in seg
    if site in ("Spotify", "Deezer", "TIDAL"):
        return "track" in seg
    if site == "Apple Music":
        return "song" in seg or ("album" in seg and "i=" in query)
    if site == "Mixcloud":       # /<user>/<mix>/
        return len(seg) >= 2 and seg[0] not in ("discover", "categories")
    return True


def site_of(host: str):
    """('download' | 'lookup', site name) for a link's host, or None."""
    host = host.lower().removeprefix("www.").removeprefix("m.")
    for table, kind in ((DOWNLOAD_SITES, "download"), (LOOKUP_SITES, "lookup")):
        for domain, name in table.items():
            if host == domain or host.endswith("." + domain):
                return kind, name
    return None


def supported_sites() -> str:
    names = list(dict.fromkeys([*DOWNLOAD_SITES.values(), *LOOKUP_SITES.values()]))
    return ", ".join(names)


def song_link(url: str):
    """Check a pasted link and reduce it to one song. Returns (kind, site, url)."""
    from urllib.parse import urlparse, urlunparse

    url = url.strip()
    parsed = urlparse(url)
    site = site_of(parsed.hostname or "")
    if not site:
        raise PipelineError(f"Links from {parsed.hostname or 'that site'} aren't supported. "
                            f"Try one from: {supported_sites()}. Or download the audio and choose the file.")
    kind, name = site
    if name.startswith("YouTube"):
        return kind, name, clean_url(url)
    if not single_song_path(name, parsed.path, parsed.query):
        raise PipelineError(f"That {name} link isn't a single song (is it a playlist, album or profile?). "
                            "Open the song itself and copy that link.")
    # Drop tracking / "playing from this playlist" parameters (SoundCloud's ?in=, ?si=, ...);
    # Apple Music's ?i= is the song within an album page, so it stays.
    query = parsed.query if name == "Apple Music" else ""
    return kind, name, urlunparse(parsed._replace(query=query, fragment=""))


def lookup_song(site: str, url: str):
    """(artist, title, seconds or None) for a streaming-service song link, read from its
    public page / API (no account needed)."""
    import html
    import urllib.request

    ua = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=ua), timeout=20).read().decode("utf-8", "ignore")
    try:
        if site == "Spotify":
            m = re.search(r"/track/([A-Za-z0-9]+)", url)
            if m:
                page = get(f"https://open.spotify.com/embed/track/{m.group(1)}")
                data = json.loads(re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', page, re.S).group(1))
                ent = data["props"]["pageProps"]["state"]["data"]["entity"]
                return ", ".join(a["name"] for a in ent.get("artists", [])), ent["name"], (ent.get("duration") or 0) / 1000 or None
        elif site == "Deezer":
            m = re.search(r"/track/(\d+)", url)
            if m:
                t = json.loads(get(f"https://api.deezer.com/track/{m.group(1)}"))
                if "title" in t:
                    return t["artist"]["name"], t["title"], t.get("duration")
        else:   # Apple Music, TIDAL: "<title> by <artist> on ..." in the page's og:title / title
            page = get(url)
            meta = re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]*)"', page)
            text = html.unescape(meta.group(1) if meta else re.search(r"<title[^>]*>(.*?)</title>", page, re.S).group(1))
            text = text.replace("\xa0", " ").strip("\u200e ")
            m = re.match(r"(.+?) by (.+?) on (Apple Music|TIDAL)", text) or re.match(r"(.+?) - Song.*? by (.+?) - Apple Music", text)
            if m:
                dur = re.search(r"Duration:? (\d+):(\d\d)", page)
                return m.group(2), m.group(1), int(dur.group(1)) * 60 + int(dur.group(2)) if dur else None
            m = re.match(r"(.+?) - (.+)", text)     # TIDAL's og:title is "Artist - Title"
            if m:
                return m.group(1), m.group(2), None
    except Exception as e:
        raise PipelineError(f"Couldn't read the song's details from {site} ({e}). "
                            "Paste a YouTube link for it instead.")
    raise PipelineError(f"Couldn't find a song on that {site} page. Copy the link of a single song.")


def youtube_match(artist: str, title: str, seconds=None) -> str:
    """URL of the YouTube video that best matches a song: of the top search results, the
    first whose length is within 10 s of the song's (studio recordings, not live versions)."""
    result = subprocess.run(["yt-dlp", "--flat-playlist", "-J", f"ytsearch5:{artist} - {title} audio"],
                            capture_output=True, text=True)
    try:
        entries = [e for e in json.loads(result.stdout).get("entries", []) if e.get("id")]
    except json.JSONDecodeError:
        entries = []
    if not entries:
        raise PipelineError(f"Couldn't find \"{title}\" by {artist} on YouTube. Paste a YouTube link instead.")
    if seconds:
        close = [e for e in entries if e.get("duration") and abs(e["duration"] - seconds) <= 10]
        entries = close or entries
    best = entries[0]
    log(f"Matched on YouTube: {best.get('title', best['id'])}")
    return f"https://www.youtube.com/watch?v={best['id']}"


def ytdlp_failure(stderr: str) -> str:
    """What to tell the user when a yt-dlp download fails: its ERROR lines (not the warnings
    printed around them), and what to do, in plain words for YouTube's bot check."""
    errors = [line.removeprefix("ERROR:").strip() for line in stderr.splitlines() if line.startswith("ERROR:")]
    detail = "\n".join(errors) or stderr.strip()[-600:]
    outdated = "older than 90 days" in stderr   # yt-dlp's own warning about its version
    update = "Your yt-dlp is out of date, and updating usually fixes this: brew upgrade yt-dlp"
    if "Sign in to confirm" in detail:
        return ("YouTube asked for a sign-in to prove this isn't a bot, so it wouldn't send the audio.\n\n"
                + (update if outdated else
                   "YouTube is blocking downloads from your network for now. Try again later, "
                   "or choose the song as a file instead."))
    return (f"yt-dlp couldn't download that link:\n{detail}\n\n"
            + (update if outdated else "If the site changed something, updating usually fixes it: brew upgrade yt-dlp"))


def fetch_audio(source: str, out_root: Path) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    if re.match(r"https?://", source.strip()):
        kind, site, url = song_link(source)
        if kind == "lookup":
            artist, title, seconds = lookup_song(site, url)
            log(f"{site} doesn't allow downloads, so looking up \"{title}\" by {artist} on YouTube")
            url = youtube_match(artist, title, seconds)
        log(f"Downloading audio from {url}")
        tmpl = str(out_root / "%(title).150B.%(ext)s")
        # Original audio stream (no conversion by yt-dlp - see decode_clean). One item only,
        # whatever the link turns out to be.
        result = subprocess.run(
            ["yt-dlp", "-f", "bestaudio/best", "--no-playlist", "--playlist-items", "1", "--max-downloads", "1",
             "--print", "after_move:filepath", "-o", tmpl, url],
            capture_output=True, text=True,
        )
        # 101 = stopped at --max-downloads, i.e. success
        if result.returncode not in (0, 101) or not result.stdout.strip():
            raise PipelineError(ytdlp_failure(result.stderr))
        original = Path(result.stdout.strip().splitlines()[-1])
        audio = decode_clean(original, original.with_suffix(".wav"))
        if original != audio:
            original.unlink()
        audio.with_suffix(".url").write_text(url)   # lets us fetch its captions later
        return audio
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise PipelineError(f"File not found: {path}")
    # Work from a clean WAV copy; the original file is left untouched.
    dest = out_root / f"{path.stem}.wav"
    if path == dest:
        return dest
    if not dest.exists() or dest.stat().st_mtime < path.stat().st_mtime:
        decode_clean(path, dest)
    return dest


def separate(audio: Path, part: str, out_dir: Path) -> Path:
    model = "htdemucs_6s" if part in ("guitar", "piano") else "htdemucs"
    stem = out_dir / "separated" / model / audio.stem / f"{part}.wav"
    if stem.exists():
        log(f"Using cached {part} stem")
        return stem
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"Separating '{part}' with Demucs ({model} on {device}) - this takes a minute")
    result = subprocess.run(
        [sys.executable, "-m", "demucs", "-n", model, "--two-stems", part,
         "-d", device, "-o", str(out_dir / "separated"), str(audio)],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not stem.exists():
        raise PipelineError("Demucs failed:\n" + "\n".join(result.stderr.strip().splitlines()[-15:]))
    return stem


def whole_recording(audio: Path, out_dir: Path) -> Path:
    """The full recording in the place a stem would be, for the main melody of instrumental
    music: Demucs is trained on pop songs and would cut an orchestra up arbitrarily."""
    import os
    import shutil

    stem = out_dir / "separated" / "full" / audio.stem / "melody.wav"
    if not stem.exists() or stem.stat().st_mtime < audio.stat().st_mtime:
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.unlink(missing_ok=True)
        try:
            os.link(audio, stem)   # same file, no extra disk space
        except OSError:
            shutil.copy2(audio, stem)
    return stem


# ---------------------------------------------------------------- splitting into parts

SPLIT_MODELS = {   # Demucs models: parts each one separates
    "htdemucs": ["vocals", "drums", "bass", "other"],
    "htdemucs_6s": ["vocals", "drums", "bass", "guitar", "piano", "other"],
}


def split_dir(audio: Path, model: str) -> Path:
    return ROOT / "output" / audio.stem / "separated" / model / audio.stem


def split_parts(audio: Path, model: str) -> list[str]:
    """Parts already separated for this song with this model (empty if not split yet)."""
    d = split_dir(audio, model)
    parts = [p for p in SPLIT_MODELS[model] if (d / f"{p}.wav").exists()]
    if len(parts) < len(SPLIT_MODELS[model]):
        return []
    return parts + [p for p in ("lead_vocals", "backing_vocals") if (d / f"{p}.wav").exists()]


def split_song(source: str, model="htdemucs", vocal_layers=False) -> Path:
    """Separate a song into all of a model's parts (and optionally the vocals into lead and
    backing). Returns the song's audio path."""
    import numpy as np
    import soundfile as sf

    audio = fetch_audio(source, ROOT / "output" / "_downloads")
    d = split_dir(audio, model)
    if not split_parts(audio, model):
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        n = len(SPLIT_MODELS[model])
        log(f"Splitting into {n} parts with Demucs ({model} on {device}) - this takes a minute or two")
        result = subprocess.run(
            [sys.executable, "-m", "demucs", "-n", model, "-d", device,
             "-o", str(d.parent.parent), str(audio)], capture_output=True, text=True)
        if result.returncode != 0 or not split_parts(audio, model):
            raise PipelineError("Demucs failed:\n" + "\n".join(result.stderr.strip().splitlines()[-15:]))
    if vocal_layers and not (d / "backing_vocals.wav").exists():
        import karaoke
        log("Splitting the vocals into lead and backing")
        lead, back = karaoke.split(d / "vocals.wav")
        for name, y in (("lead_vocals", lead), ("backing_vocals", back)):
            sf.write(d / f"{name}.wav", np.clip(y.T, -1, 1), karaoke.SR, subtype="PCM_16")
    log("Done")
    return audio


def mix_parts(audio: Path, model: str, gains: dict, dest: Path) -> Path:
    """Sum the chosen parts at the given gains (1 = as in the song) into a 16-bit WAV, turned
    down as a whole only if the sum would clip. Lead/backing vocals replace "vocals"."""
    import numpy as np
    import soundfile as sf

    d = split_dir(audio, model)
    mix = None
    for part, gain in gains.items():
        path = d / f"{part}.wav"
        if gain <= 0 or not path.exists():
            continue
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mix = y * gain if mix is None else mix[:len(y)] + y[:len(mix)] * gain
    if mix is None:
        y, sr = sf.read(str(d / f"{SPLIT_MODELS[model][0]}.wav"), dtype="float32", always_2d=True)
        mix = np.zeros_like(y)
    peak = float(np.abs(mix).max())
    if peak > 0.99:
        mix *= 0.99 / peak
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), mix, sr, subtype="PCM_16")
    return dest


# ---------------------------------------------------------------- transcription

def transcribe(stem: Path, part: str, mono: bool, words=()):
    """Returns (notes, scored): notes as (start_s, end_s, midi_pitch, strength, connected),
    sorted by start. `scored` means strength is a confidence (see note_confidence), not loudness.

    `connected` means the note follows the previous one without a break in the sound
    (sung on one breath / a bend), which is notated as a slur and played legato.
    """
    if part == "vocals" and mono:
        try:
            import importlib.util
            import game
            if importlib.util.find_spec("onnxruntime") is None:
                raise ImportError("onnxruntime isn't installed")
            game.ensure_model()
        except Exception as e:   # can't install/load the model: fall back to CREPE only
            log(f"GAME unavailable ({e}); using CREPE pitch tracking instead")
            notes, scored = transcribe_vocals(stem), False
        else:
            notes, scored = transcribe_vocals_ensemble(voice_track(stem), words), True
    else:
        notes, scored = transcribe_basic_pitch(stem, part, mono), False
    before = len(notes)
    notes = loudness_gate(stem, notes)
    if before - len(notes):
        log(f"Dropped {before - len(notes)} notes where the {part} track is near-silent")
    return notes, scored


def transcribe_melody(stem: Path, bpm=None):
    """Main melody of an instrumental recording (see melody.py). Returns (notes, beats): beats
    are the times of each beat where the tempo moves, None where it's steady."""
    import librosa
    import melody

    heard = [n[:4] for n in transcribe_basic_pitch(stem, "melody", False)]
    log("Picking out the main melody")
    y, sr = librosa.load(str(stem), sr=22050, mono=True)
    line = melody.join_wobbles(melody.tidy_leaps(melody.pick_melody(heard), heard), y, sr)
    log("Following the tempo")
    return [(*n, False) for n in line], melody.follow_beats(heard, y, sr, bpm)


def warp_to_beats(beats, bpm, probs=None):
    """For music whose tempo moves: functions from audio time to "score time", where every beat
    lasts 60 / bpm, and back; and chord probabilities resampled to score time. The rest of the
    pipeline then works as if the tempo were steady."""
    import numpy as np
    import chords as btc

    at = np.arange(len(beats)) * 60.0 / bpm
    to_score = lambda t: float(np.interp(t, beats, at))
    def to_audio(t):   # carries on at the first / last tempo beyond the ends
        if t < 0:
            return float(beats[0] + t * bpm / 60 * (beats[1] - beats[0]))
        if t > at[-1]:
            return float(beats[-1] + (t - at[-1]) * bpm / 60 * (beats[-1] - beats[-2]))
        return float(np.interp(t, at, beats))
    if probs is not None:
        frames = np.interp(np.arange(0, at[-1], btc.FRAME_S), at, beats) / btc.FRAME_S
        probs = probs[np.clip(np.round(frames).astype(int), 0, len(probs) - 1)]
    return to_score, to_audio, probs


def transcribe_basic_pitch(stem: Path, part: str, mono: bool):
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    log("Transcribing notes with Basic Pitch")
    fmin, fmax = FREQ_RANGE.get(part, (None, None))
    # Off standard tuning: listen to a copy played slightly faster or slower to put it right.
    speed = 2 ** (-tuning_of(stem) / 12)
    with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp:  # basic-pitch prints debug info
        heard = stem
        if speed != 1:
            import librosa
            import soundfile
            y, sr = librosa.load(str(stem), sr=22050, mono=True)
            heard = Path(tmp) / "tuned.wav"
            soundfile.write(heard, librosa.resample(y, orig_sr=sr * speed, target_sr=sr), sr)
        _, _, events = predict(
            str(heard), ICASSP_2022_MODEL_PATH,
            onset_threshold=0.6 if mono else 0.5,
            frame_threshold=0.3,
            minimum_note_length=100 if mono else 80,
            minimum_frequency=fmin, maximum_frequency=fmax,
        )
    notes = sorted((float(s) * speed, float(e) * speed, int(p), float(a)) for s, e, p, a, *_ in events)
    if mono:
        notes = to_monophonic(notes)
    return [(s, e, p, a, False) for s, e, p, a in notes]


def find_tuning(audio: Path, stem: Path, least=0.15):
    """Semitones a recording is away from standard tuning (A = 440), saved beside its stem for
    tuning_of. Old records and sped-up uploads can sit between two keys, where rounding each
    note to the nearest semitone sends some up and some down. 0 when it's close (< `least`)."""
    import librosa

    y, sr = librosa.load(str(audio), sr=22050, mono=True, duration=180)
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    tuning = tuning if abs(tuning) >= least else 0.0
    if tuning:
        log(f"The recording is {abs(tuning) * 100:.0f} cents {'sharp' if tuning > 0 else 'flat'}: allowing for that")
    stem.with_name("tuning.txt").write_text(str(tuning))


def tuning_of(stem: Path) -> float:
    f = stem.with_name("tuning.txt")
    return float(f.read_text()) if f.exists() else 0.0


def voice_track(stem: Path, leaky=21.0, voiced=5.0, strength=1.5) -> Path:
    """The vocals to listen to for notes: the separated track itself or, when the band clearly
    leaks into it (less than `leaky` dB below the voice), a copy with the leak taken out. Below
    `voiced` dB there's hardly a voice to save. Playback keeps the separated track."""
    import librosa
    import soundfile as sf
    import leak

    band, cleaned = stem.with_name(f"no_{stem.name}"), stem.with_name(f"heard_{stem.name}")
    if stem.name != "vocals.wav" or not band.exists():
        return stem
    if cleaned.exists() and cleaned.stat().st_mtime >= stem.stat().st_mtime:
        return cleaned
    (v, sr), (b, _) = (librosa.load(p, sr=44100, mono=True) for p in (stem, band))
    level = leak.leak_level(v, b, sr)
    if not voiced <= level < leaky:
        return stem
    log(f"The band leaks into the vocals ({level:.0f} dB below them): taking it out first")
    sf.write(cleaned, leak.remove_leak(v, b, strength), sr)
    return cleaned


def crepe_pitch(stem: Path, hop=0.01):
    """CREPE f0 (Hz, as if in standard tuning) and periodicity (voicing confidence) every `hop`
    seconds."""
    import librosa
    import torch
    import torchcrepe

    import numpy as np

    y, _ = librosa.load(str(stem), sr=16000, mono=True)
    # Cached next to the stem, so finding grace notes later doesn't need another pass.
    cache = stem.with_name(f"{stem.stem}.crepe{int(hop * 1000)}ms.npy")
    if cache.exists() and cache.stat().st_mtime >= stem.stat().st_mtime:
        f0, per = np.load(cache)
        return y, f0 * 2 ** (-tuning_of(stem) / 12), per
    log("Tracking vocal pitch with CREPE")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    f0, per = torchcrepe.predict(torch.tensor(y)[None], 16000, hop_length=int(16000 * hop),
                                 fmin=65, fmax=1000, model="full", batch_size=1024,
                                 device=device, return_periodicity=True)
    per = torchcrepe.filter.median(per, 3)[0].cpu().numpy()
    f0 = torchcrepe.filter.mean(f0, 3)[0].cpu().numpy()
    np.save(cache, np.stack([f0, per]))
    return y, f0 * 2 ** (-tuning_of(stem) / 12), per


def find_graces(notes, f0, per, hop=0.01, min_slide=0.06, max_slide=0.25, min_dev=1.5, max_dev=4.5):
    """Scoops into notes, as {note start: pitch the voice slid in from}.

    A scoop is a note whose pitch starts `min_dev`-`max_dev` semitones off (above or below) and
    takes `min_slide`-`max_slide` s to arrive, then is held at least that long. Shorter
    wobbles are just the attack. A slide that starts where the previous note left off (sung
    straight on from it) is a legato connection, not a grace note."""
    import numpy as np

    midi = np.where((per > 0.45) & (f0 > 0), 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    graces = {}
    for i, (s, e, p, *_) in enumerate(notes):
        a = int(round(s / hop))
        look = min(int(max_slide / hop), int((e - s) / hop) // 2)
        dev = midi[a:a + look] - p
        arrived = np.where(np.abs(dev) < 0.5)[0]
        if not len(arrived):
            continue
        k = arrived[0]
        pre = dev[:k][~np.isnan(dev[:k])]
        if not min_slide / hop <= k or len(pre) < 4 or (e - s) - k * hop < k * hop:
            continue
        lead = float(np.median(pre[:max(3, len(pre) // 2)]))
        if not min_dev <= abs(lead) <= max_dev:
            continue
        from_pitch = p + round(lead)
        if i and s - notes[i - 1][1] < 0.08 and abs(notes[i - 1][2] - from_pitch) <= 1:
            continue
        graces[s] = from_pitch
    return graces


def add_graces(sidecar_path: Path):
    """Find scoops for an already-transcribed vocal part (see find_graces) and store them."""
    info = json.loads(sidecar_path.read_text())
    _, f0, per = crepe_pitch(voice_track(Path(info["stem"])))
    off = info["audio_offset"]
    notes = [(s + off, e + off, p) for s, e, p, *_ in info["notes"]]
    info["graces"] = [[round(s - off, 4), p] for s, p in find_graces(notes, f0, per).items()]
    sidecar_path.write_text(json.dumps(info))
    return len(info["graces"])


def syllable_count(text):
    """Roughly how many sung syllables a word has: vowel groups in Latin script, one per
    character in Chinese or Korean, one per mora in Japanese kana."""
    import re

    asian = re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text)
    if asian:
        return max(1, len([c for c in asian if c not in SMALL_KANA]))
    return max(1, len(re.findall(r"[aeiouy]+", text.lower().rstrip("e") or text.lower())))


SMALL_KANA = set("ゃゅょぁぃぅぇぉゎっャュョァィゥェォヮッー")
# Particles are sung the way they sound, not the way the kana is romanised.
PARTICLES = {"は": "wa", "を": "o", "へ": "e"}


def japanese_words(segments):
    """Whisper's Japanese "words" are pieces of a word (a kana or two, a kanji): written in
    romaji, one lyric per piece, the way Japanese vocal music puts a syllable under each note.
    A piece starting with ん or a small kana belongs to the one before. Kanji need the words
    around them to be read right, so pykakasi reads the phrase as a whole and a word with
    kanji is one lyric over all its pieces. English stays as Whisper heard it.
    Returns (start_s, end_s, syllables, text)."""
    import re
    import pykakasi

    kks = pykakasi.kakasi()
    kanji = re.compile(r"[\u3400-\u9fff]")
    roman = lambda t: (PARTICLES.get(t) or "".join(c["hepburn"] for c in kks.convert(t))).strip('.,!?;:"、。「」 ')
    mora = lambda t: max(1, len([c for c in t if c not in SMALL_KANA and not c.isspace()]))
    words = []
    for seg in segments:
        pieces = []   # [text, start_s, end_s]
        for w in seg["words"]:
            t = w["word"].strip().strip('、。「」')
            if not t:
                continue
            latin = re.search(r"[A-Za-z]", t)
            prev_latin = pieces and re.search(r"[A-Za-z]", pieces[-1][0])
            if latin and prev_latin and not w["word"].startswith(" "):   # "St" + "ay"
                pieces[-1][0] += t
                pieces[-1][2] = float(w["end"])
            elif not latin and pieces and t[0] in SMALL_KANA | set("んン") and not prev_latin:
                pieces[-1][0] += t
                pieces[-1][2] = float(w["end"])
            else:
                pieces.append([t, float(w["start"]), float(w["end"])])
        i = 0
        while i < len(pieces):
            if re.search(r"[A-Za-z]", pieces[i][0]):
                t = pieces[i][0].strip('.,!?;:"')
                words.append((pieces[i][1], pieces[i][2], syllable_count(t), t))
                i += 1
                continue
            j = i
            while j < len(pieces) and not re.search(r"[A-Za-z]", pieces[j][0]):
                j += 1
            run = pieces[i:j]
            text, bounds = "", []
            for t, *_ in run:
                bounds.append((len(text), len(text) + len(t)))
                text += t
            claimed, at = set(), 0
            for chunk in kks.convert(text):
                pos = text.find(chunk["orig"], at)
                if pos < 0:
                    continue
                at = pos + len(chunk["orig"])
                span = [k for k, (a, b) in enumerate(bounds) if a < at and b > pos and k not in claimed]
                if not span:
                    continue
                if kanji.search(chunk["orig"]):
                    claimed.update(span)
                    r = chunk["hepburn"].strip('.,!?;:"、。「」 ')
                    if r:
                        words.append((run[span[0]][1], run[span[-1]][2], mora(chunk["hira"] or r), r))
                    continue
                for k in span:
                    claimed.add(k)
                    t = run[k][0]
                    if kanji.search(t):   # a piece shared with a kanji word: read in that word
                        continue
                    r = roman(t)
                    if r:
                        words.append((run[k][1], run[k][2], mora(t), r))
            i = j
    return sorted(words)


def song_language(model, audio, sr=16000):
    """The language sung, from Whisper's language detection on 30 s clips at five points of
    the song (the start is often instrumental)."""
    import whisper

    votes = {}
    for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
        a = int(len(audio) * frac)
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio[a:a + 30 * sr]), model.dims.n_mels)
        _, probs = model.detect_language(mel.to(model.device))
        for lang, p in probs.items():
            votes[lang] = votes.get(lang, 0.0) + p
    return max(votes, key=votes.get)


def whisper_words(stem: Path):
    """(language, words) from Whisper, words as (start_s, end_s, syllables, text); cached next
    to the stem. English songs use the English-only model (better at English); others the
    multilingual one, with Japanese written in romaji (see japanese_words)."""
    cache = stem.with_name(stem.stem + ".whisper.json")
    if cache.exists():
        cached = json.loads(cache.read_text())
        return cached["language"], [tuple(w) for w in cached["words"]]
    import whisper

    log("Finding the language and word timings with Whisper")
    model = whisper.load_model("small", device="cpu")   # whisper verifies the download's sha256
    audio = whisper.load_audio(str(stem))
    lang = song_language(model, audio)
    log(f"Sung in {whisper.tokenizer.LANGUAGES.get(lang, lang).title()}")
    if lang == "en":
        model = whisper.load_model("small.en", device="cpu")
    result = model.transcribe(audio, word_timestamps=True, fp16=False, language=lang,
                              condition_on_previous_text=False)
    if lang == "ja":
        words = japanese_words(result["segments"])
    else:
        words = []
        for seg in result["segments"]:
            for w in seg["words"]:
                text = w["word"].strip().strip('.,!?;:"、。')
                if text:
                    words.append((float(w["start"]), float(w["end"]), syllable_count(text), text))
    cache.write_text(json.dumps({"language": lang, "words": words}, ensure_ascii=False))
    return lang, words


def align_words(notes, words, dips=(), split=True, match_tol=0.3, edge=0.15, snap=0.15):
    """Pair Whisper's words with note starts; returns (notes, aligned words, splits made).

    Whisper's word times are typically ~0.1 s (up to ~0.3 s) off, so each word claims the
    nearest unclaimed note start within `match_tol` and its lyric goes exactly there. A word
    with no note start of its own that lands inside a held note (away from its edges) splits
    that note - at the nearest re-attack found in the audio (`dips`), if one is close.
    Aligned words are (start_s, end_s, text).
    """
    notes = [list(n) for n in notes]
    claimed, aligned, cuts = set(), [], {}
    for i, (ws, we, _, text) in enumerate(words):
        # Words stay in the order they're sung: a word's note starts after the previous
        # word's and before the next word is heard.
        after = aligned[-1][0] if aligned else -1.0
        before = words[i + 1][0] if i + 1 < len(words) else float("inf")
        free = [j for j, n in enumerate(notes) if j not in claimed
                and abs(n[0] - ws) <= match_tol and after < n[0] < before]
        if free:
            j = min(free, key=lambda j: abs(notes[j][0] - ws))
            claimed.add(j)
            aligned.append((notes[j][0], we, text))
            continue
        inside = next((j for j, n in enumerate(notes) if n[0] + edge < ws < n[1] - edge), None)
        if split and inside is not None:
            near = [d for d in dips if abs(d - ws) <= snap and notes[inside][0] + edge < d < notes[inside][1] - edge]
            cut = min(near, key=lambda d: abs(d - ws)) if near else ws
            cuts.setdefault(inside, []).append(cut)
            aligned.append((cut, we, text))
        else:
            aligned.append((max(ws, after + 0.01), we, text))
    out = []
    for j, (s, e, p, a, c) in enumerate(notes):
        for cut in sorted(cuts.get(j, [])):
            out.append([s, cut, p, a, c])
            s, c = cut, False   # the new word is a new syllable, not slurred
        out.append([s, e, p, a, c])
    return out, aligned, sum(len(v) for v in cuts.values())


def clean_word(text):
    """A caption word without speaker markers (">>"), tags ("[singing]") or end punctuation."""
    import re
    return re.sub(r"\[[^\]]*\]|>>", "", text).strip().strip('.,!?;:"')


def youtube_words(stem: Path, audio: Path):
    """Words from YouTube's captions for the video the audio came from (if any), as
    (start_s, end_s, syllables, text). Uses uploaded subtitles' timing when they carry
    per-word times, otherwise the auto-generated captions. Cached next to the stem."""
    import tempfile

    url_file = audio.with_suffix(".url")
    if not url_file.exists():
        return []
    cache = stem.with_name(stem.stem + ".youtube.json")
    if cache.exists():
        return [tuple(w) for w in json.loads(cache.read_text())]
    log("Fetching YouTube captions")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["yt-dlp", "-q", "--skip-download", "--write-auto-subs", "--write-subs",
                        "--sub-langs", "en-orig,en", "--sub-format", "json3",
                        "-o", f"{tmp}/caps", url_file.read_text().strip()],
                       capture_output=True, text=True)
        files = sorted(Path(tmp).glob("caps*.json3"), key=lambda f: "en-orig" not in f.name)
        if not files:
            cache.write_text("[]")
            return []
        caps = json.loads(files[0].read_text())
    starts = []
    for ev in caps.get("events", []):
        for seg in ev.get("segs") or []:
            text = clean_word(seg.get("utf8", ""))
            if text:   # [Music] and the like clean to nothing
                starts.append(((ev["tStartMs"] + seg.get("tOffsetMs", 0)) / 1000, text))
    words = []
    for i, (t, text) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else t + 0.5
        words.append((t, min(end, t + 2.0), syllable_count(text), text))
    cache.write_text(json.dumps(words))
    return words


def song_words(stem: Path, audio: Path):
    """Word timings cross-checked from two recognisers.

    YouTube's captions (when the song came from YouTube) land closer to the sung note starts
    than Whisper's (measured on a test song: 63% vs 50% within 0.1 s), so they lead; Whisper
    fills in words YouTube missed (nothing of YouTube's within 0.3 s). Songs in other
    languages use Whisper's words alone.
    """
    try:
        lang, wh = whisper_words(stem)
    except Exception as e:
        log(f"Whisper unavailable ({e})")
        lang, wh = "en", []
    if lang != "en":   # the captions fetched are English ones
        return wh
    try:
        yt = youtube_words(stem, audio)
    except Exception as e:
        log(f"YouTube captions unavailable ({e})")
        yt = []
    yt = [(*w[:3], clean_word(w[3])) for w in yt]   # older caches kept tags like ">>"
    yt = [w for w in yt if w[3]]
    if not yt:
        return wh
    same = lambda a, b: a.lower().strip("'") == b.lower().strip("'")
    # Whisper's extra words: nothing of YouTube's within 0.3 s, and not the same word
    # YouTube already has a little further off.
    extra = [w for w in wh if all(abs(w[0] - y[0]) > 0.3 for y in yt)
             and not any(abs(w[0] - y[0]) < 1.0 and same(w[3], y[3]) for y in yt)]
    if extra:
        log(f"Whisper added {len(extra)} words the YouTube captions missed")
    return sorted(list(yt) + extra)


def transcribe_vocals_ensemble(stem: Path, words):
    """Vocal notes by cross-referencing three tools:

    - GAME (a model trained on singing) decides where notes start/end and their pitch;
    - CREPE's frame-level pitch breaks ties when GAME lands between two semitones;
    - word timings (YouTube captions / Whisper, see song_words) decide which notes belong to
      one word, so "connected" (a slur,
      and one syllable for the Simple/Balanced levels) means "same syllable of the same word",
      and a held note that a new word starts inside is split there.
    """
    import numpy as np
    import game

    log("Transcribing notes with GAME")
    raw = game.Game().transcribe(stem)
    y, f0, per = crepe_pitch(stem)

    notes = []
    tuning = tuning_of(stem)
    for s, e, score in raw:
        score -= tuning
        pitch = round(score)
        frac = score - pitch
        if abs(frac) > 0.3:   # GAME is unsure between two semitones: ask CREPE
            a, b = int((s + 0.2 * (e - s)) / 0.01), int((e - 0.2 * (e - s)) / 0.01) + 1
            seg = f0[a:b][(per[a:b] > 0.45) & (f0[a:b] > 0)]
            if len(seg) >= 3:
                crepe_midi = float(np.median(69 + 12 * np.log2(seg / 440)))
                if abs(crepe_midi - score) < 1:
                    pitch = round(crepe_midi)
        notes.append([s, e, int(pitch), 1.0, False])

    import librosa
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0] + 1e-9)
    notes = fill_missed_words(notes, words, f0, per)
    # Notes that are probably not the lead singer sit out the word alignment below and come
    # back at the end marked unsure, so only the Detailed level shows them.
    junk = wordless_junk(notes, words, db, f0, per)
    unsure = [n for i, n in enumerate(notes) if i in junk]
    notes = [n for i, n in enumerate(notes) if i not in junk]
    if unsure:
        log(f"Marked {len(unsure)} notes with no words that are quieter than the singing as unsure")

    # A held note with another word starting partway through is really two notes on the same
    # pitch: split it where that word starts (snapped to a re-attack in the audio).
    dips = [i * 0.01 for i in sorted(syllable_dips(y, len(f0), 160))]
    notes, _, cuts_made = align_words(notes, words, dips)
    if cuts_made:
        log(f"Split {cuts_made} held notes where a new word starts")

    # Which word does each note belong to (largest overlap, with Whisper's ~0.1 s slack)?
    def word_of(s, e):
        best, best_overlap = None, 0.0
        for i, (ws, we, *_) in enumerate(words):
            overlap = min(e, we + 0.1) - max(s, ws - 0.1)
            if overlap > best_overlap:
                best, best_overlap = i, overlap
        return best
    owner = [word_of(n[0], n[1]) for n in notes]
    # Within a word, notes run together (slurred) - except that a word with several syllables
    # gets new syllables at its widest gaps / longest following notes.
    i = 0
    while i < len(notes):
        j = i
        while j + 1 < len(notes) and owner[j + 1] is not None and owner[j + 1] == owner[i] \
                and notes[j + 1][0] - notes[j][1] < 0.06:
            j += 1
        group = list(range(i, j + 1))
        if len(group) > 1:
            syllables = words[owner[i]][2]
            joins = group[1:]
            ranked = sorted(joins, key=lambda k: (notes[k][0] - notes[k - 1][1], notes[k][1] - notes[k][0]), reverse=True)
            splits = set(ranked[:syllables - 1])
            for k in joins:
                notes[k][4] = k not in splits
        i = j + 1
    for n in unsure:
        n[4] = False
    for n in unsure:
        n[3] = 0.0   # still marked if it's cut up below
    notes = split_reattacks(trim_ghosts(sorted(notes + unsure), db), db)
    fixed = correct_pitches(notes, f0, per)
    if fixed:
        log(f"Corrected the pitch of {len(fixed)} notes to the one clearly being sung")
    for n, c in zip(notes, note_confidence(notes, f0, per, db)):
        n[3] = min(c, 0.2) if n[3] == 0.0 else c   # strength field = confidence
    fix_unsure_octaves(notes, f0, per)
    return [tuple(n) for n in notes]


def transcribe_vocals(stem: Path, hop=0.01, confidence=0.45, smooth_frames=9, min_run=6,
                      min_note=0.09, gap_merge=0.05):
    """Melody from CREPE pitch tracking, which handles vibrato and slides better than Basic Pitch.

    Frames are smoothed with a ~90 ms median (removes vibrato flicker but keeps 16th notes),
    snapped to semitones, and split into notes wherever the pitch or voicing changes.
    """
    import numpy as np

    y, f0, per = crepe_pitch(stem, hop)

    voiced = (per > confidence) & (f0 > 0)
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    k = smooth_frames // 2
    smoothed = np.array([np.nanmedian(midi[max(0, i - k): i + k + 1]) if v else np.nan
                         for i, v in enumerate(voiced)])
    q = np.where(voiced, np.round(smoothed), -1).astype(int)
    attacks = syllable_dips(y, len(q), int(16000 * hop))

    # Runs of equal semitone, split at new syllables; very short runs are glitches, so fold
    # them into the previous note (unless they start a syllable).
    runs = []
    for i, v in enumerate(q):
        if runs and runs[-1][0] == v and i not in attacks:
            runs[-1][2] = i + 1
        else:
            runs.append([v, i, i + 1, i in attacks])
    for i, r in enumerate(runs):
        prev = runs[i - 1] if i else None
        if r[0] >= 0 and r[2] - r[1] < min_run and prev and prev[0] >= 0 and not r[3]:
            r[0] = prev[0]
    notes = []
    for v, s, e, attack in runs:
        if v < 0:
            continue
        start, end = s * hop, e * hop
        connected = bool(notes) and start - notes[-1][1] < gap_merge and not attack
        if connected and notes[-1][2] == v:
            notes[-1] = (notes[-1][0], end, v, notes[-1][3], notes[-1][4])
        else:
            notes.append((start, end, int(v), float(per[s:e].mean()), connected))
    notes = absorb_short(notes, min_note)
    return fix_octave_jumps([n for n in notes if n[1] - n[0] >= min_note])


def syllable_dips(y, n_frames, hop, depth_before=5.0, depth_after=4.0, window=15,
                  rise=3.5, rise_window=10, onset_ratio=3.0):
    """Frame indices where a new syllable starts without the voice stopping.

    Two signatures, both from the vocal stem's loudness (frames of `hop` samples, ~10 ms):
    - a dip: voiced consonants (m, n, l, w, r...) and vowel-to-vowel word changes keep the
      pitch tracker voiced, but the level drops several dB and comes back;
    - a re-attack: the level jumps up sharply together with a strong onset, which is how a
      new word on the same pitch sounds even when the dip before it is shallow.
    """
    import librosa
    import numpy as np

    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=4 * hop, hop_length=hop)[0] + 1e-9)
    db = np.pad(db, (0, max(0, n_frames - len(db))), constant_values=db.min())[:n_frames]
    onset = librosa.onset.onset_strength(y=y, sr=16000, hop_length=hop)
    onset = np.pad(onset, (0, max(0, n_frames - len(onset))))[:n_frames]
    strong = onset_ratio * np.median(onset[db > np.percentile(db, 50)])
    dips = set()
    for i in range(window, n_frames - window):
        if db[i] > db[i - 4: i + 5].min():
            continue
        before, after = db[i - window: i].max() - db[i], db[i + 1: i + 1 + window].max() - db[i]
        if before >= depth_before and after >= depth_after:
            dips.add(i)
        elif db[i + 1: i + 1 + rise_window].max() - db[i] >= rise and onset[i: i + 7].max() >= strong:
            dips.add(i)
    # One attack can trip both tests a few frames apart; keep the first of any close pair.
    kept = []
    for i in sorted(dips):
        if not kept or i - kept[-1] >= window:
            kept.append(i)
    return set(kept)


def fix_octave_jumps(notes, window=4.0, max_dist=12):
    """Move notes more than an octave from the surrounding melody back by whole octaves.

    Pitch trackers sometimes lock onto a harmonic or a bass note under the voice and report
    the right note in the wrong octave, often for several notes in a row - so compare against
    the melody's median pitch over the surrounding seconds, not just the adjacent notes.
    """
    import numpy as np

    starts = np.array([n[0] for n in notes])
    pitches = np.array([n[2] for n in notes])
    durs = np.array([n[1] - n[0] for n in notes])
    fixed = []
    for s, e, p, *rest in notes:
        near = np.abs(starts - s) < window
        order = np.argsort(pitches[near])
        cum = np.cumsum(durs[near][order])
        ref = pitches[near][order][np.searchsorted(cum, cum[-1] / 2)]   # duration-weighted median
        if abs(p - ref) > max_dist:
            p = int(p + 12 * round((ref - p) / 12))
        fixed.append((s, e, p, *rest))
    return fixed


# ---------------------------------------------------------------- smoothing (detail levels)

# Simple: the bare tune, one in-key note per syllable on 8ths.
# Balanced: every note we're sure of, as sung (runs, melismas, 16ths, grace notes).
# Detailed: everything transcribed, notes we're unsure of included (drawn grey).
DETAIL_LEVELS = ("simple", "balanced", "detailed")
SURE = 0.5   # note confidence (see note_confidence) below which a note only shows in Detailed
UNSURE_COLOR = "#8c95a6"


def absorb_short(notes, min_len):
    """Fold notes shorter than `min_len` that are part of a connected phrase into a neighbour.

    These are mostly pitches passed through while bending: a scoop into a note joins the
    note it's heading to, a fall-off or a quick wobble joins the note before it. Notes that
    stand alone (separate syllables) are left as they are.
    """
    notes = [list(n) for n in notes]
    changed = True
    while changed:
        changed = False
        for i in sorted(range(len(notes)), key=lambda j: notes[j][1] - notes[j][0]):
            n = notes[i]
            if n[1] - n[0] >= min_len:
                break   # sorted by length: nothing shorter left
            prev = notes[i - 1] if i > 0 and n[4] else None
            nxt = notes[i + 1] if i + 1 < len(notes) and notes[i + 1][4] else None
            if not prev and not nxt:
                continue
            passing = prev and nxt and min(prev[2], nxt[2]) < n[2] < max(prev[2], nxt[2])
            if nxt and (not prev or passing or nxt[2] == n[2]):
                nxt[0], nxt[4] = n[0], n[4]      # scoop: the target note starts earlier
            else:
                prev[1] = n[1]                   # fall-off / wobble: previous note lasts longer
            del notes[i]
            changed = True
            break
    # Neighbouring connected notes that ended up on the same pitch become one note.
    merged = []
    for n in notes:
        if merged and n[4] and merged[-1][2] == n[2]:
            merged[-1][1] = n[1]
        else:
            merged.append(n)
    return [tuple(n) for n in merged]


def fill_missed_words(notes, words, f0, per, hop=0.01, min_gap=0.3, voiced=0.5):
    """GAME sometimes marks a sung stretch as silence (seen: 2.7 s of a chorus line, which it
    did find when given a shorter clip). Where words fall in a gap between notes and CREPE
    hears a steady pitch, add one note per word at CREPE's median pitch."""
    import numpy as np

    if not words:
        return notes
    notes = sorted(notes)
    edges = [(-1.0, notes[0][0] if notes else float("inf"))]
    edges += [(a[1], b[0]) for a, b in zip(notes, notes[1:])]
    edges += [(notes[-1][1], float("inf"))] if notes else []
    added = []
    for gs, ge in edges:
        if ge - gs < min_gap:
            continue
        inside = [w for w in words if gs <= w[0] < ge]
        for i, (ws, we, *_) in enumerate(inside):
            end = min(inside[i + 1][0] if i + 1 < len(inside) else we, ge)
            a, b = int(max(ws, gs) / hop), int(end / hop)
            if b - a < 10:
                continue
            ok = (per[a:b] > 0.45) & (f0[a:b] > 0)
            if ok.mean() < voiced:
                continue
            first = a + int(np.argmax(ok))
            pitch = round(float(np.median(69 + 12 * np.log2(f0[a:b][ok] / 440))))
            added.append([first * hop, end, pitch, 1.0, False])
    if added:
        log(f"Added {len(added)} notes for words the note model missed")
    return sorted(notes + added)


def wordless_junk(notes, words, db, f0, per, hop=0.01, phrase_gap=0.6, quieter=5.0, faint=14.0):
    """Indices of notes that are probably not the lead singer: in a song with lyrics, phrases
    with no words that are clearly quieter than the singing (backing vocals or another
    instrument bleeding into the vocal track), and single notes over an octave from both
    neighbours (separation artefacts). A quiet phrase that's steadily sung on its notes stays
    unless it's `faint`: intros and "ooh"s are often sung softly, and lyrics miss them."""
    import numpy as np

    midi = np.where((per > 0.5) & (f0 > 0), 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)

    def in_tune(group):
        """Share of these notes' time that the voice is on their pitch."""
        on = [np.abs(midi[int(notes[i][0] / hop):int(notes[i][1] / hop)] - notes[i][2]) < 0.75 for i in group]
        return float(np.mean(np.concatenate(on))) if sum(map(len, on)) else 0.0

    if not words or not notes:
        return set()
    level = lambda s, e: float(np.median(db[int(s / hop):max(int(e / hop), int(s / hop) + 1)]))
    sung = np.median([level(n[0], n[1]) for n in notes])
    phrases, cur = [], [0]
    for i in range(1, len(notes)):
        if notes[i][0] - notes[cur[-1]][1] >= phrase_gap:
            phrases.append(cur)
            cur = [i]
        else:
            cur.append(i)
    phrases.append(cur)
    junk = set()
    for ph in phrases:
        s, e = notes[ph[0]][0], notes[ph[-1]][1]
        if not any(s - 0.3 <= w[0] <= e for w in words) and level(s, e) < sung - quieter \
                and (level(s, e) < sung - faint or in_tune(ph) < 0.6):
            junk.update(ph)
            continue
        for j, i in enumerate(ph):
            near = [notes[ph[x]][2] for x in (j - 1, j + 1) if 0 <= x < len(ph)]
            if near and all(abs(notes[i][2] - q) > 12 for q in near):
                junk.add(i)
    return junk


def correct_pitches(notes, f0, per, hop=0.01, off=0.7, share=0.6):
    """Where the voice holds a clear, steady pitch that isn't the one GAME wrote, write the one
    that's sung. Slides (no steady pitch) keep GAME's reading, which hears where they're heading,
    and so do octave differences, where CREPE is as likely to be the one that's wrong.
    Changes `notes` (lists) in place; returns the indices changed."""
    import numpy as np

    midi = np.where((per > 0.5) & (f0 > 0), 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    changed = []
    for i, n in enumerate(notes):
        a, b = int(round(n[0] / hop)), int(round(n[1] / hop))
        seg = midi[max(a + (b - a) // 3, 0):b - (b - a) // 10]   # past any scoop into the note
        heard = seg[~np.isnan(seg)]
        if len(heard) < 5 or len(heard) < 0.6 * len(seg):
            continue
        centre = float(np.median(heard))
        if np.mean(np.abs(heard - centre) < 0.5) >= share and off < abs(centre - n[2]) < 11:
            n[2] = int(round(centre))
            changed.append(i)
    return changed


SUNG_HOP = 0.01


def sung_track(f0, per, offset, hop=0.01):
    """The sung pitch every SUNG_HOP seconds from bar 1 (MIDI, None where nobody's singing),
    kept in the sidecar so written notes can be checked against it (see match_sung)."""
    import numpy as np

    t = np.arange(max(offset, 0) if offset >= 0 else 0, len(f0) * hop, SUNG_HOP)
    i = np.minimum(np.round(t / hop).astype(int), len(f0) - 1)
    lead = [None] * int(round(max(-offset, 0) / SUNG_HOP))   # bar 1 before the recording starts
    return lead + [round(float(69 + 12 * np.log2(f0[j] / 440)), 1) if per[j] > 0.5 and f0[j] > 0 else None
                   for j in i]


def match_sung(events, sung, bpm, notes=(), share=0.4, near=0.5):
    """Last check of a written line: rounding the rhythm (or splitting a note for a word) can
    leave a note over a different pitch than the one it came from. Where the voice spends most
    of a note's written length on another pitch, write that one. A slide with no main pitch
    keeps its note (where the slide lands), and so do octave differences (see correct_pitches).
    `near` is half a semitone, so a note over two pitches gets one of them, never the one between.
    A note that was sung on its pitch at its own time (`notes`) stays: only its rhythm is rounded."""
    import numpy as np

    beat = 60.0 / bpm
    for e in events:
        a, b = float(Fraction(e["q"])) * beat, float(Fraction(e["q"]) + Fraction(e["d"])) * beat
        heard = np.array([x for x in sung[int(round(a / SUNG_HOP)):int(round(b / SUNG_HOP))] if x is not None])
        if len(heard) < 3:
            continue
        on = lambda p: float(np.mean(np.abs(heard - p) < near))
        own = next((n for n in notes if n[2] == e["p"][0] and abs(n[0] - a) < 0.12
                    and n[1] - n[0] > 0.5 * (b - a)), None)
        if own:
            there = [x for x in sung[int(round(own[0] / SUNG_HOP)):int(round(own[1] / SUNG_HOP))] if x is not None]
            if len(there) >= 3 and np.mean(np.abs(np.array(there) - own[2]) < near) >= share:
                continue
        best = max({int(round(x)) for x in heard}, key=lambda p: (on(p), -abs(float(np.median(heard)) - p)))
        if best != e["p"][0] and on(best) >= share and on(best) > on(e["p"][0]) + 0.15 \
                and abs(best - e["p"][0]) < 11:
            e["p"] = [best]
            if e.get("grace") == best:   # it was a scoop from the pitch that's now the note
                del e["grace"]
    return events


def own_chromatics(notes, sung, keys, bpm, share=0.02, least=4, exact=0.3):
    """Out-of-key pitch classes a song really uses (a blue note, a borrowed chord's): sung in
    tune at least `least` times and for `share` of the singing."""
    import numpy as np

    times, length = {}, {}
    total = sum(n[1] - n[0] for n in notes) or 1.0
    for n in notes:
        if n[2] % 12 in key_scale(keys.at_q(n[0] * bpm / 60)):
            continue
        heard = [x for x in sung[int(n[0] / SUNG_HOP):int(n[1] / SUNG_HOP)] if x is not None]
        if len(heard) >= 5 and abs(float(np.median(heard)) - n[2]) <= exact:
            times[n[2] % 12] = times.get(n[2] % 12, 0) + 1
            length[n[2] % 12] = length.get(n[2] % 12, 0.0) + n[1] - n[0]
    return {p for p in times if times[p] >= least and length[p] >= share * total}


def settle_in_key(events, sung, bpm, keys, chords=None, own=(), steady=0.3, held=0.3, exact=0.2):
    """A singer a little flat, or passing through on a slide, lands between two semitones, and
    the nearer one can be outside the key. Such a note keeps its out-of-key pitch only if it's
    held steadily there (`held` seconds, mostly within `steady` semitones), sung exactly on it
    (within `exact`) or belongs to the chord,
    or if the song uses that note regularly (`own`, see own_chromatics);
    otherwise it goes to the scale note next to it that's nearest to what's sung."""
    import numpy as np

    beat = 60.0 / bpm
    in_chord = chord_chroma(chords) >= 0.5 if chords else []   # (beats, pitch classes)
    for i, e in enumerate(events):
        q, p = Fraction(e["q"]), e["p"][0]
        scale = key_scale(keys.at_q(float(q)))
        if p % 12 in scale or p % 12 in own:
            continue
        a, b = float(q) * beat, float(q + Fraction(e["d"])) * beat
        heard = np.array([x for x in sung[int(round(a / SUNG_HOP)):int(round(b / SUNG_HOP))]
                          if x is not None and abs(x - p) < 3])
        if len(heard) >= held / SUNG_HOP and np.mean(np.abs(heard - p) < steady) >= 0.5:
            continue
        if len(heard) >= 8 and np.mean(np.abs(heard - p) < exact) >= 0.6:   # short, but dead on it
            continue
        if int(q) < len(in_chord) and in_chord[int(q)][p % 12]:
            continue
        centre = float(np.median(heard)) if len(heard) >= 3 else p
        around = [events[j]["p"][0] for j in (i - 1, i + 1) if 0 <= j < len(events)] or [p]
        near = sum(around) / len(around)
        e["p"] = [min((x for x in (p - 1, p + 1) if x % 12 in scale),
                      key=lambda x: abs(x - centre) + 0.15 * abs(x - near), default=p)]
        if e.get("grace") == e["p"][0]:
            del e["grace"]
    return events


def split_reattacks(notes, db, hop=0.01, dip=8.0, edge=0.12, near=12):
    """The same note sung twice can come out as one. Split a note where the voice clearly drops
    (`dip` dB) and comes back; shallower dips are mostly not new notes."""
    out = []
    for n in notes:
        start = n[0]
        for i in range(int((n[0] + edge) / hop), int((n[1] - edge) / hop)):
            if i - near < 0 or i + near >= len(db) or i * hop - start < edge or db[i] > db[i - 5:i + 6].min():
                continue
            if min(db[i - near:i].max(), db[i + 1:i + 1 + near].max()) - db[i] >= dip:
                out.append([start, i * hop, *n[2:]] if start == n[0] else [start, i * hop, n[2], n[3], False])
                start = i * hop
        out.append(n if start == n[0] else [start, n[1], n[2], n[3], False])
    return out


def trim_ghosts(notes, db, hop=0.01, floor=30.0, min_len=0.08):
    """Cut notes (lists) down to where there's sound: GAME can hold one through a pause. Notes
    more than half near-silent keep their longest audible stretch, or go if there isn't one."""
    import numpy as np

    loud = db > np.percentile(db, 95) - floor
    out = []
    for n in notes:
        a, b = int(round(n[0] / hop)), int(round(n[1] / hop))
        part = loud[a:b]
        if len(part) and part.mean() < 0.5:
            edges = np.flatnonzero(np.diff(np.r_[0, part.astype(int), 0]))
            start, end = max(zip(edges[::2], edges[1::2]), key=lambda x: x[1] - x[0], default=(0, 0))
            if (end - start) * hop < min_len:
                continue
            n[0], n[1] = (a + start) * hop, (a + end) * hop
        out.append(n)
    return out


def fix_unsure_octaves(notes, f0, per, unsure=0.3, hop=0.01):
    """An unsure note an octave from both its neighbours is the tracker slipping an octave; so is
    one where the voice steadily holds the same note an octave away, near a neighbour."""
    import numpy as np

    midi = np.where((per > 0.5) & (f0 > 0), 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    for i, n in enumerate(notes):
        heard = midi[int(n[0] / hop):int(n[1] / hop)]
        heard = heard[~np.isnan(heard)]
        for shift in (12, -12):
            if n[3] < unsure and len(heard) >= 8 and np.mean(np.abs(heard - n[2] - shift) < 0.6) >= 0.7 \
                    and any(abs(n[2] + shift - m[2]) <= 5 for m in notes[max(i - 1, 0):i + 2] if m is not n):
                n[2] += shift
                break
    for i in range(1, len(notes) - 1):
        n, a, b = notes[i], notes[i - 1][2], notes[i + 1][2]
        for shift in (12, -12):
            if n[3] < unsure and abs(n[2] - a) >= 9 and abs(n[2] - b) >= 9 \
                    and abs(n[2] + shift - a) <= 5 and abs(n[2] + shift - b) <= 5:
                n[2] += shift
                break


def recheck_pitches(sidecar_path: Path) -> int:
    """Apply correct_pitches to a song transcribed before it existed. Returns notes changed."""
    import librosa
    import numpy as np

    info = json.loads(sidecar_path.read_text())
    if info["part"] != "vocals" or not info.get("scored"):
        return 0
    y, f0, per = crepe_pitch(voice_track(Path(info["stem"])))
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0] + 1e-9)
    off = info["audio_offset"]
    notes = trim_ghosts([[n[0] + off, n[1] + off, *n[2:]] for n in info["notes"]], db)
    changed = correct_pitches(notes, f0, per)
    sure = note_confidence(notes, f0, per, db)
    for i in changed:
        notes[i][3] = sure[i]
    fix_unsure_octaves(notes, f0, per)
    info["notes"] = [[max(n[0] - off, 0), max(n[1] - off, 0), *n[2:]] for n in notes]
    info["sung"] = sung_track(f0, per, off)
    sidecar_path.write_text(json.dumps(info))
    save_originals(sidecar_path)
    return len(changed)


def note_confidence(notes, f0, per, db, hop=0.01):
    """How sure we are of each note, 0-1, from what CREPE hears in its middle (edges are
    attacks and slides): is it sung (voiced), on this pitch (median within half a semitone,
    fading out by 1.5), and held there (steady: within 1.25 semitones, which wide vibrato
    stays inside)? A note scooped into is judged by its second half too, where the scoop has
    landed. Very short notes and notes much quieter than the singing count for less. (Seen:
    a held note with wide vibrato, and a scooped one, both clearly sung and right in GAME,
    scored 0 when only the whole note's median within a third of a semitone counted.)"""
    import numpy as np

    midi = np.where((per > 0.45) & (f0 > 0), 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    levels = [float(np.median(db[int(s / hop):max(int(e / hop), int(s / hop) + 1)])) for s, e, *_ in notes]
    sung = float(np.median(levels)) if levels else 0.0
    clip = lambda x: min(max(x, 0.0), 1.0)
    out = []
    for (s, e, p, *_), lvl in zip(notes, levels):
        a, b = int(s / hop), int(e / hop)
        trim = (b - a) // 6
        seg = midi[a + trim:max(b - trim, a + trim + 3)]
        heard = seg[~np.isnan(seg)]
        if len(heard) < 2:
            out.append(0.0)
            continue
        voiced = clip(len(heard) / len(seg) / 0.6)
        tail = heard[len(heard) // 2:]
        dev = abs(float(np.median(heard)) - p)
        if len(tail) >= 2:
            dev = min(dev, abs(float(np.median(tail)) - p))
        on_pitch = clip(1 - (dev - 0.5) / 1.0)
        steady = max(float(np.mean(np.abs(heard - p) < 1.25)),
                     float(np.mean(np.abs(tail - p) < 0.75)) if len(tail) else 0.0)
        length = clip((e - s - 0.06) / 0.09)
        loud = clip(1 - (sung - lvl - 3) / 9)
        out.append(round(min(voiced * on_pitch * steady, length, loud) ** 0.5, 3))
    return out


def key_scale(k, t=0.0):
    """Pitch classes of the key at `t` seconds (`k`: a music21 Key, or a KeyMap)."""
    k = k.at(t) if isinstance(k, KeyMap) else k
    return {p.pitchClass for p in k.getScale().getPitches()}


class Meter:
    """A song's bars: `time_sig` from bar 1, changing to another at each of `changes`
    [(q, "2/4")] (quarter notes; a change applies from the first bar line at or after its q).
    A song can add or drop beats between sections (a 2/4 bar before a chorus), which is
    written as a time signature change for that bar."""

    def __init__(self, time_sig, changes=()):
        from fractions import Fraction
        self.time_sig = time_sig
        self.changes = sorted((Fraction(q), ts) for q, ts in changes or ())

    @staticmethod
    def bar_length(ts):
        from fractions import Fraction
        n, d = map(int, ts.split("/"))
        return Fraction(4 * n, d)

    def bars(self, end):
        """[(start, length, time signature)] of every bar until one reaches `end` (at least one)."""
        out, q, ts, pending = [], 0, self.time_sig, list(self.changes)
        while not out or q < end:
            while pending and pending[0][0] <= q:
                ts = pending.pop(0)[1]
            length = self.bar_length(ts)
            out.append((q, length, ts))
            q += length
        return out

    def end(self, q):
        """Where the bar holding `q` ends (`q` itself if it's a bar line, but at least one bar)."""
        start, length, _ = self.bars(q)[-1]
        return max(start + length if start < q else start, self.bars(0)[0][1])

    def index(self, q, bars=None):
        """Which bar (from 0) `q` falls in."""
        import bisect
        bars = bars or self.bars(q + 1)
        return max(bisect.bisect_right([b[0] for b in bars], q) - 1, 0)

    def signatures(self, end):
        """[(bar start, time signature)] wherever the signature differs from the bar before."""
        out = []
        for start, _, ts in self.bars(end):
            if start < end and (not out or out[-1][1] != ts):
                out.append((start, ts))
        return out


class KeyMap:
    """A song's keys over time: [(start in quarter notes, music21 Key)], the first at 0."""

    def __init__(self, keys, bpm):
        self.keys, self.bpm = keys, bpm

    def at_q(self, q):
        return [k for s, k in self.keys if s <= q + 1e-6][-1]

    def at(self, t):
        """The key at `t` seconds from bar 1."""
        return self.at_q(t * self.bpm / 60)


def snap_to_key(notes, k, max_len, trust=None):
    """Move out-of-key notes shorter than `max_len` to the neighbouring in-key semitone
    that's closest to the surrounding melody (bends pass through these chromatic pitches).
    Notes with a confidence of `trust` or more stay: songs do leave their key, and moving a
    note that's really sung makes it clash with the recording."""
    out = []
    for i, n in enumerate(notes):
        s, e, p, *rest = n
        scale = key_scale(k, s)
        if p % 12 not in scale and e - s < max_len and (trust is None or rest[0] < trust):
            around = [notes[j][2] for j in (i - 1, i + 1) if 0 <= j < len(notes)] or [p]
            target = sum(around) / len(around)
            options = [q for q in (p - 1, p + 1, p - 2, p + 2) if q % 12 in scale]
            p = min(options, key=lambda q: (abs(q - target), abs(q - p)))
        out.append((s, e, p, *rest))
    return out


def collapse_syllables(notes, k, bpm, hold_beats, snap_all, run_steps=False):
    """One note per sung syllable, the way a person would write the tune down.

    A syllable is a run of connected notes (no break in the voice). Pitches the singer
    passes through while scooping, wobbling or falling are folded into the syllable's main
    note - the pitch it spends the most time on. A pitch held for `hold_beats` or longer
    inside a syllable stays its own (slurred) note.

    A syllable that ends by moving 3+ semitones and landing on a pitch held for 100 ms is a
    run, not a fall-off: the landing note is kept, and with `run_steps` so are the in-key
    pitches it passes through on the way.
    """
    beat = 60.0 / bpm
    hold = hold_beats * beat
    syllables = []
    for n in notes:
        if syllables and n[4]:
            syllables[-1].append(n)
        else:
            syllables.append([n])

    out = []
    for syl in syllables:
        subs = snap_to_key(syl, k, max_len=float("inf") if snap_all else hold)
        runs = []                                   # consecutive same pitch -> one run
        for n in subs:
            if runs and runs[-1][2] == n[2]:
                runs[-1][1] = n[1]
            else:
                runs.append(list(n[:4]))
        kept = [i for i, r in enumerate(runs) if r[1] - r[0] >= hold]
        if not kept:
            totals = {}
            for r in runs:
                totals[r[2]] = totals.get(r[2], 0) + r[1] - r[0]
            main = max(totals, key=lambda p: (totals[p], p))
            kept = [max((i for i, r in enumerate(runs) if r[2] == main),
                        key=lambda i: runs[i][1] - runs[i][0])]
        last = kept[-1]
        if last + 1 < len(runs):
            land = runs[-1]
            if land[1] - land[0] >= 0.1 and abs(land[2] - runs[last][2]) >= 3:
                lo, hi = sorted((land[2], runs[last][2]))
                steps = [i for i in range(last + 1, len(runs) - 1)
                         if run_steps and lo < runs[i][2] < hi and runs[i][1] - runs[i][0] >= 0.05]
                kept = kept + steps + [len(runs) - 1]
        # Two kept notes on the same pitch with only a wobble between them are one note.
        merged = []
        for i in kept:
            if merged and runs[merged[-1]][2] == runs[i][2]:
                runs[merged[-1]][1] = runs[i][1]
            else:
                merged.append(i)
        kept = merged
        # Lead-ins belong to the first kept note, notes between two kept notes lead into the
        # next one, and anything after the last kept note is its fall-off.
        for j, ki in enumerate(kept):
            start = syl[0][0] if j == 0 else runs[kept[j - 1]][1]
            end = syl[-1][1] if j == len(kept) - 1 else runs[ki][1]
            out.append((start, end, runs[ki][2], runs[ki][3], syl[0][4] if j == 0 else True))
    return out


def sure_notes(notes, min_conf=SURE):
    """Drop the notes we're unsure of (strength field below `min_conf`) from a monophonic line
    of (start, end, pitch, confidence, connected, lyric, ...). An unsure note in the middle of
    a syllable is part of the note next to it, so that note takes over its time; one that
    carries a word stays, since the word needs a note."""
    out, pending = [], None
    for n in map(list, notes):
        if n[3] >= min_conf or n[5]:
            if pending and n[4] and n[0] - pending[1] < 0.06:   # it led into this note
                n[0] = pending[0]
            out.append(n)
            pending = None
        elif n[4] and out and n[0] - out[-1][1] < 0.06:       # it trailed the note before
            out[-1][1] = n[1]
        else:
            pending = n
    return [tuple(n) for n in out]


RUN_NOTE = 0.13   # seconds: a slurred note shorter than this, between two others, is passed
                  # through in a run; longer ones are heard as notes of their own


def join_held(notes):
    """A slurred note on the pitch already sounding, with no new word, is that note held on."""
    out = []
    for n in notes:
        if out and n[4] and not n[5] and n[2] == out[-1][2] and n[0] - out[-1][1] < 0.06:
            out[-1] = (out[-1][0], n[1], *out[-1][2:])
        else:
            out.append(n)
    return out


def turning_points(pitches):
    """Indices of the first and last of a line of pitches and every local top and bottom."""
    return [i for i in range(len(pitches)) if i in (0, len(pitches) - 1)
            or (pitches[i] - pitches[i - 1]) * (pitches[i + 1] - pitches[i]) < 0]


def shorten_runs(notes):
    """Write a vocal run the way a player reads one: its tops and bottoms, with a glissando
    where it runs straight through other notes; a run that wiggles keeps every turn.
    A run is 3+ slurred notes with nothing but quick ones between its first and last.
    Returns (notes, [(start_s, pitch, next_pitch)] for each glissando)."""
    out, slides, i = [], [], 0
    while i < len(notes):
        j = i   # the last note of a run starting at i
        while j + 1 < len(notes) and notes[j + 1][4] and not notes[j + 1][5] \
                and notes[j + 1][0] - notes[j][1] < 0.06 \
                and (j == i or notes[j][1] - notes[j][0] <= RUN_NOTE):
            j += 1
        # The first note may be held, but then the run has to leave it quickly.
        if j - i < 2:
            out.append(notes[i])
            i += 1
            continue
        line = []   # repeats of one pitch are one step of the run
        for n in map(list, notes[i:j + 1]):
            if line and line[-1][2] == n[2]:
                line[-1][1] = n[1]
            else:
                line.append(n)
        keep = turning_points([n[2] for n in line])
        for a, b in zip(keep, keep[1:]):
            line[a][1] = line[b][0]
            if b - a > 1:
                slides.append((line[a][0], line[a][2], line[b][2]))
        out.extend(tuple(line[x]) for x in keep[:-1])
        # The landing note can start another run.
        notes = notes[:j] + [tuple(line[keep[-1]])] + notes[j + 1:]
        i = j
        if j + 1 >= len(notes) or not notes[j + 1][4]:
            out.append(notes[j])
            i = j + 1
    return out, slides


def mark_slides(events, slides, bpm):
    """Put the glissandos from shorten_runs on the written notes. Returns the ids of the notes
    they touch."""
    beat, touched = 60.0 / bpm, set()
    for start, p, to in slides:
        for a, b in zip(events, events[1:]):
            if a["p"] == [p] and b["p"] == [to] and abs(float(Fraction(a["q"])) - start / beat) < 0.3 \
                    and Fraction(a["q"]) + Fraction(a["d"]) == Fraction(b["q"]):
                a["gliss"] = True
                touched |= {id(a), id(b)}
                break
    return touched


def split_slides(events, sung, bpm, skip=(), min_leap=3, prominence=2.0):
    """A run too fast to have been heard as notes is one written note over a voice that never
    settles. Write its tops and bottoms instead, joined by glissandos, on 16ths."""
    import numpy as np
    from scipy.ndimage import median_filter

    beat, out = 60.0 / bpm, []
    for e in events:
        q, d = Fraction(e["q"]), Fraction(e["d"])
        out.append(e)
        if float(d) * beat < 0.3:   # no time for a run: it's one note
            continue
        if id(e) in skip or d < Fraction(1, 2) or d > 2 or (q * 4).denominator != 1 or (d * 4).denominator != 1:
            continue
        a = int(round(float(q) * beat / SUNG_HOP))
        span = sung[a:a + int(round(float(d) * beat / SUNG_HOP))]
        x = np.array([np.nan if v is None else v for v in span], dtype=float)
        if len(x) < 10 or np.isnan(x).mean() > 0.2:
            continue
        ok = np.flatnonzero(~np.isnan(x))
        # (The filter also flattens a flick up or down too quick to hear as a note.)
        x = median_filter(np.interp(np.arange(len(x)), ok, x[ok]), 13, mode="nearest")
        if np.abs(np.diff(x)).max() > 3:   # a jump, not a slide (or the tracker slipping an octave)
            continue
        if max(np.mean(np.abs(x - p) < 0.8) for p in range(int(x.min()), int(x.max()) + 2)) >= 0.5:
            continue   # it does settle: that's its note
        # Turning points at least `prominence` semitones apart.
        turns, way = [0], 0
        for t in range(1, len(x)):
            if way == 0:
                if abs(x[t] - x[0]) >= prominence:
                    way = 1 if x[t] > x[0] else -1
                    turns.append(t)
            elif (x[t] - x[turns[-1]]) * way >= 0:
                turns[-1] = t
            elif (x[turns[-1]] - x[t]) * way >= prominence:
                way = -way
                turns.append(t)
        ps = [int(round(x[t])) for t in turns]
        slots = [Fraction(round(float(t * SUNG_HOP / beat) * 4), 4) for t in turns]
        slots[-1] = min(slots[-1], d - Fraction(1, 4))   # the landing needs a note of its own
        if len(turns) < 2 or max(abs(m - n) for m, n in zip(ps, ps[1:])) < min_leap \
                or any(m >= n for m, n in zip(slots, slots[1:])):
            continue
        ends = slots[1:] + [d]
        e.pop("grace", None)
        e.update(p=[ps[0]], d=_frac(ends[0]), gliss=True)
        for n, (p, s0, s1) in enumerate(zip(ps[1:], slots[1:], ends[1:]), 1):
            out.append({"q": _frac(q + s0), "d": _frac(s1 - s0), "p": [p], "slur": True,
                        **({"gliss": True} if n < len(ps) - 1 else {})})
    return out


def simplify(notes, detail, k, bpm, scored=True):
    """Apply a detail level (see DETAIL_LEVELS) to a monophonic line of
    (start, end, pitch, confidence, connected, lyric, grace). Without confidence scores
    (`scored` False: the strength field is loudness), Balanced falls back to one note per
    syllable plus clearly held note changes and runs."""
    if detail == "detailed":
        return notes
    if scored:
        notes = sure_notes(notes)
    if detail == "balanced" and scored:
        # Short out-of-key notes are almost always a slide passing through, not a melody note.
        return snap_to_key(notes, k, max_len=0.75 * 60 / bpm, trust=SURE)
    if detail == "balanced":
        texts = {n[0]: n[5] for n in notes if n[5]}
        return [(*n, texts.get(n[0]), None) for n in collapse_syllables(
            [n[:5] for n in notes], k, bpm, hold_beats=0.75, snap_all=False, run_steps=True)]
    notes = snap_to_key(notes, k, max_len=0.5 * 60 / bpm, trust=SURE if scored else None)
    return simple_tune(notes, bpm)


def simple_tune(notes, bpm, slot=0.5, change=0.5):
    """The plainest line that still follows the tune: on an 8th-note grid, a smoothed best path
    (Viterbi) picks the pitch sung for most of each slot, where every change of note has a price.
    Passing notes, wobbles and quick syllables fold into the longer notes around them, and what's
    written is always a pitch that's really sung there. Repeated syllables on one pitch become
    one note, up to a new attack a beat or more later; words sharing a note are written together."""
    import numpy as np

    if not notes:
        return []
    if bpm > 155:   # 8ths go by too fast to be simple: quarters
        slot *= 2
    step = slot * 60 / bpm
    n_slots = int(np.ceil(max(n[1] for n in notes) / step)) + 1
    pitches = sorted({n[2] for n in notes})
    row = {p: i for i, p in enumerate(pitches)}
    REST = len(pitches)
    held = np.zeros((n_slots, REST + 1))   # share of each slot spent on each pitch
    for s, e, p, *_ in notes:
        for t in range(int(s / step), min(int(e / step) + 1, n_slots)):
            held[t, row[p]] += max(min(e, (t + 1) * step) - max(s, t * step), 0) / step
    held[:, REST] = np.clip(1 - held.sum(1), 0, 1)
    score, back = held[0].copy(), []
    for t in range(1, n_slots):
        best = int(score.argmax())
        moved = score[best] - change > score
        back.append(np.where(moved, best, np.arange(REST + 1)))
        score = np.where(moved, score[best] - change, score) + held[t]
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path.reverse()

    # New attacks (not slurred) on a pitch that's already sounding.
    attacks = {round(n[0] / step): n[2] for n in notes if not n[4]}
    out = []
    for t, i in enumerate(path):
        if i == REST:
            continue
        p = pitches[i]
        joins = out and out[-1][2] == p and out[-1][1] == t
        if joins and not (attacks.get(t) == p and (t - out[-1][0]) * slot >= 1 and t * slot % 1 == 0):
            out[-1][1] = t + 1
        else:
            out.append([t, t + 1, p])
    result = [[a * step, b * step, p, 1.0, False, None, None] for a, b, p in out]
    for n in notes:   # each word goes under the note sounding when it starts (or the next one)
        if n[5] and result:
            i = next((i for i, r in enumerate(result) if r[1] > n[0] + 0.25 * step), len(result) - 1)
            result[i][5] = f"{result[i][5]} {n[5]}" if result[i][5] else n[5]
    return [tuple(r) for r in result]


def loudness_gate(stem: Path, notes, floor_db=35):
    """Drop notes where the stem is far quieter than its loud parts.

    Separation leaves faint bleed in a stem (e.g. the instrumental intro in vocals.wav), and
    the transcribers normalise level, so without this they turn that hiss into notes.
    """
    import librosa
    import numpy as np

    y, sr = librosa.load(str(stem), sr=22050, mono=True)
    hop = 220
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0] + 1e-9)
    loud = db > np.percentile(db, 95) - floor_db
    def audible(s, e):
        a, b = int(s * sr / hop), max(int(e * sr / hop), int(s * sr / hop) + 1)
        return loud[a:b].any()
    return [n for n in notes if audible(n[0], n[1])]


def notes_to_midi(notes, path: Path):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for s, e, p, a, *_ in notes:
        inst.notes.append(pretty_midi.Note(velocity=int(40 + 80 * min(max(a, 0), 1)), pitch=p, start=s, end=e))
    pm.instruments.append(inst)
    pm.write(str(path))


def to_monophonic(notes):
    """Keep one note at a time: quieter overlapping notes lose, outliers dropped, then trim and merge."""
    out = []
    for n in notes:
        if out and n[0] < out[-1][1] - 0.03:  # starts while the previous note still sounds
            # Quieter, or an octave+ leap mid-note (bleed from another part): ignore it.
            if n[3] <= out[-1][3] or abs(n[2] - out[-1][2]) > 12:
                continue
            if n[0] - out[-1][0] < 0.05:  # near-simultaneous onset: replace
                out[-1] = n
                continue
        out.append(n)
    # Drop isolated notes more than an octave away from both neighbours (bleed from other parts).
    def outlier(i):
        neighbours = [out[j][2] for j in (i - 1, i + 1) if 0 <= j < len(out)]
        return bool(neighbours) and all(abs(out[i][2] - q) > 12 for q in neighbours)
    out = [n for i, n in enumerate(out) if not outlier(i)]
    trimmed = []
    for i, (s, e, p, a) in enumerate(out):
        if i + 1 < len(out):
            e = min(e, out[i + 1][0])
        # Merge with previous note of the same pitch if the gap is tiny (vibrato split).
        if trimmed and trimmed[-1][2] == p and s - trimmed[-1][1] < 0.08:
            ps, _, _, pa = trimmed[-1]
            trimmed[-1] = (ps, e, p, max(pa, a))
        elif e - s >= 0.08:
            trimmed.append((s, e, p, a))
    return trimmed


def analyze_rhythm(audio: Path):
    """Rough tempo plus drum-hit times from the full mix.

    The grid is fitted to the drums rather than the transcribed notes: drums sit on the beat,
    while a singer's note starts wander around it.
    """
    import librosa
    import numpy as np

    log("Finding the beat")
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    bpm = float(np.atleast_1d(tempo)[0])
    while bpm < 70:
        bpm *= 2
    while bpm > 160:
        bpm /= 2
    hits = librosa.onset.onset_detect(y=librosa.effects.percussive(y), sr=sr, units="time")
    # Where the music actually starts (skips silence/hiss at the top of a YouTube rip).
    db = 20 * np.log10(librosa.feature.rms(y=y, hop_length=512)[0] + 1e-9)
    start = float(librosa.frames_to_time(np.argmax(db > np.percentile(db, 95) - 30), sr=sr, hop_length=512))
    return bpm, hits, start, beats


def on_beat_phase(offset, bpm, beats):
    """fit_grid only finds where the 8th-note lines are, so its grid can be off by half a beat
    (seen: a song with hi-hats on every 8th came out an 8th late throughout, every note
    syncopated). Pick whichever of the two 8th phases librosa's beat tracker lands on."""
    import numpy as np

    beat = 60.0 / bpm
    if len(beats) < 8:
        return offset
    near = lambda ph: np.mean(np.abs(((np.asarray(beats) - ph) / beat + 0.5) % 1 - 0.5) < 0.15)
    return offset + beat / 2 if near(offset + beat / 2) > near(offset) else offset


def fit_grid(onsets, bpm, search=True):
    """Fine-tune tempo and beat phase so note onsets land on 8th-note lines.

    Treats each onset's position within an 8th note as an angle; the tempo whose angles
    cluster tightest (largest mean resultant length) wins, and the mean angle gives the offset.
    """
    import numpy as np

    onsets = np.asarray(onsets, dtype=float)
    candidates = np.arange(bpm * 0.95, bpm * 1.05, 0.05) if search else [bpm]
    best = (-1.0, bpm, 0.0)
    for b in candidates:
        eighth = 30.0 / b
        z = np.exp(2j * np.pi * onsets / eighth).mean()
        if abs(z) > best[0]:
            best = (abs(z), b, (np.angle(z) / (2 * np.pi)) % 1 * eighth)
    _, bpm, offset = best
    return float(bpm), float(offset)


def triplet_beats(onsets, grid, min_notes=2, tol=0.07, margin=0.03):
    """Beats (whole quarter notes from bar 1) whose onsets sit on triplet thirds rather than
    on the straight `grid`. `onsets` are in quarter notes.

    A beat fits triplets when every onset inside it is within `tol` of a third and together they
    are at least `margin` closer to the thirds than to the straight grid. Written in triplets:
    beats that fit with onsets on both thirds; a beat on the last third followed by a beat on
    the first (a quarter-note triplet across both); and a beat with only a first-third onset if
    it fits with twice the margin (otherwise it's more likely a late 16th). A lone last-third
    onset is a swung 8th and stays straight. A triplet group also needs at least `min_notes`
    notes starting in it (counting one on its downbeat), so a lone triplet doesn't turn an
    easy rhythm into a hard one."""
    import math

    inside, on_beat = {}, set()
    for t in onsets:
        b = math.floor(t + 0.12)
        f = t - b
        if 0.15 < f < 0.85:
            inside.setdefault(b, []).append(f)
        elif f <= 0.15:
            on_beat.add(b)

    def fits(fs, m):
        es = sum(abs(f - round(f / grid) * grid) for f in fs)
        et = sum(abs(f - round(f * 3) / 3) for f in fs)
        return all(abs(f - round(f * 3) / 3) <= tol for f in fs) and et + m <= es

    def enough(*beats):
        return sum(len(inside.get(b, ())) for b in beats) + (beats[0] in on_beat) >= min_notes

    slots = {b: {round(f * 3) for f in fs} for b, fs in inside.items() if fits(fs, margin)}
    trip = set()
    for b, s in slots.items():
        if s == {1, 2} and enough(b):
            trip.add(b)
        elif s == {2} and slots.get(b + 1, set()) & {1} and enough(b, b + 1):
            trip |= {b, b + 1}
        elif s == {1} and fits(inside[b], 2 * margin) and enough(b):
            trip.add(b)
    return trip


def rhythm_pieces(start, dur, trip):
    """Cut a note wherever the beat changes between straight and triplet, so each piece is
    written in one kind of rhythm and tied to the next, instead of one note with an odd length
    that can only be written as a 12:7-style tuplet."""
    import math

    cuts = [b for b in range(math.floor(start) + 1, math.ceil(start + dur))
            if (b - 1 in trip) != (b in trip)]
    edges = [start, *cuts, start + dur]
    return [(x, y - x) for x, y in zip(edges, edges[1:])]


def quantize(notes, bpm, grid=0.25, mono=False, min_triplet=2, fine=None, clear=0.17):
    """Seconds -> quarter-note offsets (Fractions) snapped to `grid`, or to triplet thirds in
    beats that are sung in triplets (see triplet_beats; `min_triplet` is its min_notes).

    Notes may carry a lyric as a 6th field. In a single line, a worded note that would land
    on the same slot as the note before it moves to the next half-grid slot (next third in a
    triplet beat) instead of merging into it, so each word keeps its own note.

    A 7th field is a grace-note pitch, kept with the note it leads into.

    With a `fine` grid (e.g. 16ths under an 8th-note `grid`), a time snaps to the fine grid only
    when it's at least `clear` beats from the nearest `grid` line: clearly sung there, not just
    a little early or late, so loose timing reads as 8ths rather than a page of 16ths.

    Returns ({start: (dur, [(pitch, amp)], connected, lyric, grace)}, triplet beats); split each
    note with rhythm_pieces before writing it."""
    import math
    from fractions import Fraction

    beat = 60.0 / bpm
    g = Fraction(grid).limit_denominator(64)
    third = Fraction(1, 3)
    # Triplet or straight is judged against 16ths (what's sung), even when writing on 8ths.
    trip = triplet_beats([n[0] / beat for n in notes], min(grid, 0.25), min_triplet)

    def step(t):
        return third if math.floor(t) in trip else g

    def snap(x):
        b = math.floor(x)
        if b in trip:
            return b + Fraction(round((x - b) * 3), 3)
        if fine and abs(x - b - round((x - b) / grid) * grid) >= clear:
            f = Fraction(fine).limit_denominator(64)
            return b + round((x - b) / fine) * f
        return b + round((x - b) / grid) * g

    events = {}
    prev = None
    for s, e, p, a, *rest in sorted(notes, key=lambda n: n[0]):
        connected = bool(rest and rest[0])
        lyric = rest[1] if len(rest) > 1 else None
        grace = rest[2] if len(rest) > 2 else None
        qs = snap(s / beat)
        qe = max(snap(e / beat), qs + step(qs))
        if mono and prev is not None and qs <= prev:
            if lyric and events[prev][3]:
                bump = third if math.floor(prev) in trip else g / 2
                qs = prev + bump
                qe = max(qe, qs + bump)
            else:
                qs = prev
        dur, pitches, conn, lyr, gr = events.get(qs, (0, [], connected, None, grace))
        if p not in [x[0] for x in pitches]:
            pitches.append((p, a))
        events[qs] = (max(dur, qe - qs), pitches, conn, lyr or lyric, gr)
        prev = qs
    # One voice per staff: cut each event off at the next onset, and fill gaps of a grid step
    # or less so the part reads legato instead of littered with tiny rests.
    starts = sorted(events)
    for i, st in enumerate(starts[:-1]):
        dur, pitches, conn, lyr, gr = events[st]
        gap = starts[i + 1] - st
        events[st] = (gap if gap - dur <= g else dur, pitches, conn, lyr, gr)
    return events, trip


def quantize_line(notes, bpm, detail):
    """quantize for a single line: each beat gets the plainest rhythm that fits where its notes
    fall (see rhythm.place_notes), so three even notes in a beat are a triplet and loose timing
    is still 8ths. Detailed follows the timing more closely."""
    import rhythm

    beat = 60.0 / bpm
    notes = sorted(notes, key=lambda n: n[0])
    places, trip = rhythm.place_notes([n[0] / beat for n in notes], extra=0.4 if detail == "detailed" else 1.0)
    events, length = {}, {}
    for (s, e, p, a, *rest), q in zip(notes, places):
        connected, lyric, grace = (list(rest) + [None] * 3)[:3]
        b = math.floor(e / beat)
        step = Fraction(1, 3) if b in trip else Fraction(1, 2)
        end = b + round((e / beat - b) / step) * step
        if q in events:   # no room for both: the longer one's pitch, to the later one's end
            dur, pitches, conn, lyr, gr = events[q]
            both = [(p, a)] + pitches if e - s > length[q] else pitches + [(p, a)]
            length[q] = max(length[q], e - s)
            events[q] = (max(dur, end - q), both, conn, " ".join(filter(None, (lyr, lyric))) or None, gr)
            continue
        length[q] = e - s
        events[q] = (max(end - q, Fraction(1, 3) if math.floor(q) in trip else Fraction(1, 4)),
                     [(p, a)], bool(connected), lyric, grace)
    starts = sorted(events)
    for st, nxt in zip(starts, starts[1:]):
        dur, *rest = events[st]
        gap = nxt - st
        events[st] = (gap if gap - dur <= Fraction(1, 2) else dur, *rest)
    return events, trip


def words_to_notes(notes, words, tol=0.25, min_len=0.08, reach=0.5):
    """Give every word its own note: each word claims the nearest unclaimed note onset within
    `tol` s, otherwise splits the note it starts inside (same pitch, new attack), otherwise
    takes the next note within `reach` s. A note starting a word is never slurred to the one
    before it. Returns notes with the word as a 6th field (None for a word's later notes)."""
    notes = sorted([list(n[:5]) + [None] for n in notes], key=lambda n: n[0])
    for ws, _, text in words:     # in sung order
        text = clean_word(text)
        if not text:
            continue
        last = max((i for i, n in enumerate(notes) if n[5] is not None), default=-1)
        free = [i for i in range(last + 1, len(notes)) if abs(notes[i][0] - ws) <= tol]
        inside = next((i for i in range(max(last, 0), len(notes))
                       if notes[i][0] + min_len <= ws <= notes[i][1] - min_len), None)
        if free:
            i = min(free, key=lambda i: abs(notes[i][0] - ws))
        elif inside is not None:
            n = notes[inside]
            notes.insert(inside + 1, [ws, n[1], n[2], n[3], False, None])
            n[1] = ws
            i = inside + 1
        else:
            i = next((i for i in range(last + 1, len(notes)) if 0 <= notes[i][0] - ws <= reach), None)
            if i is None:
                if last >= 0 and ws - notes[last][1] < reach:   # too close to split: share
                    notes[last][5] += " " + text
                continue
        notes[i][4] = False
        notes[i][5] = text
    return [tuple(n) for n in notes]


def transcribe_harmony(stem: Path, lead_notes, min_len=0.1, level_db=-16.0):
    """Backing-vocal notes (harmonies under/over the lead), in audio time.

    The vocals stem is split into lead and backing vocals (karaoke.py), and GAME transcribes the
    backing track. Kept: notes no more than `level_db` below the whole vocals track (quieter
    is lead leaking through the split), that don't just double the lead in unison or octaves.
    """
    import librosa
    import numpy as np
    import soundfile as sf
    import game
    import karaoke

    lead_path, back_path = stem.with_name(f"lead_{stem.name}"), stem.with_name(f"backing_{stem.name}")
    if not back_path.exists():
        log("Separating the lead vocal from the backing vocals")
        lead, back = karaoke.split(stem)
        for path, y in ((lead_path, lead), (back_path, back)):
            sf.write(path, np.clip(y.T, -1, 1), karaoke.SR, subtype="PCM_16")
    log("Transcribing the backing vocals with GAME")
    raw = game.Game().transcribe(back_path)

    hop, sr = 220, 22050
    rms = lambda path: 20 * np.log10(librosa.feature.rms(
        y=librosa.load(str(path), sr=sr, mono=True)[0], frame_length=2048, hop_length=hop)[0] + 1e-9)
    back_db, all_db = rms(back_path), rms(stem)
    notes = []
    for s, e, score in raw:
        a, b = int(s * sr / hop), max(int(e * sr / hop), int(s * sr / hop) + 1)
        pitch = int(round(score))
        if e - s < min_len or np.median(back_db[a:b] - all_db[a:b]) < level_db:
            continue
        under = [n[2] for n in lead_notes if min(e, n[1]) - max(s, n[0]) > 0.5 * (e - s)]
        if under and all((pitch - q) % 12 == 0 for q in under):
            continue   # the lead, doubled
        notes.append((s, e, pitch, 1.0, False))
    log(f"Found {len(notes)} harmony notes")
    return notes, lead_path, back_path


def add_harmony(sidecar_path: Path):
    """Add backing-vocal harmony to an already transcribed vocals score (its .json sidecar)."""
    info = json.loads(sidecar_path.read_text())
    if info["part"] != "vocals":
        raise PipelineError("Harmonies can only be added to a vocals score.")
    offset = info["audio_offset"]
    lead = [(n[0] + offset, n[1] + offset, n[2]) for n in info["notes"]]
    notes, lead_path, back_path = transcribe_harmony(Path(info["stem"]), lead)
    info["harmony"] = [[max(s - offset, 0), max(e - offset, 0), p, a, c] for s, e, p, a, c in notes]
    info["lead_vocals"], info["backing_vocals"] = str(lead_path), str(back_path)
    sidecar_path.write_text(json.dumps(info))
    save_originals(sidecar_path)
    return sidecar_path


# ---------------------------------------------------------------- notation / rendering

def tied_pieces(make, start, dur, trip):
    """Elements for one note, cut by rhythm_pieces and tied together. `make()` builds each piece."""
    from music21 import tie

    pieces = rhythm_pieces(start, dur, trip)
    els = []
    for i, (s, d) in enumerate(pieces):
        el = make()
        el.quarterLength = d
        if len(pieces) > 1:
            el.tie = tie.Tie("start" if i == 0 else "stop" if i == len(pieces) - 1 else "continue")
        els.append((s, el))
    return els


def add_divisi(lead, harmony):
    """Where the harmony sings, split the lead's bars into two voices: lead stems up, harmony
    stems down (its rests hidden, so a part that only joins in briefly stays uncluttered)."""
    from music21 import note, stream

    for m1, m2 in zip(lead.getElementsByClass(stream.Measure), harmony.getElementsByClass(stream.Measure)):
        if not any(isinstance(n, note.Note) for n in m2.notesAndRests):
            continue
        v1, v2 = stream.Voice(id="1"), stream.Voice(id="2")
        for v, m, stem in ((v1, m1, "up"), (v2, m2, "down")):
            for el in list(m.notesAndRests):
                off = el.offset
                m.remove(el)
                if el.isRest:
                    if v is v2:
                        el.style.hideObjectOnPrint = True
                else:
                    el.stemDirection = stem
                for t in el.duration.tuplets:   # triplet brackets on the stem side
                    t.placement = "above" if stem == "up" else "below"
                v.insert(off, el)
        m1.insert(0, v1)
        m1.insert(0, v2)


# ---------------------------------------------------------------- scores as editable note lists
#
# A score is worked out in two steps: score_events turns the transcription into a "note list"
# (plain JSON: concert pitch, positions in quarter notes from bar 1), and events_score draws a
# note list with music21. The viewer edits note lists and saves them, so an edited score is
# drawn exactly like a transcribed one. Note list format:
#
#   {"version": 1, "part", "mono", "bpm", "title", "time_sig": "4/4", "key": ["D", "major"],
#    "length": "336" (quarter notes, rounded up to whole bars when drawn),
#    "staves": [[note, ...], ...] (one staff, or treble + bass for chords),
#    "harmony": [note, ...] (optional second voice for the first staff),
#    "chords": [{"q": "8", "c": "Bm7", "unsure": true}, ...] (optional chord symbols, concert pitch),
#    "key_changes": [{"q": "160", "key": ["C", "minor"]}, ...] (optional, at bar starts)}
#   note: {"q": "17/3" (start), "d": "1/3" (length), "p": [54] (MIDI pitches; several = a chord),
#          "lyric": "word", "slur": true (slurred from the note before), "grace": 52 (a grace
#          note's pitch), "unsure": true (drawn grey)} - all but q, d and p optional.

EVENTS_VERSION = 1


def _frac(x) -> str:
    from fractions import Fraction
    return str(Fraction(x).limit_denominator(960))


def detect_key(notes, chords=None):
    """Key estimate: the major or minor key whose profile best fits how long each pitch class
    is sung and, equally, how much of it is in the chords (per-beat probabilities, see
    add_chords). The tune alone is thin evidence: a few notes can tip it into another key."""
    import numpy as np
    from music21 import key

    sung = np.zeros(12)
    for s, e, p, *_ in notes:
        sung[p % 12] += max(e - s, 0)
    if not sung.sum():
        return key.Key("C")
    hist = sung / sung.sum()
    if chords:
        chroma = chord_chroma(chords).sum(0)
        if chroma.sum():
            hist = hist + chroma / chroma.sum()
    fit = [np.corrcoef(hist, np.roll(_KK[m], t))[0, 1] for m in (0, 1) for t in range(12)]
    best = int(np.argmax(np.nan_to_num(fit)))
    return _plain_key(key.Key(_PC_NAMES[best % 12], "major" if best < 12 else "minor"))


# ---------------------------------------------------------------- chord symbols
#
# Chords are written as text in one plain spelling - root, suffix, optional "/bass": "Bb7",
# "F#m7b5", "Ebmaj7", "C/E", "N.C." - and drawn in the chosen look's style (Jazz: "E-7",
# "EbΔ7", "F#ø7"). parse_chord also reads the usual other ways of typing them.

# suffix -> (MusicXML kind, Jazz-look text). The model's 14 qualities, then common extras.
CHORD_KINDS = {
    "": ("major", ""), "m": ("minor", "-"), "dim": ("diminished", "°"), "aug": ("augmented", "+"),
    "m6": ("minor-sixth", "-6"), "6": ("major-sixth", "6"), "m7": ("minor-seventh", "-7"),
    "mMaj7": ("major-minor", "-Δ7"), "maj7": ("major-seventh", "Δ7"), "7": ("dominant", "7"),
    "dim7": ("diminished-seventh", "°7"), "m7b5": ("half-diminished", "ø7"),
    "sus2": ("suspended-second", "sus2"), "sus4": ("suspended-fourth", "sus4"),
    "9": ("dominant-ninth", "9"), "maj9": ("major-ninth", "Δ9"), "m9": ("minor-ninth", "-9"),
    "11": ("dominant-11th", "11"), "m11": ("minor-11th", "-11"), "13": ("dominant-13th", "13"),
    "maj13": ("major-13th", "Δ13"), "m13": ("minor-13th", "-13"), "7sus4": ("suspended-fourth", "7sus4"),
    "6/9": ("major-sixth", "6/9"), "add9": ("major", "add9"), "7alt": ("dominant", "7alt"),
    "7b9": ("dominant", "7b9"), "7#9": ("dominant", "7#9"), "7#11": ("dominant", "7#11"),
    "7b13": ("dominant", "7b13"), "7#5": ("augmented-seventh", "7#5"), "7b5": ("dominant", "7b5"),
    "maj7#11": ("major-seventh", "Δ7#11"), "aug7": ("augmented-seventh", "+7"),
}
MODEL_SUFFIX = {"maj": "", "min": "m", "dim": "dim", "aug": "aug", "min6": "m6", "maj6": "6",
                "min7": "m7", "minmaj7": "mMaj7", "maj7": "maj7", "7": "7", "dim7": "dim7",
                "hdim7": "m7b5", "sus2": "sus2", "sus4": "sus4"}
# Other ways of typing a suffix (checked longest first, after unicode is plained out).
_SUFFIX_ALIASES = {
    "": "", "M": "", "maj": "", "major": "", "-": "m", "mi": "m", "min": "m", "minor": "m",
    "o": "dim", "°": "dim", "+": "aug", "-6": "m6", "mi6": "m6", "min6": "m6", "M6": "6", "maj6": "6",
    "-7": "m7", "mi7": "m7", "min7": "m7", "M7": "maj7", "Ma7": "maj7", "Maj7": "maj7", "^7": "maj7",
    "^": "maj7", "Δ": "maj7", "Δ7": "maj7", "major7": "maj7", "o7": "dim7", "°7": "dim7",
    "ø": "m7b5", "ø7": "m7b5", "-7b5": "m7b5", "mi7b5": "m7b5", "min7b5": "m7b5", "m7(b5)": "m7b5",
    "-Δ7": "mMaj7", "-maj7": "mMaj7", "m(maj7)": "mMaj7", "mmaj7": "mMaj7", "minmaj7": "mMaj7",
    "-^7": "mMaj7", "sus": "sus4", "7sus": "7sus4", "+7": "aug7", "7+": "aug7", "-9": "m9",
    "Δ9": "maj9", "M9": "maj9", "-11": "m11", "Δ13": "maj13", "-13": "m13", "69": "6/9", "Δ7#11": "maj7#11",
    "alt": "7alt",
}


def parse_chord(text: str):
    """Typed chord text -> its plain spelling ("Bbm7", "C/E", "N.C."), or None if it isn't
    one. Takes jazz shorthand (E-7, EbΔ, F#ø, C°7) and unicode accidentals."""
    t = (text or "").strip().replace("♭", "b").replace("♯", "#").replace("△", "Δ").replace(" ", "")
    if t.upper().replace(".", "") in ("NC", "N"):
        return "N.C."
    m = re.fullmatch(r"([A-Ga-g])([b#]?)(.*?)(?:/([A-Ga-g])([b#]?))?", t)
    if not m:
        return None
    root = m.group(1).upper() + m.group(2)
    suffix = m.group(3)
    suffix = _SUFFIX_ALIASES.get(suffix, suffix)
    if suffix not in CHORD_KINDS:
        # Something like "7(b9,#11)": keep it as typed if it reads like chord extensions.
        if not re.fullmatch(r"(m|maj|dim|aug|sus|add|alt|[0-9b#+()/,\-])*", suffix) or len(suffix) > 14:
            return None
    bass = f"/{m.group(4).upper()}{m.group(5)}" if m.group(4) else ""
    return root + suffix + bass


def split_chord(text: str):
    """Plain spelling -> (root, suffix, bass or None); (None, None, None) for N.C."""
    if text == "N.C.":
        return None, None, None
    m = re.fullmatch(r"([A-G][b#]?)(.*?)(?:/([A-G][b#]?))?", text)
    return m.group(1), m.group(2), m.group(3)


def chord_suffix_text(suffix: str, jazz: bool) -> str:
    """How a suffix is written: as spelled, or in the Jazz look's shorthand."""
    if not jazz:
        return suffix
    if suffix in CHORD_KINDS:
        return CHORD_KINDS[suffix][1]
    return re.sub(r"^m(?!aj)", "-", suffix).replace("maj", "Δ")


def chord_symbol(text: str, jazz=False):
    """Plain spelling -> a music21 ChordSymbol (or NoChord) whose kind is right for MusicXML
    and whose shown text is the look's."""
    from music21 import harmony

    root, suffix, bass = split_chord(text)
    if root is None:
        nc = harmony.NoChord()
        nc.chordKindStr = "N.C."
        return nc
    kind = CHORD_KINDS.get(suffix, (None,))[0]
    if kind is None:   # an extension we don't have a kind for: the nearest plain one
        kind = ("minor-seventh" if re.match(r"m(?!aj)", suffix) and "7" in suffix else "minor"
                if re.match(r"m(?!aj)", suffix) else "major-seventh" if suffix.startswith("maj")
                else "dominant" if re.match(r"[0-9]", suffix) else "major")
    cs = harmony.ChordSymbol(root=root.replace("b", "-"), kind=kind,
                             bass=bass.replace("b", "-") if bass else None)
    cs.chordKindStr = chord_suffix_text(suffix, jazz)
    return cs


def chord_name(root_pc: int, suffix: str, k) -> str:
    """A chord's plain spelling, its root spelled for the key `k` (a music21 Key)."""
    from music21 import pitch as m21pitch

    names = {p.pitchClass: p.name for p in k.getScale().getPitches()}
    name = names.get(root_pc)
    if name is None:
        p = m21pitch.Pitch(root_pc)
        if p.accidental and p.accidental.name in ("sharp", "flat") \
                and (k.sharps < 0) != (p.accidental.name == "flat"):
            p = p.getEnharmonic()
        name = p.name
    if len(name) > 2 or name in ("Cb", "Fb", "E#", "B#") and abs(k.sharps) < 6:
        name = m21pitch.Pitch(root_pc).name   # no Cb/E#/double accidentals outside far keys
    return name.replace("-", "b") + suffix


def mix_chord_probs(audio: Path, stem: Path):
    """BTC's chord probabilities per frame of the full mix, cached next to the stem."""
    import numpy as np
    import chords as btc

    cache = stem.with_name("mix.chords.npy")
    if cache.exists() and cache.stat().st_mtime >= audio.stat().st_mtime:
        return np.load(cache)
    log("Estimating chords")
    probs = btc.chord_probs(audio)
    np.save(cache, probs.astype(np.float32))
    return probs


def downbeat_offset(probs, offset, bpm, first=None, per_bar=4, bars=32, sure=0.4, min_changes=4):
    """Move bar 1 to the beat (of the `per_bar` in a bar from `offset`) where the chords change most
    often over the first `bars` bars: chords mostly change on the downbeat, while the music's
    first sound often isn't one (a pickup, a fade-in). Only the start is used, since a song
    can drop or add a beat between sections (a 2/4 bar before a chorus), which a single time
    signature can't follow. If notes start (`first`, seconds) before that beat, bar 1 goes a
    bar earlier instead, so they become a pickup rather than being cut."""
    import chords as btc

    beat = 60.0 / bpm
    roots = []
    for b in range(bars * per_bar):
        a, e = int(round((offset + b * beat) / btc.FRAME_S)), int(round((offset + (b + 1) * beat) / btc.FRAME_S))
        if e > len(probs) or a < 0:
            break
        mean = probs[a:max(e, a + 1)].mean(0)
        i = int(mean.argmax())
        roots.append(i // 14 if i < 168 and mean[i] >= sure else None)
    changes = [0] * per_bar
    for b in range(1, len(roots)):
        if roots[b] is not None and roots[b - 1] is not None and roots[b] != roots[b - 1]:
            changes[b % per_bar] += 1
    best = max(range(per_bar), key=lambda k: changes[k])
    if changes[best] < min_changes or changes[best] <= changes[0]:
        return offset
    log(f"Chords change on beat {best + 1} of the bar: moving bar 1 to there")
    moved = offset + best * beat
    return moved - per_bar * beat if first is not None and first < moved - 0.05 else moved


def chord_roots(probs, offset, bpm, sure=0.4):
    """Per beat from bar 1: the root of the chord the model is sure of (>= `sure`), else None.
    Only the first part of each beat counts, so a chord that comes in half a beat early (pop
    does this a lot) belongs to the beat it's pushing towards."""
    import chords as btc

    beat, out, b = 60.0 / bpm, [], 0
    while True:
        a, e = int(round((offset + b * beat) / btc.FRAME_S)), int(round((offset + (b + 0.6) * beat) / btc.FRAME_S))
        if e > len(probs):
            return out
        mean = probs[max(a, 0):max(e, a + 1, 1)].mean(0)
        i = int(mean.argmax())
        out.append(i // 14 if a >= 0 and i < 168 and mean[i] >= sure else None)
        b += 1


def find_meter_changes(probs, offset, bpm, time_sig="4/4", switch=3.0, half=0.3, off=0.5):
    """Bars where a song adds or drops beats, as time signature changes [(q, "2/4"), ...].

    Chords mostly change on the downbeat. A smoothed best path (Viterbi) through which beat of
    the bar is the downbeat, beat by beat: a chord change votes for its beat (and, in 4/4,
    half as much for the beat two away, since chords often change mid-bar), and moving the
    downbeat costs `switch`. Where it moves, the bar before the new section's first downbeat
    (its first chord change there) is cut short (2/4, 3/4) - or, one beat short, the bar
    before it is made a beat longer (5/4) - and the original time signature resumes after."""
    import numpy as np

    num, den = map(int, time_sig.split("/"))
    if den != 4 or num < 2:
        return []
    roots = chord_roots(probs, offset, bpm)
    n = len(roots)
    if n < 4 * num:
        return []
    change = np.array([0.0] + [float(a is not None and b is not None and a != b)
                               for a, b in zip(roots, roots[1:])])
    vote = np.array([1.0 if k == 0 else half if num == 4 and k == 2 else -off for k in range(num)])
    # Half a bar extra (2/4) is common in 4/4; one beat more or less is rare, so needs more.
    move = np.array([[0.0 if i == j else switch * (2 if num == 4 and (j - i) % 2 else 1)
                      for j in range(num)] for i in range(num)])
    score = -move[0]
    back = []
    for b in range(n):
        if b:
            cand = score[:, None] - move   # from phase i to j
            back.append(cand.argmax(0))
            score = cand.max(0)
        score = score + change[b] * vote[(b - np.arange(num)) % num]
    path = [int(score.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    path.reverse()

    changes, last = [], 0        # `last`: the latest bar line already fixed
    for b in range(1, n):
        old, new = path[b - 1], path[b]
        if old == new:
            continue
        first = next((x for x in range(b, n) if change[x] and (x - new) % num == 0), b)
        first = next(x for x in range(first, first + num) if (x - new) % num == 0)
        bar = max(x for x in range(last, first) if (x - old) % num == 0) if any(
            (x - old) % num == 0 for x in range(last, first)) else None
        if bar is None:
            continue
        short = first - bar
        if short >= 2:
            changes += [(bar, f"{short}/4"), (first, time_sig)]
        elif bar - num >= last:
            changes += [(bar - num, f"{num + short}/4"), (first, time_sig)]
        else:
            continue
        last = first
    if changes:
        log("Found bars that add or drop beats: " + ", ".join(
            ts for q, ts in changes if ts != time_sig))
    return changes


def add_chords(sidecar_path: Path):
    """Estimate the chords (see chords.py) under a transcribed part and store them in its
    sidecar as per-beat probabilities: "chords": [[[label, p], ...] per beat from bar 1]."""
    import numpy as np
    import chords as btc

    info = json.loads(sidecar_path.read_text())
    probs = mix_chord_probs(Path(info["audio"]), Path(info["stem"]))
    beat, off = 60.0 / info["bpm"], info["audio_offset"]
    beats = []
    times = info.get("beats") or [off + b * beat for b in range(int((len(probs) * btc.FRAME_S - off) / beat) + 1)]
    for start, end in zip(times, times[1:]):
        a, e = start / btc.FRAME_S, end / btc.FRAME_S
        frames = probs[max(int(round(a)), 0):max(int(round(e)), int(round(a)) + 1)]
        if not len(frames):
            break
        mean = frames.mean(0)
        top = np.argsort(mean)[::-1][:8]
        beats.append([[int(i), round(float(mean[i]), 3)] for i in top if mean[i] >= 0.005])
    info["chords"] = beats
    sidecar_path.write_text(json.dumps(info))
    return len(beats)


def _beat_matrix(beats):
    """Stored per-beat chord probabilities -> a dense (beats, 170) array (the left-over
    probability spread evenly)."""
    import numpy as np
    from chords import N_LABELS

    m = np.zeros((len(beats), N_LABELS))
    for b, top in enumerate(beats):
        for i, p in top:
            m[b, i] = p
        m[b] += max(1 - m[b].sum(), 0) / N_LABELS
    return m


CHORD_TONES = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
               "min6": (0, 3, 7, 9), "maj6": (0, 4, 7, 9), "min7": (0, 3, 7, 10),
               "minmaj7": (0, 3, 7, 11), "maj7": (0, 4, 7, 11), "7": (0, 4, 7, 10),
               "dim7": (0, 3, 6, 9), "hdim7": (0, 3, 6, 10), "sus2": (0, 2, 7), "sus4": (0, 5, 7)}
# For the Simple level: each quality folded into its plain triad.
TRIAD_OF = {"maj": "maj", "aug": "maj", "maj6": "maj", "maj7": "maj", "7": "maj", "sus2": "maj",
            "sus4": "maj", "min": "min", "min6": "min", "min7": "min", "minmaj7": "min",
            "dim": "dim", "dim7": "dim", "hdim7": "dim"}
# How each detail level writes chords: beats per chord slot, the cost (in log probability)
# of changing chord, the extra cost of changing anywhere but the start of a bar, and below
# what confidence Detailed greys a chord.
CHORD_LEVELS = {"simple": dict(slot="bar", change=1.2, offbar=0.0),
                "balanced": dict(slot="half", change=0.9, offbar=0.5),
                "detailed": dict(slot="beat", change=0.7, offbar=0.35)}
UNSURE_CHORD = 0.3


def chord_events(beats, detail, meter_map, length, keys):
    """Per-beat chord probabilities -> chord symbols for a detail level:
    [{"q": start (quarter notes), "c": "Bm7", "unsure": True?}].

    Simple: one plain triad per bar. Balanced: up to two chords a bar, a seventh's quality
    only where the model is fairly sure of it (else the plain triad). Detailed: changes on
    any beat, every quality the model knows, unsure ones grey. A smoothed best path
    (Viterbi) through the chord probabilities, so chords don't flicker."""
    import math
    import numpy as np
    from fractions import Fraction
    from chords import NO_CHORD, label

    if not beats:
        return []
    probs = _beat_matrix(beats)
    level = CHORD_LEVELS[detail]
    n_beats = min(len(probs), int(math.ceil(float(length))))
    probs = probs[:n_beats]
    # Each bar's slots: the whole bar, its halves, or its beats.
    starts, bar_lines = [], set()
    for start, blen, _ in meter_map.bars(n_beats):
        start, blen = int(start), int(blen)
        slot = {"bar": blen, "half": blen // 2 if blen % 2 == 0 and blen >= 4 else blen, "beat": 1}[level["slot"]]
        bar_lines.add(start)
        starts += [x for x in range(start, start + max(blen, 1), max(slot, 1)) if x < n_beats]
    ends = starts[1:] + [n_beats]

    # The labels the slots choose between (Simple: triads, with their qualities' probability).
    names = []          # (root pc, quality) or None for no chord
    cols = []           # per name, the label columns it adds up
    index = {}
    for i in range(probs.shape[1]):
        lab = label(i)
        if lab is None:
            name = None
        else:
            name = (lab[0], TRIAD_OF[lab[1]] if detail == "simple" else lab[1])
        if name not in index:
            index[name] = len(names)
            names.append(name)
            cols.append([])
        cols[index[name]].append(i)
    folded = np.stack([probs[:, c].sum(1) for c in cols], axis=1)

    slots = np.stack([folded[s:max(e, s + 1)].mean(0) for s, e in zip(starts, ends)])
    ll = np.log(slots + 1e-4)
    # Viterbi: changing chord costs `change`, more off the bar line.
    n = len(names)
    score, back = ll[0].copy(), []
    for t in range(1, len(starts)):
        cost = level["change"] + (level["offbar"] if starts[t] not in bar_lines else 0)
        best_prev = score.argmax()
        stay, move = score, score[best_prev] - cost
        choose_move = move > stay
        back.append(np.where(choose_move, best_prev, np.arange(n)))
        score = np.maximum(stay, move) + ll[t]
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path.reverse()

    out = []
    for t, s in enumerate(starts):
        name = names[path[t]]
        if out and out[-1]["name"] == name:
            out[-1]["slots"].append(t)
            continue
        out.append({"name": name, "q": s, "slots": [t]})
    events = []
    for seg in out:
        name = seg["name"]
        conf = float(np.mean([slots[t, path[t]] for t in seg["slots"]]))
        span = sum(ends[t] - starts[t] for t in seg["slots"])
        if name is None:
            # Silence before the first chord needs no mark; a gap of a bar or more later is
            # written N.C.; a short one just continues the chord before it.
            if events and span >= meter_map.bar_length(meter_map.time_sig):
                events.append({"q": _frac(seg["q"]), "c": "N.C."})
            continue
        root, quality = name
        if detail == "balanced" and quality not in ("maj", "min"):
            # A seventh (or 6th, sus...) only if the model gives it most of its triad's share.
            family = [i for i, nm in enumerate(names) if nm and nm[0] == root and TRIAD_OF[nm[1]] == TRIAD_OF[quality]]
            share = np.mean([slots[t, path[t]] / max(slots[t, family].sum(), 1e-9) for t in seg["slots"]])
            if share < 0.45 and TRIAD_OF[quality] in ("maj", "min"):
                quality = TRIAD_OF[quality]
        k = keys.at_q(seg["q"]) if hasattr(keys, "at_q") else keys
        text = chord_name(root, MODEL_SUFFIX[quality], k)
        if events and events[-1]["c"] == text:
            continue
        ev = {"q": _frac(Fraction(seg["q"])), "c": text}
        if detail == "detailed" and conf < UNSURE_CHORD:
            ev["unsure"] = True
        events.append(ev)
    return events


def chord_chroma(beats):
    """Per-beat pitch-class weights implied by the chord probabilities: (beats, 12)."""
    import numpy as np
    from chords import label

    probs = _beat_matrix(beats)
    tones = np.zeros((probs.shape[1], 12))
    for i in range(probs.shape[1]):
        lab = label(i)
        if lab:
            for iv in CHORD_TONES[lab[1]]:
                tones[i, (lab[0] + iv) % 12] = 1.0
    return probs @ tones


# Krumhansl-Kessler key profiles (major, minor), tonic first.
_KK = ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
       [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEY_MIN_BARS = 8      # a new key must hold at least this many bars
KEY_CHANGE_COST = 6   # how much better (summed correlation) a new key must fit to switch


def detect_key_changes(notes_q, chord_beats, meter_map, length, first):
    """Where a song changes key: [(bar start in quarter notes, music21 Key)], beginning with
    (0, `first`) - the whole-song key - when nothing changes.

    `notes_q`: melody as (start, end, pitch) in quarter notes. Every bar gets a pitch-class
    profile from its melody and chords, a few bars either side are pooled, and a smoothed best
    path through the 24 keys (Viterbi, with a cost for changing) decides. Relative keys share
    a key signature, so only changes of signature count, and only ones that last
    KEY_MIN_BARS."""
    import numpy as np
    from music21 import key

    bars = meter_map.bars(length)
    n_bars = len(bars)
    hist = np.zeros((n_bars, 12))
    for s, e, p in notes_q:
        b = meter_map.index(s, bars)
        if 0 <= s < bars[-1][0] + bars[-1][1]:
            hist[b, p % 12] += min(e - s, bars[b][1])
    if chord_beats:
        chroma = chord_chroma(chord_beats)
        for b in range(min(len(chroma), int(bars[-1][0] + bars[-1][1]))):
            hist[meter_map.index(b, bars)] += chroma[b]
    if n_bars < 2 * KEY_MIN_BARS or hist.sum() == 0:
        return [(0, first)]
    pooled = np.stack([hist[max(i - 2, 0):i + 3].sum(0) for i in range(n_bars)])
    profiles = np.array([np.roll(_KK[m], t) for m in (0, 1) for t in range(12)])   # 24 keys

    def corr(v):
        if v.sum() == 0:
            return np.zeros(24)
        a = (v - v.mean()) / (v.std() + 1e-9)
        b = (profiles - profiles.mean(1, keepdims=True)) / profiles.std(1, keepdims=True)
        return (b @ a) / 12

    fit = np.stack([corr(v) for v in pooled])          # (bars, 24)
    sig = []
    for m in (0, 1):
        for t in range(12):
            k = key.Key(_PC_NAMES[t], "major" if m == 0 else "minor")
            sig.append((k.sharps + 12) % 12)               # enharmonic signatures are the same
    sig = np.array(sig)
    same = sig[:, None] == sig[None, :]
    # The melody alone is thin evidence (a borrowed phrase looks like a new key): ask more.
    cost = np.where(same, 0.0, KEY_CHANGE_COST * (1 if chord_beats else 2))
    score, back = fit[0].copy(), []
    for t in range(1, n_bars):
        cand = score[:, None] - cost                       # from i to j
        back.append(cand.argmax(0))
        score = cand.max(0) + fit[t]
    path = [int(score.argmax())]
    for b in reversed(back):
        path.append(int(b[path[-1]]))
    path.reverse()

    # Sections of one signature; short ones join the section before.
    sections = []
    for b, k in enumerate(path):
        if sections and sig[sections[-1][1]] == sig[k]:
            continue
        sections.append([b, k])
    merged = []
    for i, (start, k) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else n_bars
        if merged and (end - start < KEY_MIN_BARS or sig[merged[-1][1]] == sig[k]):
            continue
        merged.append([start, k])
    if len(merged) < 2:
        return [(0, first)]
    # Pooling smears where a change happens: move each one to the bar (within a few) that best
    # splits the old key's bars from the new key's, judged bar by bar.
    raw = np.stack([corr(v) for v in hist])
    for i in range(1, len(merged)):
        a, b = merged[i - 1][1], merged[i][1]
        lo, hi = max(merged[i - 1][0] + 1, merged[i][0] - 8), min(merged[i][0] + 4,
                                                                   merged[i + 1][0] - 1 if i + 1 < len(merged) else n_bars - 1)
        fa = raw[:, sig == sig[a]].max(1)
        fb = raw[:, sig == sig[b]].max(1)
        merged[i][0] = max(range(lo, hi + 1), key=lambda c: fa[max(lo - 4, 0):c].sum() + fb[c:hi + 4].sum())
    # Each section's key: the better fitting of the signature's major and relative minor,
    # over the whole section. The first one is the whole-song key's if they share a signature.
    out = []
    for i, (start, _) in enumerate(merged):
        end = merged[i + 1][0] if i + 1 < len(merged) else n_bars
        f = fit[start:end].sum(0)
        best = int(np.argmax(np.where(sig == sig[merged[i][1]], f, -np.inf)))
        k = key.Key(_PC_NAMES[best % 12], "major" if best < 12 else "minor")
        if i == 0 and (first.sharps + 12) % 12 == (k.sharps + 12) % 12:
            k = first
        k = _plain_key(k)
        if out and out[-1][1].sharps == k.sharps:
            continue
        out.append((bars[start][0], k))
    return out if len(out) > 1 else [(0, first)]


_PC_NAMES = ["C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B"]


def _plain_key(k):
    """The same key spelled with the fewer accidentals (Db major rather than C# major)."""
    from music21 import key

    if abs(k.sharps) <= 6:
        return k
    return key.Key(k.tonic.getEnharmonic().name, k.mode)


def break_events(breaks, sung, bpm, detail):
    """Written notes for the instrumental sections (marked "solo"), kept clear of the sung ones."""
    notes = [(s, e, p, 1.0, False, None, None) for s, e, p, _ in breaks]
    if detail == "simple":
        quantized, _ = quantize(simple_tune(notes, bpm), bpm, 0.5, True, 3, None)
    else:
        quantized, _ = quantize_line(notes, bpm, detail)
    taken = sorted((Fraction(e["q"]), Fraction(e["q"]) + Fraction(e["d"])) for e in sung if not e.get("unsure"))
    out = []
    for q, (dur, pitches, *_) in sorted(quantized.items()):
        if any(a <= q < b for a, b in taken):
            continue
        dur = min([dur] + [a - q for a, _ in taken if a > q])
        out.append({"q": _frac(q), "d": _frac(dur), "p": [max(pitches, key=lambda x: x[1])[0]], "solo": True})
    return out


def score_events(notes, part, mono, bpm, title, time_sig, detail="simple", words=None,
                 harmony=None, graces=None, scored=False, chords=None, time_changes=None,
                 sung=None, breaks=None) -> dict:
    """Notes (seconds from bar 1) -> a note list (see above) at the given detail level.

    `words` - optional [(start_s, end_s, text)] - each start a new note (see words_to_notes)
    and become lyrics. `harmony` - optional backing-vocal notes - becomes the second voice.
    `graces` - optional [(note start_s, pitch)] scoops (see find_graces) - become grace notes,
    except at the Simple level (just the tune). `scored`: the notes' strength field is a
    confidence (see note_confidence), which decides what Balanced leaves out and Detailed
    marks unsure. `chords` - optional per-beat chord probabilities (see add_chords) - become
    chord symbols, and help find key changes. `time_changes` - optional [(q, "2/4")] (see
    find_meter_changes) - bars that change time signature."""
    meter_map = Meter(time_sig, time_changes)
    notes_q = [(s * bpm / 60, e * bpm / 60, p) for s, e, p, *_ in notes]
    k = detect_key(notes_q, chords)
    song_q = max([e for _, e, _ in notes_q] + [len(chords or ())])
    keys = KeyMap(detect_key_changes(notes_q, chords, meter_map, song_q, k), bpm)
    if mono:
        if words:
            notes = words_to_notes(notes, words)
        grace_of = {round(s, 4): p for s, p in graces or ()}
        notes = simplify([(*n[:5], n[5] if len(n) > 5 else None, grace_of.get(round(n[0], 4)))
                          for n in notes], detail, keys, bpm, scored)
    slides = []
    if mono and scored and detail == "balanced":
        notes, slides = shorten_runs(join_held(notes))
    staves = [notes] if mono else [
        [n for n in notes if n[2] >= 60],  # treble
        [n for n in notes if n[2] < 60],   # bass
    ]
    # Balanced writes 8ths, with a 16th only where one is clearly sung (see quantize).
    grid = 0.25 if detail == "detailed" else 0.5
    fine = 0.25 if detail == "balanced" else None
    # Outside Detailed, only write triplets where 3+ notes make the rhythm worth reading.
    min_triplet = 2 if detail == "detailed" else 3
    def in_key_grace(g, main, q):
        """The scale note nearest where the scoop starts, on the same side of the main note."""
        scale = key_scale(keys.at_q(q))
        side = 1 if g > main else -1
        options = [x for x in (g, g - side, g + side) if x % 12 in scale and (x - main) * side > 0]
        return options[0] if options else g

    out_staves, end = [], 0
    for staff_notes in staves:
        evs = []
        quantized, _ = quantize_line(staff_notes, bpm, detail) if mono and detail != "simple" \
            else quantize(staff_notes, bpm, grid, mono, min_triplet, fine)
        for start, (dur, pitches, connected, lyric, grace) in sorted(quantized.items()):
            p = [max(pitches, key=lambda x: x[1])[0]] if mono else sorted({x[0] for x in pitches})
            ev = {"q": _frac(start), "d": _frac(dur), "p": p}
            if lyric:
                ev["lyric"] = lyric
            if mono and connected:
                ev["slur"] = True
            if mono and grace is not None:
                ev["grace"] = in_key_grace(grace, p[0], start)
            if scored and mono and detail == "detailed" and max(a for _, a in pitches) < SURE:
                ev["unsure"] = True
            evs.append(ev)
            end = max(end, start + dur)
        if mono and sung:
            touched = mark_slides(evs, slides, bpm)
            free = [e for e in evs if id(e) not in touched]
            match_sung(free, sung, bpm, staff_notes)
            if detail != "detailed":
                settle_in_key(free, sung, bpm, keys, chords, own_chromatics(notes, sung, keys, bpm))
            if detail == "balanced":
                evs = split_slides(evs, sung, bpm, touched)
        if mono and breaks:
            solo = break_events(breaks, evs, bpm, detail)
            at = [(Fraction(e["q"]), Fraction(e["q"]) + Fraction(e["d"])) for e in solo]
            evs = [e for e in evs if not e.get("unsure")   # a doubtful sung note gives way to it
                   or not any(a < Fraction(e["q"]) + Fraction(e["d"]) and Fraction(e["q"]) < b for a, b in at)]
            evs = sorted(evs + solo, key=lambda e: Fraction(e["q"]))
            end = max([end] + [b for _, b in at])
        out_staves.append(evs)
    length = meter_map.end(end)

    result = {"version": EVENTS_VERSION, "part": part, "mono": mono, "bpm": bpm, "title": title,
              "time_sig": time_sig, "key": [keys.keys[0][1].tonic.name, keys.keys[0][1].mode],
              "length": _frac(length),
              "staves": out_staves}
    if meter_map.changes:
        result["time_changes"] = [{"q": _frac(q), "time_sig": ts} for q, ts in meter_map.signatures(length)[1:]]
    if len(keys.keys) > 1:
        result["key_changes"] = [{"q": _frac(q), "key": [kk.tonic.name, kk.mode]} for q, kk in keys.keys[1:]
                                 if q < length]
    if chords:
        result["chords"] = chord_events(chords, detail, meter_map, length, keys)
    if mono and harmony:
        quantized, _ = quantize(snap_to_key(sorted(harmony), keys, max_len=float("inf")), bpm, grid,
                                mono=True, min_triplet=min_triplet)
        result["harmony"] = [{"q": _frac(s), "d": _frac(min(d, length - s)),
                              "p": [max(pitches, key=lambda x: x[1])[0]]}
                             for s, (d, pitches, *_) in sorted(quantized.items()) if s < length]
    return result


def events_triplets(events):
    """Beats that hold triplet rhythm: some note starts or ends on a third of a beat."""
    import math
    from fractions import Fraction

    trip = set()
    for ev in events:
        q, d = Fraction(ev["q"]), Fraction(ev["d"])
        for t in (q, q + d):
            if t.denominator % 3 == 0:
                trip.add(math.floor(t))
    return trip


def events_keys(ev: dict):
    """A note list's keys: [(start in quarter notes, music21 Key)], the first at 0."""
    from fractions import Fraction
    from music21 import key

    return [(Fraction(0), key.Key(*ev["key"]))] + sorted(
        (Fraction(c["q"]), key.Key(*c["key"])) for c in ev.get("key_changes") or ())


def events_score(ev: dict, lyrics=True, harmony=True, chords=True, jazz=False, solos=True):
    """Draw a note list (see above) as a music21 Score. Every note gets the id "n<staff>-<i>"
    ("h-<i>" in the harmony voice; "-<k>" on later tied pieces, "-g" on its grace note), so the
    viewer can tell which listed note a drawn one is. Chord symbols (`chords`) go above the
    first staff, written the Jazz way with `jazz`. Without `solos`, instrumental sections are
    left as rests."""
    from fractions import Fraction
    from music21 import chord, clef, expressions, key, layout, metadata, meter, note, spanner, stream
    from music21 import pitch as m21pitch

    keys = events_keys(ev)
    k = keys[0][1]
    mono = ev["mono"]
    meter_map = Meter(ev["time_sig"], [(c["q"], c["time_sig"]) for c in ev.get("time_changes") or ()])
    scale_names_of = {}

    def key_at(q):
        return [kk for s, kk in keys if s <= q][-1]

    def spell(midi_num, q=0):
        """Spell from the key at `q`: scale notes as the scale names them, others sharp in
        sharp keys and flat in flat keys. Marked as deliberate so transposing keeps the
        spelling (music21 re-guesses spellings it considers inferred, e.g. F# up a 6th -> Eb)."""
        k = key_at(q)
        if k.sharps not in scale_names_of:
            scale_names_of[k.sharps] = {p.pitchClass: p.name for p in k.getScale().getPitches()}
        name = scale_names_of[k.sharps].get(midi_num % 12)
        if name is None:
            name = m21pitch.Pitch(midi=midi_num).name
            p = m21pitch.Pitch(name)
            if k.sharps < 0 and p.accidental and p.accidental.name == "sharp":
                name = p.getEnharmonic().name
            elif k.sharps >= 0 and p.accidental and p.accidental.name == "flat":
                name = p.getEnharmonic().name
        p = m21pitch.Pitch(name)
        p.octave = midi_num // 12 - 1   # setting p.midi instead would re-guess the letter
        p.octave += round((midi_num - p.ps) / 12)   # Cb and B# belong to the next octave's number
        p.spellingIsInferred = False
        if p.accidental and p.accidental.name == "natural":
            p.accidental = None
        return p

    def grace_note(midi_num, q):
        n = note.Note(spell(midi_num, q)).getGrace()
        n.duration.slash = True   # a quick scoop (acciaccatura), not a melody note
        return n

    all_events = [e for staff in ev["staves"] for e in staff] + list(ev.get("harmony") or [])
    end = max([Fraction(e["q"]) + Fraction(e["d"]) for e in all_events] + [Fraction(ev["length"])])
    length = meter_map.end(end)

    def build(events, prefix, words=True, staff_clef=None):
        """One voice's notes as a Part, with ties where rhythm needs them, and slurs."""
        p = stream.Part()
        # Clef, key and time go in before the bars are made, so accidentals are worked out
        # against the key signature (otherwise every sharp in the key gets written out).
        p.insert(0, staff_clef or clef.TrebleClef())
        for q, kk in keys:
            if q < length:
                p.insert(q, key.KeySignature(kk.sharps))
        for q, ts in meter_map.signatures(length):
            p.insert(q, meter.TimeSignature(ts))
        trip = events_triplets(events)
        slurs, group, prev_end, drawn = [], [], None, []
        for i, e in enumerate(events):
            start, dur = Fraction(e["q"]), Fraction(e["d"])
            if dur <= 0 or not e["p"] or (e.get("solo") and not solos):
                continue
            pitches = [spell(m, start) for m in sorted(e["p"])]
            # Fresh pitches for each tied piece: a shared one would be transposed once per piece.
            make = (lambda: note.Note(copy.deepcopy(pitches[0]))) if len(pitches) == 1 \
                else (lambda: chord.Chord(copy.deepcopy(pitches)))
            pieces = tied_pieces(make, start, min(dur, length - start), trip)
            if e.get("grace") is not None:
                g = grace_note(e["grace"], start)
                g.id = f"{prefix}-{i}-g"
                p.insert(start, g)
            for j, (s, el) in enumerate(pieces):
                el.id = f"{prefix}-{i}" + (f"-{j}" if j else "")
                if e.get("unsure"):
                    el.style.color = UNSURE_COLOR
                p.insert(s, el)
            if words and lyrics and e.get("lyric"):
                pieces[0][1].addLyric(e["lyric"])
                if e.get("unsure"):   # the word itself isn't in doubt
                    pieces[0][1].lyrics[0].style.color = "#000000"
            if e.get("solo") and not (i and events[i - 1].get("solo")):
                mark = expressions.TextExpression("Instrumental")
                mark.placement = "above"
                p.insert(start, mark)
            els = [el for _, el in pieces]
            drawn.append((e, els, start, start + dur))
            # Slurred notes with no rest between them form a slur.
            # (A glissando already joins its two notes: a slur over it would only hide the line.)
            if e.get("slur") and group and prev_end == start and not drawn[-2][0].get("gliss"):
                group.extend(els)
            else:
                if len(group) > 1:
                    slurs.append(group)
                group = list(els)   # a copy: `drawn` keeps each note's own pieces
            prev_end = start + dur
        if len(group) > 1:
            slurs.append(group)
        # Glissandos: from the last written piece of a note to the first of the next.
        for (e, els, _, end_q), (_, nxt, start_q, _) in zip(drawn, drawn[1:]):
            if e.get("gliss") and end_q == start_q and len(els[-1].pitches) == len(nxt[0].pitches) == 1 \
                    and els[-1].pitches[0].midi != nxt[0].pitches[0].midi:
                line = spanner.Glissando(els[-1], nxt[0])
                line.lineType, line.label = "solid", None
                p.insert(0, line)
        for g in slurs:
            p.insert(0, spanner.Slur(g))
        # A word sung over several slurred notes gets an extender line to its last note
        # (marked here; the viewer writes it into the MusicXML, which music21 can't).
        if words and lyrics:
            for first, (e, els, _, _) in enumerate(drawn):
                last = first
                while e.get("lyric") and last + 1 < len(drawn) and drawn[last + 1][0].get("slur") \
                        and not drawn[last + 1][0].get("lyric") and drawn[last + 1][2] == drawn[last][3]:
                    last += 1
                if last > first:
                    els[0].editorial.extend = "start"
                    drawn[last][1][-1].editorial.extend = "stop"
        if p.highestTime < length:
            p.insert(p.highestTime, note.Rest(quarterLength=length - p.highestTime))
        p.makeRests(fillGaps=True, inPlace=True)
        p.makeNotation(inPlace=True)
        # Lengths no single note can show (e.g. 5 16ths) become tied notes here rather than on
        # export, so every drawn note gets its own id. Halves keep their note's id (split
        # here or at a barline); number the later ones.
        p.splitAtDurations(recurse=True)
        seen = {}
        for n in p.recurse().notes:
            if isinstance(n.id, str) and n.id in seen:
                seen[n.id] += 1
                n.id = f"{n.id}-b{seen[n.id]}"
            else:
                seen[n.id] = 0
        return p

    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.movementName = ev["title"]
    score.metadata.composer = f"{ev['part']} · {k.tonic.name} {k.mode} · {round(ev['bpm'])} BPM"
    parts = []
    for i, events in enumerate(ev["staves"]):
        # Treble by default (the viewer can switch single-staff parts to bass clef).
        p = build(events, f"n{i}", staff_clef=clef.TrebleClef() if mono or i == 0 else clef.BassClef())
        if i == 0 and harmony and ev.get("harmony"):
            add_divisi(p, build(ev["harmony"], "h", words=False))
        if i == 0 and chords and ev.get("chords"):
            add_chord_symbols(p, ev["chords"], jazz)
        parts.append(p)
        score.insert(0, p)
    if len(parts) > 1:
        score.insert(0, layout.StaffGroup(parts, symbol="brace"))
    return score


def add_chord_symbols(part, chords, jazz=False):
    """Put chord symbols into a part's bars (ids "c-<i>", in time order)."""
    from fractions import Fraction
    from music21 import stream

    measures = list(part.getElementsByClass(stream.Measure))
    for i, c in enumerate(chords):
        q = Fraction(c["q"])
        m = next((m for m in reversed(measures) if m.offset <= q), None)
        if m is None or q >= m.offset + m.barDuration.quarterLength:
            continue
        try:
            cs = chord_symbol(c["c"], jazz)
        except Exception:
            continue
        cs.id = f"c-{i}"
        if c.get("unsure"):
            cs.style.color = UNSURE_COLOR
        cs.writeAsChord = False
        m.insert(q - Fraction(m.offset), cs)


def saved_score(sidecar_path: Path, detail="simple"):
    """The transcription as a music21 Score, from the note lists save_originals keeps."""
    ev = json.loads((sidecar_path.parent / "originals" / f"{sidecar_path.stem}.{detail}.json").read_text())
    return events_score(ev, lyrics=False, chords=False)


def find_breaks(info, least=6.0, bars=3, clear=0.5):
    """The lead line of a song's instrumental sections (intro, solo, ending), from the recording
    without the vocals: [[start, end, midi, loudness], ...] in seconds from bar 1. Only sections
    with no singing for `least` seconds and `bars` bars, and only where one instrument clearly
    leads (its notes' median loudness is `clear` or more): between sung lines, or over plain
    chords, there's no tune to write."""
    import librosa
    import numpy as np
    import melody

    backing = Path(info["backing"])
    if info.get("beats") or not backing.exists():
        return []
    y, sr = librosa.load(str(backing), sr=22050, mono=True)
    off, dur = info["audio_offset"], len(y) / 22050
    sung = [n for n in info["notes"] if n[3] >= SURE or not info.get("scored")]
    edges = [0.0, *(t + off for n in sorted(sung) for t in n[:2]), dur]
    least = max(least, bars * int(info["time_sig"].split("/")[0]) * 60 / info["bpm"])
    gaps = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= least]
    if not gaps:
        return []
    log("Writing out the instrumental sections")
    heard = [n[:4] for n in transcribe_basic_pitch(backing, "melody", False)]
    line = melody.join_wobbles(melody.tidy_leaps(melody.pick_melody(heard), heard), y, sr)
    out = []
    for a, b in gaps:
        part = [n for n in line if n[0] >= max(a, off) - 0.05 and n[0] < b - 0.1]
        if len(part) >= 6 and np.median([n[3] for n in part]) >= clear:
            out += [[max(s - off, 0), min(e, b) - off, int(p), round(float(v), 3)] for s, e, p, v in part]
    return out


def settle_repeats(sidecar_path: Path):
    """Let a vocal line's own repeats (see repeats.py) decide its doubtful spots. Returns how many
    notes were split and how many re-pitched."""
    import librosa
    import numpy as np
    import repeats

    info = json.loads(sidecar_path.read_text())
    if not info.get("sung") or info.get("beats"):   # where the tempo moves, the two clocks differ
        return 0, 0
    y, _ = librosa.load(voice_track(Path(info["stem"])), sr=16000)
    db = 20 * np.log10(librosa.feature.rms(y=y, frame_length=640, hop_length=160)[0] + 1e-9)
    skip = round(info["audio_offset"] / SUNG_HOP)
    db = db[skip:] if skip >= 0 else np.r_[np.full(-skip, -99.0), db]
    midi = np.array([np.nan if x is None else x for x in info["sung"]], float)
    info["notes"], split, moved = repeats.settle(info["notes"], info["bpm"], db, midi)
    if split or moved:
        sidecar_path.write_text(json.dumps(info))
    return split, moved


def add_breaks(sidecar_path: Path) -> int:
    """Find a song's instrumental sections (see find_breaks) and store them. Returns the notes."""
    info = json.loads(sidecar_path.read_text())
    info["breaks"] = find_breaks(info)
    sidecar_path.write_text(json.dumps(info))
    return len(info["breaks"])


def save_originals(sidecar_path: Path):
    """Keep the transcription's note lists for all three detail levels, untouched by edits, in
    originals/ next to the score (the viewer's edits go in edits/)."""
    info = json.loads(sidecar_path.read_text())
    folder = sidecar_path.parent / "originals"
    folder.mkdir(exist_ok=True)
    part = sidecar_path.stem
    for detail in DETAIL_LEVELS:
        ev = score_events([tuple(n) for n in info["notes"]], info["part"], info["mono"], info["bpm"],
                          info["title"], info["time_sig"], detail, words=info.get("words"),
                          harmony=info.get("harmony"), graces=info.get("graces"),
                          scored=info.get("scored", False), chords=info.get("chords"),
                          time_changes=info.get("time_changes"), sung=info.get("sung"), breaks=info.get("breaks"))
        (folder / f"{part}.{detail}.json").write_text(json.dumps(ev))


def regrid(sidecar_path: Path) -> bool:
    """Work out the tempo, bar 1 and bar changes of an already-transcribed song again, moving
    its notes and words to match, and rewrite its files. Returns whether the grid changed."""
    import viewer
    import rhythm

    info = json.loads(sidecar_path.read_text())
    if info.get("beats"):   # follows a moving tempo
        return False
    audio, stem, old = Path(info["audio"]), Path(info["stem"]), info["audio_offset"]
    probs = mix_chord_probs(audio, stem)
    notes = [(n[0] + old, *n[1:]) for n in info["notes"]]
    bpm, offset = steady_grid(audio, notes, None, probs)
    ts = f"{rhythm.beats_per_bar(chord_roots(probs, offset, bpm))}/4"
    offset = downbeat_offset(probs, offset, bpm, min(n[0] for n in notes), int(ts[0]))
    changes = [list(c) for c in find_meter_changes(probs, offset, bpm, ts)]
    before = (round(info["bpm"], 1), round(old, 2), info["time_sig"], [list(c) for c in info.get("time_changes") or []])
    same = before == (round(bpm, 1), round(offset, 2), ts, changes)
    d = old - offset
    move = lambda x: [max(x[0] + d, 0), max(x[1] + d, 0), *x[2:]]
    info.update(bpm=bpm, audio_offset=offset, time_sig=ts, time_changes=changes,
                notes=[move(n) for n in info["notes"]], words=[move(w) for w in info.get("words") or []])
    if info.get("breaks"):
        info["breaks"] = [move(n) for n in info["breaks"]]
    if info.get("harmony"):
        info["harmony"] = [move(n) for n in info["harmony"]]
    if info.get("graces"):
        info["graces"] = [[round(t + d, 4), p] for t, p in info["graces"]]
    if info.get("sung"):
        _, f0, per = crepe_pitch(voice_track(stem))
        info["sung"] = sung_track(f0, per, offset)
    sidecar_path.write_text(json.dumps(info))
    add_chords(sidecar_path)
    save_originals(sidecar_path)
    score = saved_score(sidecar_path)
    xml = sidecar_path.with_suffix(".musicxml")
    score.write("musicxml", fp=str(xml))
    sidecar_path.with_suffix(".pdf").write_bytes(viewer.render_pdf(xml.read_bytes()))
    return not same


# ---------------------------------------------------------------- main

def steady_grid(audio: Path, notes, bpm=None, probs=None):
    """(bpm, time of bar 1) for music at one tempo throughout."""
    rough_bpm, drum_hits, music_start, beats = analyze_rhythm(audio)
    # Too few drum hits (e.g. a ballad with no drums): fall back to the notes themselves.
    onsets = drum_hits if len(drum_hits) >= 50 else [n[0] for n in notes]
    import librosa
    import rhythm
    import chords as btc
    y, sr = librosa.load(str(audio), sr=22050, mono=True)
    env, fps = rhythm.bass_accents(y, sr)
    asked = bpm
    if not bpm:
        rough_bpm = rhythm.fix_tempo(onsets, rough_bpm, env, fps)
    bpm, offset = fit_grid(onsets, bpm or rough_bpm, search=not bpm)
    if not asked and rhythm.double_time([n[0] for n in notes], bpm, offset):
        bpm, offset = fit_grid(onsets, bpm / 2, search=True)
    changes = rhythm.chord_changes(probs, btc.FRAME_S) if probs is not None else []
    offset = rhythm.beat_phase(offset, bpm, beats, env, fps, changes)
    # Bar 1 starts on the grid beat nearest to where the music starts. (Assumes the song
    # opens on a downbeat - true for most songs, not for ones that open with a pickup.)
    beat = 60.0 / bpm
    return bpm, offset + round((music_start - offset) / beat) * beat


def process(source: str, part="vocals", bpm=None, time_sig=None, poly=False, harmony=False) -> Path:
    """Full pipeline. Returns the MusicXML path (a PDF at concert pitch is written next to it)."""
    audio = fetch_audio(source, ROOT / "output" / "_downloads")
    out_dir = ROOT / "output" / audio.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    mono = part in MONOPHONIC and not poly

    tempo_beats, words = None, []
    if part == "melody":
        stem = whole_recording(audio, out_dir)
        find_tuning(audio, stem)
        (notes, tempo_beats), scored = transcribe_melody(stem, bpm), False
    else:
        stem = separate(audio, part, out_dir)
        find_tuning(audio, stem)
        words = song_words(stem, audio) if part == "vocals" else []
        notes, scored = transcribe(stem, part, mono, words)
    if not notes:
        raise PipelineError(f"No notes detected in the {part} part.")
    notes_to_midi(notes, out_dir / f"{part}.mid")

    import rhythm
    try:
        probs = mix_chord_probs(audio, stem)
    except Exception as e:
        log(f"Couldn't estimate the chords ({type(e).__name__}: {e})")
        probs = None
    if tempo_beats is not None:
        import numpy as np
        bpm = 60.0 / float(np.median(np.diff(tempo_beats)))
        to_score, to_audio, _ = warp_to_beats(tempo_beats, bpm)
        notes = [(to_score(s), to_score(e), *rest) for s, e, *rest in notes]
        offset = round(notes[0][0] * bpm / 60) * 60 / bpm
    else:
        bpm, offset = steady_grid(audio, notes, bpm, probs)
    time_changes, auto = [], time_sig is None
    time_sig = time_sig or "4/4"
    try:
        if probs is None:
            raise ValueError("no chords")
        if tempo_beats is not None:
            probs = warp_to_beats(tempo_beats, bpm, probs)[2]
        if auto and rhythm.beats_per_bar(chord_roots(probs, offset, bpm)) == 3:
            log("The chords change every 3 beats: writing it in 3/4")
            time_sig = "3/4"
        offset = downbeat_offset(probs, offset, bpm, min(n[0] for n in notes), int(time_sig.split("/")[0]))
        if tempo_beats is None:   # where the tempo moves, a dropped beat is more likely a tracking slip
            time_changes = find_meter_changes(probs, offset, bpm, time_sig)
    except Exception as e:   # the music-start guess above stands, in one time signature
        log(f"Couldn't find the downbeat from the chords ({type(e).__name__}: {e})")
    raw_notes = notes   # still in audio time, for lining the lyrics up with them
    notes = [(max(s - offset, 0), max(e - offset, 0), *rest) for s, e, *rest in notes]

    # Where the tempo moves: the audio time of every beat from bar 1.
    beat_times = None
    if tempo_beats is not None:
        n_beats = int(max(n[1] for n in notes) * bpm / 60) + 8
        beat_times = [round(to_audio(offset + b * 60 / bpm), 3) for b in range(n_beats)]
        offset = beat_times[0]

    # Raw notes + audio sync info, so the viewer can rebuild the score at any detail level
    # and play the original audio in time with it.
    info = {
        "part": part, "mono": mono, "bpm": bpm, "time_sig": time_sig, "title": audio.stem,
        "audio_offset": offset,   # seconds into the audio where bar 1 starts
        "time_changes": time_changes,   # [[q, "2/4"], ...]: bars that add or drop beats
        **({"beats": beat_times} if beat_times else {}),
        "scored": scored,         # note strengths are confidences (see note_confidence)
        "audio": str(audio), "stem": str(stem), "backing": str(stem.with_name(f"no_{part}.wav")),
        "notes": [[float(n[0]), float(n[1]), int(n[2]), float(n[3]), bool(n[4])] for n in notes],
        "words": [[max(s - offset, 0), max(e - offset, 0), text]
                  for s, e, text in align_words(raw_notes, words, split=False)[1]] if words else [],
    }
    if part == "vocals" and scored:
        _, f0, per = crepe_pitch(voice_track(stem))
        info["sung"] = sung_track(f0, per, offset)
    (out_dir / f"{part}.json").write_text(json.dumps(info))
    try:
        add_chords(out_dir / f"{part}.json")
    except Exception as e:   # chords are a bonus: never lose the transcription over them
        log(f"Couldn't estimate the chords ({type(e).__name__}: {e})")
    if part == "vocals" and mono:
        try:
            split, moved = settle_repeats(out_dir / f"{part}.json")
            if split or moved:
                log(f"Compared the song's repeats: split {split} notes, corrected {moved}")
        except Exception as e:   # a bonus too
            log(f"Couldn't compare the song's repeats ({type(e).__name__}: {e})")
        log(f"Found {add_graces(out_dir / f'{part}.json')} scoops to write as grace notes")
    if part == "vocals" and mono:
        try:
            add_breaks(out_dir / f"{part}.json")
        except Exception as e:   # a bonus too
            log(f"Couldn't write the instrumental sections ({type(e).__name__}: {e})")
    if harmony and part == "vocals" and mono:
        add_harmony(out_dir / f"{part}.json")
    else:
        save_originals(out_dir / f"{part}.json")

    log("Building score")
    score = saved_score(out_dir / f"{part}.json")
    k = score.recurse().getElementsByClass("KeySignature").first()
    log(f"Tempo {bpm:.0f} BPM, key signature: {viewer.key_name(k.sharps) if k else '?'}")
    xml = out_dir / f"{part}.musicxml"
    score.write("musicxml", fp=str(xml))
    log("Rendering PDF")
    (out_dir / f"{part}.pdf").write_bytes(viewer.render_pdf(xml.read_bytes()))
    log("Done")
    return xml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="audio/video file, or a link (YouTube, SoundCloud, Spotify, ...)")
    ap.add_argument("-p", "--part", choices=PARTS, default="vocals", help="which part to transcribe (default: vocals); "
                    "melody: the main tune of music without vocals")
    ap.add_argument("--bpm", type=float, help="tempo override (auto-detected if omitted)")
    ap.add_argument("--time", help="time signature (default: 3/4 or 4/4, whichever the chords fit)")
    ap.add_argument("--poly", action="store_true", help="allow chords even for vocals/bass")
    ap.add_argument("--harmony", action="store_true",
                    help="vocals: also transcribe the backing vocals' harmony (shown as a second voice)")
    ap.add_argument("--audio-only", action="store_true", help="just download/extract the audio and stop")
    ap.add_argument("--split", type=int, choices=[4, 6],
                    help="don't transcribe: split the song into 4 or 6 parts (WAVs, mix them in the viewer)")
    ap.add_argument("--vocal-layers", action="store_true", help="with --split: also split vocals into lead and backing")
    ap.add_argument("--no-open", action="store_true", help="don't open the viewer when done")
    args = ap.parse_args()

    try:
        if args.audio_only:
            print(f"\nAudio saved to {fetch_audio(args.source, ROOT / 'output' / '_downloads')}")
            return
        if args.split:
            audio = split_song(args.source, "htdemucs_6s" if args.split == 6 else "htdemucs", args.vocal_layers)
            model = "htdemucs_6s" if args.split == 6 else "htdemucs"
            print(f"\nParts saved in {split_dir(audio, model)}")
            return
        xml = process(args.source, args.part, args.bpm, args.time, args.poly, args.harmony)
    except PipelineError as e:
        sys.exit(str(e))
    print(f"\nDone. Files in {xml.parent}")
    if not args.no_open:
        viewer.serve(xml)


if __name__ == "__main__":
    main()
