"""Take what leaked from the other instruments back out of a separated track.

Separation is never perfect: some of the band stays in the vocals, and gets written down as notes.
The band is known too (the other half of the separation), so how much of it leaks at each
frequency can be read off the moments where the voice isn't covering it, and taken out."""
import numpy as np

FFT, HOP = 2048, 512


def leak_gain(V, B, share=0.15):
    """Per frequency: how loud the band is in the vocal track, against the band's own track. Read
    from the quietest `share` of the moments the band is playing there: a voice only adds."""
    loud = B > np.percentile(B, 60, axis=1, keepdims=True)
    gain = np.array([np.quantile(v[on] / b[on], share) if on.sum() > 20 else 0.0
                     for v, b, on in zip(V, np.maximum(B, 1e-9), loud)])
    return np.convolve(np.pad(gain, 4, mode="edge"), np.ones(9) / 9, "valid")


def remove_leak(voice, band, strength=2.0, floor=0.05):
    """`voice` without the part of `band` that leaked into it (mono arrays, same rate)."""
    import librosa

    n = min(len(voice), len(band))
    V, B = (librosa.stft(x[:n], n_fft=FFT, hop_length=HOP) for x in (voice, band))
    v, b = np.abs(V), np.abs(B)
    leak = strength * leak_gain(v, b)[:, None] * b
    keep = np.sqrt(np.maximum(1 - (leak / np.maximum(v, 1e-9)) ** 2, floor ** 2))
    out = librosa.istft(V * keep, hop_length=HOP, length=n)
    return np.r_[out, voice[n:]].astype(np.float32)


def leak_level(voice, band, sr):
    """How far the leaked band is below the voice, in dB (about 100-6000 Hz)."""
    import librosa

    n = min(len(voice), len(band))
    v, b = (np.abs(librosa.stft(x[:n], n_fft=FFT, hop_length=HOP)) for x in (voice, band))
    use = slice(int(100 * FFT / sr), int(6000 * FFT / sr))
    leaked = leak_gain(v, b)[use, None] * b[use]
    return float(10 * np.log10((v[use] ** 2).sum() / max((leaked ** 2).sum(), 1e-12)))
