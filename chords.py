"""Chord recognition: estimated chord symbols from a song's audio.

Uses the Bi-directional Transformer for Chord recognition (BTC, Park et al., ISMIR 2019), its
"large vocabulary" model: 12 roots x 14 qualities (triads, 6ths, 7ths, m7b5, dim7, sus) plus
no-chord. Only the inference parts of https://github.com/jayg996/BTC-ISMIR19 are rewritten
here (MIT licence, notice below), and its weights are loaded with torch's weights_only loader,
which can't run code, after checking the file's SHA-256 against the audited copy.

    MIT License - Copyright (c) 2019 Jonggwon Park
    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
    to whom the Software is furnished to do so, subject to the following conditions: The above
    copyright notice and this permission notice shall be included in all copies or substantial
    portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
"""
import hashlib
import math
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
MODEL = ROOT / "models" / "btc_model_large_voca.pt"
MODEL_URL = ("https://github.com/jayg996/BTC-ISMIR19/raw/"
             "2682317be668032e6e4b269ded36adaa2ad57df0/test/btc_model_large_voca.pt")
MODEL_SHA256 = "1673d23f8f9a55ae7f9e8b80a51da616debb22675b8d8b67ea6ce0ef37b0ab51"

# The model's labels: index = root * 14 + quality; 168 = unknown chord, 169 = no chord.
QUALITIES = ["min", "maj", "dim", "aug", "min6", "maj6", "min7", "minmaj7", "maj7", "7",
             "dim7", "hdim7", "sus2", "sus4"]
N_LABELS = 170
NO_CHORD = 169

SR, HOP, BINS, BPO = 22050, 2048, 144, 24   # the features the model was trained on
STEPS = 108                                  # frames the model looks at in one go
PIECE_S = 10                                 # audio is analysed in pieces this long, STEPS frames each
FRAME_S = PIECE_S / STEPS                    # so not quite HOP / SR: that drifts late by 0.3%


def label(i: int):
    """Model label -> (root pitch class, quality), or None for no chord / unknown."""
    return None if i >= 168 else (i // 14, QUALITIES[i % 14])


def _weights():
    """The model file (downloaded once, from a pinned commit, and checked against its hash)."""
    if not MODEL.exists():
        MODEL.parent.mkdir(exist_ok=True)
        tmp = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(MODEL)
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f"{MODEL} doesn't match the audited chord model (sha256 {digest}); "
                           "delete it to download it again")
    import numpy as np
    import torch
    # The checkpoint holds tensors, an OrderedDict and two numpy floats (the input mean and
    # std); allow exactly those, nothing else can be unpickled.
    from numpy._core.multiarray import scalar
    safe = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(safe):
        return torch.load(MODEL, map_location="cpu", weights_only=True)


def _model():
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    hidden, heads = 128, 4

    class LayerNorm(nn.Module):
        def __init__(self, n, eps=1e-6):
            super().__init__()
            self.gamma, self.beta, self.eps = nn.Parameter(torch.ones(n)), nn.Parameter(torch.zeros(n)), eps

        def forward(self, x):
            return self.gamma * (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + self.eps) + self.beta

    class Attention(nn.Module):
        def __init__(self, mask):
            super().__init__()
            self.query_linear = nn.Linear(hidden, hidden, bias=False)
            self.key_linear = nn.Linear(hidden, hidden, bias=False)
            self.value_linear = nn.Linear(hidden, hidden, bias=False)
            self.output_linear = nn.Linear(hidden, hidden, bias=False)
            self.mask, self.scale = mask, (hidden // heads) ** -0.5

        def forward(self, x):
            split = lambda t: t.view(t.shape[0], t.shape[1], heads, -1).permute(0, 2, 1, 3)
            q, k, v = split(self.query_linear(x)) * self.scale, split(self.key_linear(x)), split(self.value_linear(x))
            logits = q @ k.permute(0, 1, 3, 2) + self.mask[:, :, :x.shape[1], :x.shape[1]]
            c = (F.softmax(logits, -1) @ v).permute(0, 2, 1, 3).contiguous()
            return self.output_linear(c.view(c.shape[0], c.shape[1], hidden))

    class Conv(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad, self.conv = nn.ConstantPad1d((1, 1), 0), nn.Conv1d(hidden, hidden, 3)

        def forward(self, x):
            return self.conv(self.pad(x.permute(0, 2, 1))).permute(0, 2, 1)

    class FeedForward(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Conv(), Conv()])

        def forward(self, x):
            for layer in self.layers:   # (the original applies the ReLU after both)
                x = F.relu(layer(x))
            return x

    class Block(nn.Module):
        def __init__(self, mask):
            super().__init__()
            self.multi_head_attention = Attention(mask)
            self.positionwise_convolution = FeedForward()
            self.layer_norm_mha, self.layer_norm_ffn = LayerNorm(hidden), LayerNorm(hidden)

        def forward(self, x):
            x = x + self.multi_head_attention(self.layer_norm_mha(x))
            return x + self.positionwise_convolution(self.layer_norm_ffn(x))

    future = torch.from_numpy(np.triu(np.full([STEPS, STEPS], -np.inf), 1)).float()[None, None]

    class BiLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_block = Block(future)                                  # sees the past
            self.backward_attn_block = Block(future.transpose(2, 3))         # sees the future
            self.linear = nn.Linear(hidden * 2, hidden)

        def forward(self, x):
            return self.linear(torch.cat((self.attn_block(x), self.backward_attn_block(x)), dim=2))

    def timing_signal(length, channels):
        inv = np.exp(np.arange(channels // 2) * -(math.log(1e4) / (channels // 2 - 1)))
        t = np.arange(length)[:, None] * inv[None]
        return torch.from_numpy(np.concatenate([np.sin(t), np.cos(t)], axis=1)[None]).float()

    class Layers(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_proj = nn.Linear(BINS, hidden, bias=False)
            self.self_attn_layers = nn.Sequential(*[BiLayer() for _ in range(8)])
            self.layer_norm = LayerNorm(hidden)
            self.timing = timing_signal(STEPS, hidden)

        def forward(self, x):
            x = self.embedding_proj(x) + self.timing[:, :x.shape[1]]
            return self.layer_norm(self.self_attn_layers(x))

    class Output(nn.Module):
        def __init__(self):
            super().__init__()
            self.output_projection = nn.Linear(hidden, N_LABELS)
            # Unused at inference, but part of the checkpoint.
            self.lstm = nn.LSTM(hidden, hidden // 2, batch_first=True, bidirectional=True)

    class BTC(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn_layers, self.output_layer = Layers(), Output()

        def forward(self, x):
            return F.softmax(self.output_layer.output_projection(self.self_attn_layers(x)), -1)

    return BTC()


def chord_probs(audio_path):
    """Per-frame chord probabilities for an audio file: an array (frames, 170), one frame per
    FRAME_S seconds."""
    import librosa
    import numpy as np
    import torch

    ckpt = _weights()
    model = _model()
    model.load_state_dict(ckpt["model"])
    model.eval()
    wav, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    # CQT in 10 s pieces, as the model was trained (keeps the frame positions identical).
    piece = SR * PIECE_S
    feats = [librosa.cqt(wav[i:i + piece], sr=SR, n_bins=BINS, bins_per_octave=BPO, hop_length=HOP)
             for i in range(0, max(len(wav), 1), piece) if len(wav[i:i + piece]) > HOP]
    feat = np.log(np.abs(np.concatenate(feats, axis=1)) + 1e-6).T
    feat = (feat - float(ckpt["mean"])) / float(ckpt["std"])
    n = len(feat)
    feat = np.pad(feat, ((0, -n % STEPS), (0, 0)))
    with torch.no_grad():
        x = torch.tensor(feat, dtype=torch.float32).view(-1, STEPS, BINS)
        probs = model(x).reshape(-1, N_LABELS).numpy()
    return probs[:n]
