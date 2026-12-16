#!/usr/bin/env python3
"""Headless DSP, Audio I/O, Recording, and Matplotlib Figure Engine for Marimo Slides.

Companion engine for:
  Y. Wang, A. Narayanan, and D. Wang, "On Training Targets for Supervised
  Speech Separation," IEEE/ACM TASLP, vol. 22, no. 12, pp. 1849-1858, 2014.

Provides the exact 7-slide (7-tab) signal processing, audio device routing
(with ZoomAudioDevice mirroring), Tab 0 microphone recording + browser mic
decoding, Blind A/B Quiz, Tab 4 low-latency full-duplex overlap-add streaming,
and Matplotlib figure rendering from @486174a5-8ef5-40f8-9973-55ceece31324.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = Path(tempfile.gettempdir()) / "sam_mplconfig"
    try:
        _mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_mpl_dir)
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 120,
    }
)
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
import numpy as np
try:
    import sounddevice as sd
except Exception:
    sd = None
try:
    import soundfile as sf
except Exception:
    sf = None


EPS = float(np.finfo(np.float64).eps)

REC_TARGET_NAME = "★ Rec: Target Speech"
REC_NOISE_NAME = "★ Rec: Room Noise"
REC_EXTRA_NAME = "★ Rec: Extra Sample"

RECORDING_SLOTS: Dict[str, Tuple[str, str]] = {
    "target": (REC_TARGET_NAME, "target_speech.wav"),
    "noise": (REC_NOISE_NAME, "room_noise.wav"),
    "extra": (REC_EXTRA_NAME, "extra_sample.wav"),
}

LIVE_MIC_LATENCY_PRESETS: List[Tuple[str, int, int, int]] = [
    ("~15 ms (12 ms win / 3 ms hop)", 192, 48, 256),
    ("~20 ms (16 ms win / 4 ms hop)", 256, 64, 512),
    ("~25 ms (20 ms win / 5 ms hop, Paper)", 320, 80, 512),
    ("~40 ms (32 ms win / 8 ms hop)", 512, 128, 1024),
]
DEFAULT_MIC_LATENCY_INDEX = 1

_PARULA_RGB = [
    (0.2422, 0.1504, 0.6603),
    (0.2504, 0.1650, 0.7076),
    (0.2578, 0.1818, 0.7511),
    (0.2647, 0.1978, 0.7952),
    (0.2706, 0.2147, 0.8364),
    (0.2751, 0.2342, 0.8710),
    (0.2783, 0.2559, 0.8991),
    (0.2803, 0.2782, 0.9221),
    (0.2813, 0.3006, 0.9414),
    (0.2810, 0.3228, 0.9579),
    (0.2795, 0.3447, 0.9717),
    (0.2760, 0.3667, 0.9829),
    (0.2699, 0.3892, 0.9906),
    (0.2602, 0.4123, 0.9952),
    (0.2440, 0.4358, 0.9988),
    (0.2206, 0.4603, 0.9973),
    (0.1963, 0.4847, 0.9892),
    (0.1834, 0.5074, 0.9798),
    (0.1786, 0.5289, 0.9682),
    (0.1764, 0.5499, 0.9520),
    (0.1687, 0.5703, 0.9359),
    (0.1540, 0.5902, 0.9218),
    (0.1460, 0.6091, 0.9079),
    (0.1380, 0.6276, 0.8973),
    (0.1248, 0.6459, 0.8883),
    (0.1113, 0.6635, 0.8763),
    (0.0952, 0.6798, 0.8598),
    (0.0689, 0.6948, 0.8394),
    (0.0297, 0.7082, 0.8163),
    (0.0036, 0.7203, 0.7917),
    (0.0249, 0.7311, 0.7660),
    (0.0686, 0.7408, 0.7393),
    (0.1130, 0.7495, 0.7115),
    (0.1570, 0.7574, 0.6826),
    (0.2007, 0.7644, 0.6528),
    (0.2446, 0.7707, 0.6223),
    (0.2896, 0.7764, 0.5912),
    (0.3365, 0.7813, 0.5597),
    (0.3863, 0.7855, 0.5280),
    (0.4394, 0.7888, 0.4961),
    (0.4956, 0.7911, 0.4641),
    (0.5540, 0.7924, 0.4322),
    (0.6134, 0.7925, 0.4004),
    (0.6728, 0.7915, 0.3690),
    (0.7311, 0.7892, 0.3382),
    (0.7875, 0.7857, 0.3082),
    (0.8414, 0.7810, 0.2793),
    (0.8923, 0.7753, 0.2516),
    (0.9396, 0.7689, 0.2255),
    (0.9778, 0.7645, 0.2018),
    (0.9974, 0.7685, 0.1818),
    (0.9985, 0.7834, 0.1665),
    (0.9912, 0.8035, 0.1553),
    (0.9793, 0.8256, 0.1476),
    (0.9668, 0.8484, 0.1424),
    (0.9565, 0.8712, 0.1387),
    (0.9499, 0.8938, 0.1355),
    (0.9479, 0.9161, 0.1319),
    (0.9510, 0.9383, 0.1268),
    (0.9597, 0.9602, 0.1190),
    (0.9735, 0.9815, 0.1078),
    (0.9769, 0.9839, 0.0805),
]
PARULA_CMAP = LinearSegmentedColormap.from_list("parula", _PARULA_RGB, N=256)
IBM_BINARY_CMAP = ListedColormap([(0.93, 0.93, 0.93), (0.05, 0.35, 0.75)])
IBM_NOISE_BINARY_CMAP = ListedColormap([(0.93, 0.93, 0.93), (0.85, 0.30, 0.10)])


@dataclass
class AudioDevice:
    """PortAudio device entry."""

    id: int
    name: str
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_samplerate: float = 16000.0


def resample_audio_1d(sig: np.ndarray, src_fs: float, dst_fs: float) -> np.ndarray:
    """Fast 1D linear resampler between sample rates (e.g. 16000 Hz -> 48000 Hz)."""
    x = np.asarray(sig, dtype=np.float64).ravel()
    if x.size == 0 or abs(float(src_fs) - float(dst_fs)) < 1.0:
        return x
    n_out = max(1, int(round(len(x) * float(dst_fs) / float(src_fs))))
    if len(x) == 1:
        return np.full(n_out, x[0], dtype=np.float64)
    src_pos = np.linspace(0.0, float(len(x) - 1), n_out, dtype=np.float64)
    src_idx = np.arange(len(x), dtype=np.float64)
    return np.interp(src_pos, src_idx, x)


def local_taper_window(length: int, frac: float) -> np.ndarray:
    """Create a plateau window with raised-cosine edge tapers."""
    w = np.ones(length, dtype=np.float64)
    n_taper = max(2, int(round(length * frac)))
    n_taper = min(n_taper, length // 2)
    if n_taper >= 2:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_taper) / (n_taper - 1))
        w[:n_taper] = ramp
        w[-n_taper:] = ramp[::-1]
    return w


def preprocess_recorded_clip(
    raw: np.ndarray, fs: int, auto_trim: bool = True, is_noise: bool = False
) -> Optional[np.ndarray]:
    """DC-remove, optionally trim leading/trailing silence, taper edges, and peak-normalize."""
    x = np.asarray(raw, dtype=np.float64).ravel()
    if x.size == 0:
        return None
    x = x - float(np.mean(x))
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return None

    if auto_trim:
        thr = max(0.005 * peak, 1e-4) if is_noise else max(0.03 * peak, 0.005)
        pad = int((0.05 if is_noise else 0.08) * fs)
        active = np.flatnonzero(np.abs(x) >= thr)
        if active.size == 0:
            return None
        start = max(0, int(active[0]) - pad)
        end = min(len(x), int(active[-1]) + 1 + pad)
        if not is_noise:
            min_len = min(len(x), int(0.5 * fs))
            if end - start < min_len:
                pk_idx = int(np.argmax(np.abs(x)))
                start = max(0, min(len(x) - min_len, pk_idx - min_len // 2))
                end = min(len(x), start + min_len)
        x = x[start:end]

    fade_len = min(int(round(0.01 * fs)), len(x) // 4)
    if fade_len >= 2:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_len) / float(fade_len - 1))
        x = x.copy()
        x[:fade_len] *= ramp
        x[-fade_len:] *= ramp[::-1]

    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return None
    return 0.85 * x / (peak + EPS)


def compute_gain_db_for_target_snr(
    target: np.ndarray, noise: np.ndarray, desired_snr_db: float
) -> float:
    """Compute noise gain (dB) so target + gain*noise achieves desired_snr_db."""
    t_arr = np.asarray(target, dtype=np.float64).ravel()
    n_arr = np.asarray(noise, dtype=np.float64).ravel()
    n_len = min(len(t_arr), len(n_arr))
    if n_len == 0:
        return 0.0
    rms_s = float(np.sqrt(np.mean(t_arr[:n_len] ** 2)))
    rms_n = float(np.sqrt(np.mean(n_arr[:n_len] ** 2)))
    gain_db = 20.0 * np.log10(max(rms_s, EPS) / max(rms_n, EPS)) - float(desired_snr_db)
    return float(min(18.0, max(-18.0, gain_db)))


def local_synth_speech(dur_sec: float, fs: int) -> np.ndarray:
    """Synthesize voiced-like harmonic speech fallback signal."""
    n_samples = max(1, int(np.floor((dur_sec - 1.0 / fs) * fs + 1e-12)) + 1)
    t_s = np.arange(n_samples, dtype=np.float64) / fs
    f0 = 130.0 + 35.0 * np.sin(2.0 * np.pi * 0.6 * t_s)
    ph = 2.0 * np.pi * np.cumsum(f0) / fs
    x = (
        0.7 * np.sin(ph)
        + 0.4 * np.sin(2.0 * ph)
        + 0.25 * np.sin(3.0 * ph)
        + 0.15 * np.sin(4.0 * ph)
    ) * (0.2 + 0.8 * (np.sin(2.0 * np.pi * 1.2 * t_s) ** 6))
    return 0.85 * x / (np.max(np.abs(x)) + EPS)


def local_synth_ssn(dur_sec: float, fs: int, seed: int = 7) -> np.ndarray:
    """Synthesize stationary Speech-Shaped Noise (LTASS spectral envelope, zero breaks)."""
    n_samples = max(1024, int(round(dur_sec * fs)))
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(fs))
    hp = (freqs / np.maximum(freqs, 1.0)) * (
        1.0 / np.sqrt(1.0 + (85.0 / np.maximum(freqs, 1.0)) ** 4)
    )
    lp = 1.0 / np.sqrt(1.0 + (freqs / 420.0) ** 2.2)
    formant_bump = 1.0 + 0.45 * np.exp(-0.5 * ((freqs - 500.0) / 280.0) ** 2)
    shaped = np.fft.irfft(spec * hp * lp * formant_bump, n=n_samples)
    shaped = shaped - float(np.mean(shaped))
    return 0.85 * shaped / (float(np.max(np.abs(shaped))) + EPS)


def build_seamless_loop_noise(raw_noise: np.ndarray, fs: int) -> np.ndarray:
    """Build a zero-mean, unit-RMS noise buffer with an equal-power circular crossfade."""
    x = np.asarray(raw_noise, dtype=np.float64).ravel()
    if x.size == 0:
        x = local_synth_ssn(4.0, fs)

    edge_trim = int(round(0.015 * fs))
    if len(x) > max(8 * edge_trim, int(0.5 * fs)):
        x = x[edge_trim:-edge_trim].copy()
    else:
        x = x.copy()

    xfade_len = min(int(round(0.12 * fs)), len(x) // 4)
    if xfade_len >= 16 and len(x) > 3 * xfade_len:
        theta = (0.5 * np.pi) * np.arange(xfade_len, dtype=np.float64) / float(xfade_len)
        tail = x[-xfade_len:]
        head = x[:xfade_len]
        blended = np.cos(theta) * tail + np.sin(theta) * head
        x = np.concatenate([blended, x[xfade_len:-xfade_len]])

    x = x - float(np.mean(x))
    rms = max(float(np.sqrt(np.mean(x ** 2))), EPS)
    x = x / rms
    x = x - float(np.mean(x))
    rms = max(float(np.sqrt(np.mean(x ** 2))), EPS)
    return x / rms


def local_read_mono(file_path: Path, fs: int) -> np.ndarray:
    """Read an audio file as normalized mono float64 at target sample rate."""
    try:
        x, source_fs = sf.read(str(file_path), dtype="float64", always_2d=False)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "/usr/bin/afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEF32",
                    str(file_path),
                    str(tmp_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            x, source_fs = sf.read(str(tmp_wav), dtype="float64", always_2d=False)
        finally:
            tmp_wav.unlink(missing_ok=True)

    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    x = x.ravel()

    if len(x) == 0:
        return local_synth_speech(1.10, fs)

    if source_fs != fs:
        old_time = np.arange(len(x), dtype=np.float64) / float(source_fs)
        max_time = (len(x) - 1) / float(source_fs)
        new_count = max(1, int(np.floor(max_time * fs + 1e-12)) + 1)
        new_time = np.arange(new_count, dtype=np.float64) / float(fs)
        x = np.interp(new_time, old_time, x, left=0.0, right=0.0)

    return 0.85 * x / (np.max(np.abs(x)) + EPS)


def decode_audio_bytes_mono(raw_bytes: bytes, fs: int) -> Optional[np.ndarray]:
    """Decode WAV/WebM/OGG audio bytes (e.g. from mo.ui.microphone) into 16 kHz mono float64."""
    if not raw_bytes:
        return None
    try:
        x, source_fs = sf.read(io.BytesIO(raw_bytes), dtype="float64", always_2d=False)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        x = x.ravel()
        if x.size == 0:
            return None
        if abs(float(source_fs) - float(fs)) >= 1.0:
            x = resample_audio_1d(x, float(source_fs), float(fs))
        return x
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp_in:
            in_path = Path(tmp_in.name)
            tmp_in.write(raw_bytes)
        try:
            return local_read_mono(in_path, fs)
        except Exception:
            return None
        finally:
            in_path.unlink(missing_ok=True)


def local_stft(
    x: np.ndarray, fs: int, win: np.ndarray, hop: int, nfft: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute one-sided STFT matching MATLAB localStft."""
    x = np.asarray(x, dtype=np.float64).ravel()
    w_len = len(win)
    if len(x) < w_len:
        x = np.pad(x, (0, w_len - len(x)))
    n_frames = 1 + (len(x) - w_len) // hop
    idx = np.arange(w_len)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx] * win[None, :]
    Z = np.fft.rfft(frames, n=nfft, axis=1).T
    t_frames = (np.arange(n_frames) * hop + (w_len - 1) / 2.0) / float(fs)
    f_hz = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    return Z, t_frames, f_hz


def local_stft_centered(
    x: np.ndarray, fs: int, win: np.ndarray, hop: int, nfft: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-padded window-centered STFT matching MATLAB localStftCentered."""
    x = np.asarray(x, dtype=np.float64).ravel()
    L = len(x)
    w_len = len(win)
    half_w = w_len // 2

    x_pad = np.concatenate([np.zeros(half_w), x, np.zeros(w_len - half_w)])
    n_frames = max(2, 1 + (L - 1) // hop)
    center_samples = np.minimum(L - 1, np.arange(n_frames) * hop)

    idx = center_samples[:, None] + np.arange(w_len)[None, :]
    frames = x_pad[idx] * win[None, :]
    Z = np.fft.rfft(frames, n=nfft, axis=1).T
    t_frames = center_samples.astype(np.float64) / float(fs)
    f_hz = np.fft.rfftfreq(nfft, d=1.0 / float(fs))
    return Z, t_frames, f_hz


def local_istft(
    Z: np.ndarray, win: np.ndarray, hop: int, nfft: int, n_samples: int
) -> np.ndarray:
    """Weighted overlap-add synthesis matching MATLAB localIstft."""
    n_frames = Z.shape[1]
    w_len = len(win)
    out_len = (n_frames - 1) * hop + w_len
    x = np.zeros(out_len, dtype=np.float64)
    weight = np.zeros(out_len, dtype=np.float64)

    frames = np.fft.irfft(Z, n=nfft, axis=0)[:w_len, :] * win[:, None]
    win_sq = win ** 2
    for ii in range(n_frames):
        start = ii * hop
        x[start : start + w_len] += frames[:, ii]
        weight[start : start + w_len] += win_sq

    x = x / np.maximum(weight, 1e-2)
    if len(x) >= n_samples:
        return x[:n_samples]
    return np.pad(x, (0, n_samples - len(x)))


def local_compute_mask(
    target_pow: np.ndarray,
    noise_pow: np.ndarray,
    mask_method: str,
    threshold_db: float,
    beta: float,
) -> np.ndarray:
    """Compute Ideal Binary Mask (IBM) or Ideal Ratio Mask (IRM)."""
    if "IRM" in mask_method:
        return np.power(target_pow / (target_pow + noise_pow + EPS), beta)
    local_snr_db = 10.0 * np.log10((target_pow + EPS) / (noise_pow + EPS))
    return (local_snr_db >= threshold_db).astype(np.float64)


def query_audio_devices() -> Tuple[List[AudioDevice], List[AudioDevice]]:
    """Query available PortAudio input and output devices via sounddevice."""
    if sd is None:
        return [], []
    in_devices: List[AudioDevice] = []
    out_devices: List[AudioDevice] = []
    try:
        devs = sd.query_devices()
        for idx, dev in enumerate(devs):
            name = str(dev.get("name", f"Device {idx}"))
            max_in = int(dev.get("max_input_channels", 0))
            max_out = int(dev.get("max_output_channels", 0))
            def_sr = float(dev.get("default_samplerate", 16000.0) or 16000.0)
            if max_in > 0:
                in_devices.append(
                    AudioDevice(
                        id=idx,
                        name=name,
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=def_sr,
                    )
                )
            if max_out > 0:
                out_devices.append(
                    AudioDevice(
                        id=idx,
                        name=name,
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=def_sr,
                    )
                )
    except Exception:
        pass
    return in_devices, out_devices


def local_resolve_startup_device(
    devs: Sequence[AudioDevice],
    cli_target: Optional[str],
    saved_name: Optional[str],
    saved_id: Optional[int],
    fallback_patterns: Sequence[str],
) -> Tuple[int, str]:
    """Resolve startup audio device matching CLI arg, saved choice, or patterns."""
    if not devs:
        return -1, "Default"

    match: Optional[AudioDevice] = None

    if cli_target is not None and str(cli_target).strip() != "":
        target_str = str(cli_target).strip()
        try:
            target_id = int(target_str)
            match = next((d for d in devs if d.id == target_id), None)
        except ValueError:
            pat = target_str.lower()
            match = next((d for d in devs if pat in d.name.lower()), None)

    if match is None and saved_name:
        match = next((d for d in devs if d.name.lower() == saved_name.lower()), None)

    if match is None and saved_id is not None:
        match = next((d for d in devs if d.id == saved_id), None)

    if match is None and fallback_patterns:
        for pat in fallback_patterns:
            pat_l = pat.lower()
            match = next((d for d in devs if pat_l in d.name.lower()), None)
            if match is not None:
                break

    if match is None:
        match = devs[0]

    return match.id, match.name


def find_existing_asset(relative_path: str, search_roots: Sequence[Path]) -> Optional[Path]:
    """Search candidate roots for an existing file."""
    for root in search_roots:
        candidate = root / relative_path
        if candidate.is_file():
            return candidate
    return None


def find_timit_wavs(search_roots: Sequence[Path], limit: int = 3) -> List[Path]:
    """Search candidate roots for TIMIT/*.wav files."""
    for root in search_roots:
        timit_dir = root / "TIMIT"
        if timit_dir.is_dir():
            wavs = sorted(timit_dir.rglob("*.wav"))
            if wavs:
                return wavs[:limit]
    return []


def _style_highlight(ax, active: bool, color: str = "#E67E00", lw: float = 3.0) -> None:
    """Highlight an Axes frame when its corresponding audio is playing."""
    if not active:
        return
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)


class SpeechSeparationEngine:
    """State, DSP, Audio I/O, and Matplotlib Figure Engine for the 7 Marimo Slides."""

    def __init__(
        self,
        cli_out_device: Optional[str] = None,
        cli_in_device: Optional[str] = None,
        enable_audio: bool = True,
        embedded_assets: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.enable_audio = enable_audio
        self.fs = 16000
        self._afplay_proc: Optional[subprocess.Popen] = None
        self._zoom_play_stream: Optional[sd.OutputStream] = None
        self._zoom_play_buf = np.zeros((0, 2), dtype=np.float32)
        self._zoom_play_pos = 0
        self._temp_audio_files: List[Path] = []

        # Highlight state: (slide_tag, panel_tag, expires_monotonic)
        self._highlight_state: Optional[Tuple[str, str, float]] = None

        # Blind A/B Quiz state
        self._quiz_rng = np.random.default_rng()
        self._quiz_order: Tuple[str, str] = ("IBM", "IRM")
        self._quiz_revealed = False
        self.quiz_status_text = (
            "Blind A/B ready: play Mystery A & B on this mixture, vote, then click Reveal!"
        )
        self._last_snr_ibm = 0.0
        self._last_snr_irm = 0.0
        self.last_rev_spec_max_diff = 0.0

        # Tab 0 recording state
        script_dir = Path(__file__).resolve().parent
        self.recordings_dir = script_dir / "recordings"
        self.fallback_recordings_dir = script_dir.parent / "speech_separation_py" / "recordings"
        self.recorded_slots: Dict[str, Optional[np.ndarray]] = {
            "target": None,
            "noise": None,
            "extra": None,
        }
        self.rec_status_text = "Record target + room noise here (shared across Slides 0–3b)."

        # Audio devices
        if self.enable_audio and sd is not None:
            self.in_devices, self.out_devices = query_audio_devices()
            self.sel_out, self.sel_out_name = local_resolve_startup_device(
                self.out_devices,
                cli_out_device,
                None,
                None,
                ["WF-1000XM5", "AirPods", "Headphone"],
            )
            self.sel_in, self.sel_in_name = local_resolve_startup_device(
                self.in_devices,
                cli_in_device,
                None,
                None,
                ["MacBook Pro Microphone"],
            )
            self.zoom_share_enabled = self._find_zoom_output_device() is not None
        else:
            self.in_devices, self.out_devices = [], []
            self.sel_out, self.sel_out_name = -1, "Default"
            self.sel_in, self.sel_in_name = -1, "Default"
            self.zoom_share_enabled = False

        # Locate & load shared speech + noise resources
        search_roots = [
            script_dir,
            script_dir.parent,
            script_dir.parent / "speech_separation_py",
        ]
        self._load_shared_resources(search_roots, embedded_assets=embedded_assets)

        # Shared active selection state across Slides 0..3b
        self.sel_target_idx = 0
        self.sel_noise_idx = (
            self.noise_names.index("Babble (NOISEX-92)")
            if "Babble (NOISEX-92)" in self.noise_names
            else 0
        )
        self.shared_gain_db = 0.0
        self.ibm_lc_db = 0.0
        self.irm_beta = 0.50

        # Slide 1a & 1b state
        self.ft_active_mask: List[bool] = [True, True, True, False, False]
        self.probe_freq_hz: float = 450.0
        self.shift_times_sec: List[float] = [0.05, 0.65, 1.25, 0.15, 0.15]
        self.reverse_1b: bool = False

        # Slide 2 (STFT) state
        self.stft_active_mask: List[bool] = [False, False, False, True, False]
        self.stft_use_shifted: bool = False
        self.stft_win_ms: float = 32.0
        self.stft_tau_sec: float = 0.45

        # Slide 4 live microphone state
        self._mic_stream: Optional[object] = None
        self._mic_out_stream: Optional[sd.OutputStream] = None
        self._mic_zoom_stream: Optional[sd.OutputStream] = None
        self._mic_zoom_active: bool = False
        self._mic_out_sr: float = float(self.fs)
        self._mic_zoom_sr: float = float(self.fs)
        self._mic_lock = threading.Lock()
        self._mic_buffer = np.zeros(0, dtype=np.float64)
        self._live_noise_idx = self.sel_noise_idx
        self.mic_status_text = self._format_mic_stopped_status()

        # Initial DSP computations
        self.rebuild_ft_speech_basis()
        self.recompute_part2_stft()
        self.recompute_mask_signals()
        self.reset_blind_quiz(reshuffle=True)

        if embedded_assets is None and (
            self._has_saved_take(self.recordings_dir)
            or self._has_saved_take(self.fallback_recordings_dir)
        ):
            self.rec_status_text = (
                "Saved take found in recordings/ — click 'Load Take' to restore or record fresh."
            )

    # ====================================================================
    # SHARED SIGNAL & NOISE RESOURCES (16 kHz)
    # ====================================================================
    def _load_shared_resources(
        self,
        search_roots: Sequence[Path],
        embedded_assets: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        fs = self.fs
        rel_targets = [
            "spoken_target.aiff",
            "spoken_target_masking.aiff",
            "spoken_target_speech.aiff",
        ]
        noise_ssn = local_synth_ssn(8.0, fs, seed=7)
        noise_rel_paths = [
            "NOISEX92/babble/signal.wav",
            "NOISEX92/factory1/signal.wav",
            "NOISEX92/destroyerengine/signal.wav",
            "NOISEX92/destroyerops/signal.wav",
        ]

        if embedded_assets is not None:
            self.base_target_names = [
                "Spoken target: separation",
                "Spoken target: masking",
                "Spoken target: speech",
            ]
            self.base_target_bank = []
            for rel in rel_targets:
                arr = embedded_assets.get(rel)
                if arr is not None and len(arr) > 0:
                    self.base_target_bank.append(np.asarray(arr, dtype=np.float64).ravel())
                else:
                    self.base_target_bank.append(local_synth_speech(1.10, fs))

            self.base_noise_bank = [noise_ssn]
            for rel in noise_rel_paths:
                arr = embedded_assets.get(rel)
                if arr is not None and len(arr) > 0:
                    self.base_noise_bank.append(np.asarray(arr, dtype=np.float64).ravel())
                else:
                    self.base_noise_bank.append(noise_ssn)
        else:
            timit_files = find_timit_wavs(search_roots, limit=3)
            if timit_files:
                target_files: List[Optional[Path]] = list(timit_files)
                self.base_target_names = [f"TIMIT: {p.name}" for p in timit_files]
            else:
                target_files = [find_existing_asset(rel, search_roots) for rel in rel_targets]
                self.base_target_names = [
                    "Spoken target: separation",
                    "Spoken target: masking",
                    "Spoken target: speech",
                ]

            self.base_target_bank = []
            for p in target_files:
                if p is not None and p.is_file():
                    self.base_target_bank.append(local_read_mono(p, fs))
                else:
                    self.base_target_bank.append(local_synth_speech(1.10, fs))

            self.base_noise_bank = [noise_ssn]
            for rel in noise_rel_paths:
                p = find_existing_asset(rel, search_roots)
                if p is not None and p.is_file():
                    self.base_noise_bank.append(local_read_mono(p, fs))
                else:
                    self.base_noise_bank.append(noise_ssn)

        self.base_noise_names = [
            "SSN (speech-shaped noise)",
            "Babble (NOISEX-92)",
            "Factory1 (NOISEX-92)",
            "Destroyer engine room (NOISEX-92)",
            "Operation room (NOISEX-92)",
        ]

        self.freqs = [150.0, 450.0, 850.0]
        self.amps = [1.00, 0.65, 0.40]
        self.tone_cont_dur = 1.00
        self.tone_burst_dur = 0.50

        n_1s = int(round(self.tone_cont_dur * fs))
        t_1s = np.arange(n_1s, dtype=np.float64) / float(fs)
        win_1s = local_taper_window(n_1s, 0.03)

        chord = np.zeros(n_1s, dtype=np.float64)
        for freq, amp in zip(self.freqs, self.amps):
            chord += amp * np.cos(2.0 * np.pi * freq * t_1s)
        chord = chord * win_1s
        chord = 0.85 * chord / (np.max(np.abs(chord)) + EPS)

        n_mel = int(round(1.70 * fs))
        melody = np.zeros(n_mel, dtype=np.float64)
        burst_len = int(round(self.tone_burst_dur * fs))
        burst_env = local_taper_window(burst_len, 0.10)
        t_burst = np.arange(burst_len, dtype=np.float64) / float(fs)
        for freq, amp, t0_s in zip(self.freqs, self.amps, (0.05, 0.60, 1.15)):
            s0 = int(round(t0_s * fs))
            melody[s0 : s0 + burst_len] += amp * np.cos(2.0 * np.pi * freq * t_burst) * burst_env
        melody = melody * local_taper_window(n_mel, 0.03)
        melody = 0.85 * melody / (np.max(np.abs(melody)) + EPS)

        self.base_target_names.extend(
            [
                "3-Tone Chord (150 + 450 + 850 Hz)",
                "3-Tone Melody (150 → 450 → 850 Hz)",
                "Tone: 150 Hz",
                "Tone: 450 Hz",
                "Tone: 850 Hz",
            ]
        )
        self.base_target_bank.extend([chord, melody])
        for freq in self.freqs:
            tone = np.cos(2.0 * np.pi * freq * t_1s) * win_1s
            tone = 0.85 * tone / (np.max(np.abs(tone)) + EPS)
            self.base_target_bank.append(tone)

        self.comp_names = [
            "f₁ = 150 Hz",
            "f₂ = 450 Hz",
            "f₃ = 850 Hz",
            "Sound",
            "Noise",
        ]
        self.comp_colors = [
            (0.05, 0.35, 0.75),
            (0.85, 0.30, 0.10),
            (0.15, 0.65, 0.30),
            (0.55, 0.15, 0.70),
            (0.80, 0.45, 0.05),
        ]

        # Part 2 STFT state
        self.sig_part2_curr = np.zeros(0, dtype=np.float64)
        self.t_part2_curr = np.zeros(0, dtype=np.float64)
        self.dur_part2_curr = 1.0
        self.S_curr = np.zeros((0, 0), dtype=np.complex128)
        self.t_frames_curr = np.zeros(0, dtype=np.float64)
        self.f_hz_curr = np.zeros(0, dtype=np.float64)
        self.win_curr = np.zeros(0, dtype=np.float64)
        self.hop_curr = 128
        self.nfft_curr = 512

        # Part 0 / Part 3 IBM / IRM state
        self.t0_noise_clip = np.zeros(0, dtype=np.float64)
        self.t3_target = np.zeros(0, dtype=np.float64)
        self.t3_mixture = np.zeros(0, dtype=np.float64)
        self.t3_est_ibm = np.zeros(0, dtype=np.float64)
        self.t3_est_irm = np.zeros(0, dtype=np.float64)

        # Part 4 Live Microphone streaming parameters
        self.block_duration = 0.75
        self.block_length = int(round(self.block_duration * fs))
        _, def_w_len, def_hop, def_nfft = LIVE_MIC_LATENCY_PRESETS[DEFAULT_MIC_LATENCY_INDEX]
        self.mic_win_len = def_w_len
        self.mic_hop = def_hop
        self.mic_nfft = def_nfft
        self.mic_win = 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(self.mic_win_len, dtype=np.float64) / float(self.mic_win_len)
        )
        self.mic_win_sq = self.mic_win ** 2
        self.mic_f_hz = np.fft.rfftfreq(self.mic_nfft, d=1.0 / float(fs))
        self.mic_f_band_bins = int(np.count_nonzero(self.mic_f_hz <= 4000.0))
        self.mic_noise_index = 0
        self.mic_last_scaled_noise = np.zeros(0, dtype=np.float64)
        self.mic_last_mixture = np.zeros(0, dtype=np.float64)
        self.mic_last_estimate = np.zeros(0, dtype=np.float64)
        self.mic_last_filtered = np.zeros(0, dtype=np.float64)

        self._live_is_irm = False
        self._live_mask_text = "Ideal Binary Mask (IBM)"
        self._live_noise_idx = 0
        self._live_play_mode = 3
        self._live_noise_db = -26.0
        self._live_noise_gain = 10.0 ** (-26.0 / 20.0)
        self._live_thresh_db = 0.0
        self._live_beta = 0.5
        self._reset_live_dsp_state()

        self.rebuild_audio_banks()

    def rebuild_audio_banks(
        self,
        select_target_name: Optional[str] = None,
        select_noise_name: Optional[str] = None,
    ) -> None:
        """Rebuild target/noise banks (recorded slots first, all base assets preserved)."""
        prev_t_name = (
            self.target_names[self.sel_target_idx]
            if hasattr(self, "target_names")
            and hasattr(self, "sel_target_idx")
            and 0 <= self.sel_target_idx < len(self.target_names)
            else None
        )
        prev_n_name = (
            self.noise_names[self.sel_noise_idx]
            if hasattr(self, "noise_names")
            and hasattr(self, "sel_noise_idx")
            and 0 <= self.sel_noise_idx < len(self.noise_names)
            else None
        )

        target_pairs: List[Tuple[str, np.ndarray]] = []
        if self.recorded_slots["target"] is not None:
            target_pairs.append((REC_TARGET_NAME, self.recorded_slots["target"]))
        if self.recorded_slots["extra"] is not None:
            target_pairs.append((REC_EXTRA_NAME, self.recorded_slots["extra"]))
        target_pairs.extend(zip(self.base_target_names, self.base_target_bank))

        self.target_names = [name for name, _ in target_pairs]
        raw_targets = [sig for _, sig in target_pairs]
        self.target_lengths = [len(sig) for sig in raw_targets]
        max_target_len = max(self.target_lengths)
        self.target_bank = [
            np.pad(sig, (0, max_target_len - len(sig))) for sig in raw_targets
        ]

        noise_pairs: List[Tuple[str, np.ndarray]] = []
        if self.recorded_slots["noise"] is not None:
            noise_pairs.append((REC_NOISE_NAME, self.recorded_slots["noise"]))
        if self.recorded_slots["extra"] is not None:
            noise_pairs.append((REC_EXTRA_NAME, self.recorded_slots["extra"]))
        noise_pairs.extend(zip(self.base_noise_names, self.base_noise_bank))

        self.noise_names = [name for name, _ in noise_pairs]
        self.noise_bank = [sig for _, sig in noise_pairs]

        self.mic_noise_bank = [
            build_seamless_loop_noise(n_sig, self.fs) for n_sig in self.noise_bank
        ]
        self.mic_noise_index = 0

        if select_target_name and select_target_name in self.target_names:
            self.sel_target_idx = self.target_names.index(select_target_name)
        elif prev_t_name and prev_t_name in self.target_names:
            self.sel_target_idx = self.target_names.index(prev_t_name)
        else:
            self.sel_target_idx = 0

        default_n = (
            "Babble (NOISEX-92)"
            if "Babble (NOISEX-92)" in self.noise_names
            else self.noise_names[0]
        )
        if select_noise_name and select_noise_name in self.noise_names:
            self.sel_noise_idx = self.noise_names.index(select_noise_name)
            self._live_noise_idx = self.sel_noise_idx
        elif prev_n_name and prev_n_name in self.noise_names:
            self.sel_noise_idx = self.noise_names.index(prev_n_name)
        else:
            self.sel_noise_idx = self.noise_names.index(default_n)

        self._live_noise_idx = max(0, min(self._live_noise_idx, len(self.mic_noise_bank) - 1))
        self.rebuild_ft_speech_basis()

    def rebuild_ft_speech_basis(self) -> None:
        """Rebuild 5-component Slide 1a/1b/2 basis (3 tones + active Sound + active Noise)."""
        fs = self.fs
        sel_t = max(0, min(getattr(self, "sel_target_idx", 0), len(self.target_bank) - 1))
        sel_n = max(0, min(getattr(self, "sel_noise_idx", 0), len(self.noise_bank) - 1))
        gain_db = float(getattr(self, "shared_gain_db", 0.0))

        raw_sound = self.target_bank[sel_t][: self.target_lengths[sel_t]]
        sound_packet = raw_sound * local_taper_window(len(raw_sound), 0.03)
        l_sound = len(sound_packet)

        noise_full = self.noise_bank[sel_n]
        if len(noise_full) >= l_sound:
            noise_seg = noise_full[:l_sound]
        else:
            reps = int(np.ceil(l_sound / float(len(noise_full))))
            noise_seg = np.tile(noise_full, reps)[:l_sound]
        gain = 10.0 ** (gain_db / 20.0)
        noise_packet = gain * noise_seg * local_taper_window(l_sound, 0.03)

        self.speech_dur = l_sound / float(fs)
        self.total_duration = max(2.2, self.speech_dur + 1.0)
        self.N1 = int(round(self.total_duration * fs))
        self.t1 = np.arange(self.N1, dtype=np.float64) / fs

        self.comp_names[3] = f"Sound ({1000.0 * self.speech_dur:.0f} ms)"
        self.comp_names[4] = "Noise"

        self.cont_lengths = [
            int(round(self.tone_cont_dur * fs)),
            int(round(self.tone_cont_dur * fs)),
            int(round(self.tone_cont_dur * fs)),
            l_sound,
            l_sound,
        ]
        self.basis_cont = np.zeros((self.N1, 5), dtype=np.float64)
        for kk in range(3):
            lk = self.cont_lengths[kk]
            tk = np.arange(lk, dtype=np.float64) / fs
            self.basis_cont[:lk, kk] = self.amps[kk] * np.cos(2.0 * np.pi * self.freqs[kk] * tk)
        self.basis_cont[:l_sound, 3] = sound_packet
        self.basis_cont[:l_sound, 4] = noise_packet

        tone_burst_len = int(round(self.tone_burst_dur * fs))
        tone_env = local_taper_window(tone_burst_len, 0.10)
        t_burst = np.arange(tone_burst_len, dtype=np.float64) / fs
        self.packets: List[np.ndarray] = []
        for kk in range(3):
            self.packets.append(
                self.amps[kk] * np.cos(2.0 * np.pi * self.freqs[kk] * t_burst) * tone_env
            )
        self.packets.append(sound_packet)
        self.packets.append(noise_packet)
        self.packet_lengths = [len(p) for p in self.packets]

        self.nfft1 = self.N1
        self.f_axis1 = np.fft.rfftfreq(self.nfft1, d=1.0 / float(fs))
        self.t_zoom_idx = self.t1 <= 0.06
        self.t_zoom_ms = self.t1[self.t_zoom_idx] * 1000.0

        self.sig_row1_curr = np.zeros(self.N1, dtype=np.float64)
        self.sig_row3_curr = np.zeros(self.N1, dtype=np.float64)
        self.sig_row3_play = np.zeros(0, dtype=np.float64)
        self.active_len_row1 = int(round(self.tone_cont_dur * fs))

        if hasattr(self, "shift_times_sec"):
            for kk in range(5):
                max_shift = self.max_shift_for_component(kk)
                self.shift_times_sec[kk] = min(float(self.shift_times_sec[kk]), max_shift)

    def max_shift_for_component(self, kk: int) -> float:
        return max(0.1, round(self.total_duration - self.packet_lengths[kk] / float(self.fs) - 0.02, 2))

    # ====================================================================
    # TAB 0 RECORDING, INJECTION, SAVE / LOAD / CLEAR
    # ====================================================================
    def inject_recorded_slot(
        self, slot_key: str, raw: np.ndarray, auto_trim: bool = True
    ) -> bool:
        """Preprocess and store a recorded audio buffer in a Slide 0 slot."""
        if slot_key not in self.recorded_slots:
            raise ValueError(f"Unknown recording slot: {slot_key}")
        processed = preprocess_recorded_clip(
            raw, self.fs, auto_trim=auto_trim, is_noise=(slot_key == "noise")
        )
        if processed is None:
            slot_label = RECORDING_SLOTS[slot_key][0]
            self.rec_status_text = f"{slot_label} was too quiet — nothing stored."
            return False
        self.recorded_slots[slot_key] = processed
        select_t = REC_TARGET_NAME if slot_key == "target" else None
        select_n = REC_NOISE_NAME if slot_key == "noise" else None
        self.rebuild_audio_banks(select_target_name=select_t, select_noise_name=select_n)
        self.recompute_part2_stft()
        self.recompute_mask_signals()
        dur = len(processed) / float(self.fs)
        slot_label = RECORDING_SLOTS[slot_key][0]
        self.rec_status_text = f"Captured {slot_label} ({dur:.2f} s) — propagated to all slides!"
        return True

    def inject_recorded_bytes(
        self, slot_key: str, raw_bytes: bytes, auto_trim: bool = True
    ) -> bool:
        """Decode browser microphone bytes and inject into a Slide 0 slot."""
        decoded = decode_audio_bytes_mono(raw_bytes, self.fs)
        if decoded is None:
            self.rec_status_text = "Could not decode browser microphone audio."
            return False
        return self.inject_recorded_slot(slot_key, decoded, auto_trim=auto_trim)

    def record_slot_from_hardware_mic(
        self,
        slot_key: str,
        dur_sec: float = 3.0,
        countdown: bool = False,
        auto_trim: bool = True,
    ) -> bool:
        """Capture audio from the selected PortAudio input device and inject into slot_key."""
        self.stop_all_activity()
        if not self.enable_audio:
            return False
        if countdown:
            time.sleep(0.6)
        n_frames = max(1, int(round(float(dur_sec) * self.fs)))
        kwargs = {
            "frames": n_frames,
            "samplerate": self.fs,
            "channels": 1,
            "dtype": "float32",
            "blocking": True,
        }
        if self.sel_in >= 0:
            kwargs["device"] = self.sel_in
        try:
            rec_arr = sd.rec(**kwargs)
            return self.inject_recorded_slot(
                slot_key, np.asarray(rec_arr[:, 0], dtype=np.float64), auto_trim=auto_trim
            )
        except Exception as err:
            self.rec_status_text = f"Hardware mic error: {err} (use browser mic widget or check Mic device)"
            return False

    @staticmethod
    def _has_saved_take(directory: Path) -> bool:
        return any((directory / fname).is_file() for _, fname in RECORDING_SLOTS.values())

    def save_recorded_take(self, directory: Optional[Path] = None) -> int:
        """Persist non-empty recorded slots to WAV files for video/rehearsal reuse."""
        target_dir = directory or self.recordings_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        saved_count = 0
        for slot_key, (_, fname) in RECORDING_SLOTS.items():
            fpath = target_dir / fname
            clip = self.recorded_slots[slot_key]
            if clip is not None and clip.size > 0:
                sf.write(str(fpath), clip.astype(np.float32), self.fs, subtype="FLOAT")
                saved_count += 1
            elif fpath.is_file():
                fpath.unlink(missing_ok=True)
        if saved_count > 0:
            self.rec_status_text = f"Saved {saved_count} clip(s) to {target_dir.name}/."
        else:
            self.rec_status_text = "No recorded clips to save."
        return saved_count

    def load_recorded_take(self, directory: Optional[Path] = None) -> int:
        """Load previously saved Slide 0 WAV slots into the active banks."""
        if directory is not None:
            target_dir = directory
        elif self._has_saved_take(self.recordings_dir):
            target_dir = self.recordings_dir
        elif self._has_saved_take(self.fallback_recordings_dir):
            target_dir = self.fallback_recordings_dir
        else:
            target_dir = self.recordings_dir

        loaded_count = 0
        for slot_key, (_, fname) in RECORDING_SLOTS.items():
            fpath = target_dir / fname
            if fpath.is_file():
                self.recorded_slots[slot_key] = local_read_mono(fpath, self.fs)
                loaded_count += 1
            else:
                self.recorded_slots[slot_key] = None
        if loaded_count > 0:
            select_t = REC_TARGET_NAME if self.recorded_slots["target"] is not None else None
            select_n = REC_NOISE_NAME if self.recorded_slots["noise"] is not None else None
            self.rebuild_audio_banks(select_target_name=select_t, select_noise_name=select_n)
            self.recompute_part2_stft()
            self.recompute_mask_signals()
            self.rec_status_text = f"Loaded {loaded_count} saved clip(s) from {target_dir.name}/."
        else:
            self.rec_status_text = f"No saved clips found in {target_dir.name}/."
        return loaded_count

    def clear_recorded_slots(self) -> None:
        """Clear all Slide 0 recorded clips and revert cleanly to pre-recorded assets."""
        for slot_key in self.recorded_slots:
            self.recorded_slots[slot_key] = None
        default_n = (
            "Babble (NOISEX-92)"
            if "Babble (NOISEX-92)" in self.base_noise_names
            else self.base_noise_names[0]
        )
        self.rebuild_audio_banks(
            select_target_name=self.base_target_names[0],
            select_noise_name=default_n,
        )
        self.recompute_part2_stft()
        self.recompute_mask_signals()
        self.rec_status_text = "Cleared recorded clips — using pre-recorded assets."

    # ====================================================================
    # AUDIO DEVICES, PLAYBACK & ZOOM MIRRORING
    # ====================================================================
    def _find_zoom_output_device(self) -> Optional[AudioDevice]:
        return next(
            (d for d in self.out_devices if "zoom" in d.name.lower()),
            None,
        )

    def _get_output_device_info(self, dev_id: int) -> Optional[AudioDevice]:
        return next((d for d in self.out_devices if d.id == dev_id), None)

    def refresh_audio_devices(self) -> Tuple[int, int]:
        self.in_devices, self.out_devices = query_audio_devices()
        if self.sel_out == -1:
            self.sel_out_name = "System Default Out"
        else:
            self.sel_out, self.sel_out_name = local_resolve_startup_device(
                self.out_devices,
                None,
                self.sel_out_name,
                self.sel_out,
                ["WF-1000XM5", "AirPods", "Headphone"],
            )
        if self.sel_in == -1:
            self.sel_in_name = "System Default Mic"
        else:
            self.sel_in, self.sel_in_name = local_resolve_startup_device(
                self.in_devices,
                None,
                self.sel_in_name,
                self.sel_in,
                ["MacBook Pro Microphone"],
            )
        return self.sel_out, self.sel_in

    def set_audio_devices(self, in_dev_id: int, out_dev_id: int, zoom_share: bool) -> None:
        self.sel_in = int(in_dev_id)
        in_dev = next((d for d in self.in_devices if d.id == self.sel_in), None)
        self.sel_in_name = in_dev.name if in_dev is not None else "System Default Mic"

        self.sel_out = int(out_dev_id)
        out_dev = next((d for d in self.out_devices if d.id == self.sel_out), None)
        self.sel_out_name = out_dev.name if out_dev is not None else "System Default Out"

        self.zoom_share_enabled = bool(zoom_share)
        if self._mic_stream is not None:
            self.stop_mic_demo()
            self.start_mic_demo()

    def set_highlight(self, slide_tag: str, panel_tag: str, duration_sec: float = 2.5) -> None:
        self._highlight_state = (
            slide_tag,
            panel_tag,
            time.monotonic() + max(0.8, float(duration_sec) + 0.5),
        )

    def is_highlighted(self, slide_tag: str, panel_tag: str) -> bool:
        if self._highlight_state is None:
            return False
        s_tag, p_tag, exp = self._highlight_state
        if time.monotonic() > exp:
            self._highlight_state = None
            return False
        return s_tag == slide_tag and p_tag == panel_tag

    def _zoom_mirror_callback(
        self, outdata: np.ndarray, frames: int, _time_info, _status
    ) -> None:
        rem = len(self._zoom_play_buf) - self._zoom_play_pos
        if rem <= 0:
            outdata.fill(0.0)
            raise sd.CallbackStop()
        if rem >= frames:
            outdata[:] = self._zoom_play_buf[
                self._zoom_play_pos : self._zoom_play_pos + frames
            ]
            self._zoom_play_pos += frames
        else:
            outdata[:rem] = self._zoom_play_buf[self._zoom_play_pos :]
            outdata[rem:].fill(0.0)
            self._zoom_play_pos = len(self._zoom_play_buf)
            raise sd.CallbackStop()

    def _start_zoom_mirror_playback(
        self, mono_16k: np.ndarray, zoom_dev: AudioDevice
    ) -> None:
        n_ch = max(1, min(2, int(zoom_dev.max_output_channels or 2)))
        def_sr = float(zoom_dev.default_samplerate or 48000.0)
        candidate_srs = [def_sr]
        if abs(def_sr - float(self.fs)) >= 1.0:
            candidate_srs.append(float(self.fs))

        for target_sr in candidate_srs:
            try:
                if abs(target_sr - float(self.fs)) >= 1.0:
                    sig_rs = resample_audio_1d(mono_16k, float(self.fs), target_sr).astype(
                        np.float32
                    )
                else:
                    sig_rs = mono_16k.astype(np.float32)
                self._zoom_play_buf = (
                    np.column_stack([sig_rs, sig_rs]) if n_ch == 2 else sig_rs[:, None]
                )
                self._zoom_play_pos = 0
                stream = sd.OutputStream(
                    samplerate=target_sr,
                    device=zoom_dev.id,
                    channels=n_ch,
                    dtype="float32",
                    callback=self._zoom_mirror_callback,
                )
                stream.start()
                self._zoom_play_stream = stream
                return
            except Exception:
                continue

    def play_normalized_signal(
        self,
        sig: Optional[np.ndarray],
        highlight: Optional[Tuple[str, str]] = None,
    ) -> None:
        if sig is None:
            return
        arr = np.asarray(sig, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        scaled = 0.85 * arr / (np.max(np.abs(arr)) + EPS)
        self.play_signal(scaled, highlight=highlight)

    def play_signal(
        self,
        sig: Optional[np.ndarray],
        highlight: Optional[Tuple[str, str]] = None,
    ) -> None:
        if sig is None:
            return
        arr = np.asarray(sig, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        self.stop_audio_playback()
        if highlight is not None:
            self.set_highlight(highlight[0], highlight[1], len(arr) / float(self.fs))
        if not self.enable_audio:
            return
        clipped = np.clip(arr, -1.0, 1.0).astype(np.float32)

        zoom_dev = self._find_zoom_output_device()
        if (
            self.zoom_share_enabled
            and zoom_dev is not None
            and self.sel_out != zoom_dev.id
        ):
            self._start_zoom_mirror_playback(clipped, zoom_dev)

        out_dev = self._get_output_device_info(self.sel_out)
        n_ch = 2 if (out_dev is None or int(out_dev.max_output_channels or 2) >= 2) else 1
        play_arr = np.column_stack([clipped, clipped]) if n_ch == 2 else clipped

        is_virtual_out = out_dev is not None and "zoom" in out_dev.name.lower()
        if (
            out_dev is not None
            and abs(float(out_dev.default_samplerate) - float(self.fs)) >= 1.0
        ):
            def_sr = float(out_dev.default_samplerate)
            candidate_srs = [def_sr, float(self.fs)] if is_virtual_out else [float(self.fs), def_sr]
        else:
            candidate_srs = [float(self.fs)]

        for target_sr in candidate_srs:
            try:
                if abs(target_sr - float(self.fs)) >= 1.0:
                    mono_rs = resample_audio_1d(clipped, float(self.fs), target_sr).astype(
                        np.float32
                    )
                    arr_to_play = (
                        np.column_stack([mono_rs, mono_rs]) if n_ch == 2 else mono_rs
                    )
                else:
                    arr_to_play = play_arr
                play_kwargs = {"samplerate": target_sr, "blocking": False}
                if self.sel_out >= 0:
                    play_kwargs["device"] = self.sel_out
                sd.play(arr_to_play, **play_kwargs)
                return
            except Exception:
                continue

        if sys.platform == "darwin" and shutil.which("/usr/bin/afplay"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                audio_file = Path(tmp.name)
            sf.write(str(audio_file), clipped, self.fs)
            self._temp_audio_files.append(audio_file)
            self._afplay_proc = subprocess.Popen(
                ["/usr/bin/afplay", str(audio_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def stop_audio_playback(self) -> None:
        self._highlight_state = None
        if self._zoom_play_stream is not None:
            try:
                self._zoom_play_stream.stop()
                self._zoom_play_stream.close()
            except Exception:
                pass
            self._zoom_play_stream = None
        try:
            sd.stop()
        except Exception:
            pass
        if self._afplay_proc is not None:
            try:
                if self._afplay_proc.poll() is None:
                    self._afplay_proc.terminate()
            except Exception:
                pass
            self._afplay_proc = None
        for fpath in list(self._temp_audio_files):
            try:
                fpath.unlink(missing_ok=True)
                self._temp_audio_files.remove(fpath)
            except Exception:
                pass

    def stop_all_activity(self) -> None:
        self.stop_mic_demo()
        self.stop_audio_playback()

    # ====================================================================
    # SHARED SOUND / NOISE / GAIN & PRESETS
    # ====================================================================
    def set_shared_selection(
        self,
        target_name: Optional[str] = None,
        noise_name: Optional[str] = None,
        gain_db: Optional[float] = None,
    ) -> None:
        changed = False
        if target_name is not None and target_name in self.target_names:
            new_t = self.target_names.index(target_name)
            if new_t != self.sel_target_idx:
                self.sel_target_idx = new_t
                changed = True
        if noise_name is not None and noise_name in self.noise_names:
            new_n = self.noise_names.index(noise_name)
            if new_n != self.sel_noise_idx:
                self.sel_noise_idx = new_n
                changed = True
        if gain_db is not None and abs(float(gain_db) - self.shared_gain_db) > 1e-6:
            self.shared_gain_db = float(gain_db)
            changed = True
        if changed:
            self.rebuild_ft_speech_basis()
            self.recompute_part2_stft()
            self.recompute_mask_signals()
            self.reset_blind_quiz(reshuffle=False)

    def compute_snr_preset_gain_db(self, desired_snr_db: float) -> float:
        t_len = self.target_lengths[self.sel_target_idx]
        target_sig = self.target_bank[self.sel_target_idx][:t_len]
        noise_full = self.noise_bank[self.sel_noise_idx]
        if len(noise_full) >= t_len:
            interferer = noise_full[:t_len]
        else:
            reps = int(np.ceil(t_len / float(len(noise_full))))
            interferer = np.tile(noise_full, reps)[:t_len]
        gain_db = compute_gain_db_for_target_snr(target_sig, interferer, desired_snr_db)
        self.set_shared_selection(gain_db=gain_db)
        return gain_db

    # ====================================================================
    # SLIDE 1a & 1b DSP & FIGURE RENDERING
    # ====================================================================
    def apply_tab1a_preset(self, mode: str) -> Tuple[List[bool], float]:
        if mode == "match":
            self.ft_active_mask = [True, True, True, False, False]
            self.probe_freq_hz = 450.0
        elif mode == "mismatch":
            self.ft_active_mask = [True, True, True, False, False]
            self.probe_freq_hz = 300.0
        elif mode in ("sound", "overlap"):
            self.ft_active_mask = [False, False, False, True, False]
            l_sp = self.cont_lengths[3]
            sp_sig = self.basis_cont[:l_sp, 3]
            spec = np.abs(np.fft.rfft(sp_sig, n=self.nfft1))
            band = (self.f_axis1 >= 80.0) & (self.f_axis1 <= 1200.0)
            if np.any(band):
                band_freqs = self.f_axis1[band]
                peak_hz = float(band_freqs[int(np.argmax(spec[band]))])
                self.probe_freq_hz = float(round(peak_hz))
        elif mode == "mixture":
            self.ft_active_mask = [False, False, False, True, True]
        return list(self.ft_active_mask), float(self.probe_freq_hz)

    def apply_tab1b_preset(self, mode: str) -> Tuple[List[bool], List[float], bool]:
        if mode == "align":
            self.reverse_1b = False
            self.shift_times_sec = [0.05, 0.05, 0.05, 0.05, 0.05]
        elif mode == "spread":
            self.reverse_1b = False
            self.shift_times_sec = [
                0.05,
                0.60,
                1.15,
                0.05,
                self.max_shift_for_component(4),
            ]
        elif mode == "sound":
            self.ft_active_mask = [False, False, False, True, False]
            self.shift_times_sec[3] = 0.15
        elif mode == "mixture":
            self.ft_active_mask = [False, False, False, True, True]
            self.shift_times_sec[3] = 0.15
            self.shift_times_sec[4] = 0.15
        return list(self.ft_active_mask), list(self.shift_times_sec), bool(self.reverse_1b)

    def compute_ft_signals(
        self,
        active_mask: Sequence[bool],
        probe_freq_hz: float,
        shift_times: Sequence[float],
        is_reversed: bool,
    ) -> None:
        self.ft_active_mask = [bool(x) for x in active_mask]
        self.probe_freq_hz = float(probe_freq_hz)
        self.shift_times_sec = [
            min(max(0.0, float(t0)), self.max_shift_for_component(kk))
            for kk, t0 in enumerate(shift_times)
        ]
        self.reverse_1b = bool(is_reversed)

        if any(self.ft_active_mask):
            self.active_len_row1 = max(
                self.cont_lengths[idx] for idx in range(5) if self.ft_active_mask[idx]
            )
        else:
            self.active_len_row1 = int(round(self.tone_cont_dur * self.fs))

        self.sig_row1_curr = np.zeros(self.N1, dtype=np.float64)
        for idx in range(5):
            if self.ft_active_mask[idx]:
                self.sig_row1_curr += self.basis_cont[:, idx]

        sig_fwd = np.zeros(self.N1, dtype=np.float64)
        self.sig_row3_ref = np.zeros(self.N1, dtype=np.float64)
        self._shifted_plots: List[Tuple[int, np.ndarray, float]] = []

        for idx in range(5):
            if self.ft_active_mask[idx]:
                pkt = self.packets[idx]
                L = len(pkt)
                self.sig_row3_ref[:L] += pkt

                t0 = self.shift_times_sec[idx]
                start_sample = max(0, min(self.N1 - L, int(round(t0 * self.fs))))
                shifted_comp = np.zeros(self.N1, dtype=np.float64)
                shifted_comp[start_sample : start_sample + L] = pkt
                sig_fwd += shifted_comp
                self._shifted_plots.append((idx, shifted_comp, t0))

        self._sig_1b_fwd = sig_fwd
        nz = np.flatnonzero(np.abs(sig_fwd) > 0)
        if self.reverse_1b:
            sig_rev = np.zeros_like(sig_fwd)
            if nz.size > 0:
                i0, i1 = int(nz[0]), int(nz[-1]) + 1
                sig_rev[i0:i1] = sig_fwd[i0:i1][::-1]
                self.sig_row3_play = sig_rev[i0:i1].copy()
            else:
                self.sig_row3_play = sig_rev.copy()
            self.sig_row3_curr = sig_rev
            spec_fwd = 2.0 * np.abs(np.fft.rfft(sig_fwd, n=self.nfft1)) / float(self.N1)
            spec_rev = 2.0 * np.abs(np.fft.rfft(sig_rev, n=self.nfft1)) / float(self.N1)
            self.last_rev_spec_max_diff = float(np.max(np.abs(spec_fwd - spec_rev)))
        else:
            self.sig_row3_curr = sig_fwd
            self.sig_row3_play = (
                sig_fwd[: int(nz[-1]) + 1].copy() if nz.size > 0 else sig_fwd.copy()
            )

    def render_slide_1a(self, figsize: Tuple[float, float] = (10.5, 4.9)) -> Figure:
        active_mask = self.ft_active_mask
        f_probe = int(round(self.probe_freq_hz))

        show_full_sec = (active_mask[3] or active_mask[4]) and not any(active_mask[:3])
        if show_full_sec:
            disp_idx = self.t1 <= self.speech_dur
            t_disp = self.t1[disp_idx]
            x_unit_str = "Time (s)"
            x_lim_row1 = (0.0, self.speech_dur)
        else:
            disp_idx = self.t_zoom_idx
            t_disp = self.t_zoom_ms
            x_unit_str = "Time (ms)"
            x_lim_row1 = (0.0, 60.0)

        t_active = self.t1[: self.active_len_row1]
        sig_active = self.sig_row1_curr[: self.active_len_row1]
        y_amp = max(2.4, 1.15 * float(np.max(np.abs(sig_active))) + 0.05)

        fig = Figure(figsize=figsize, constrained_layout=True)
        ax1a = fig.add_subplot(2, 2, 1)
        ax1b = fig.add_subplot(2, 2, 2)
        ax2a = fig.add_subplot(2, 2, 3)
        ax2b = fig.add_subplot(2, 2, 4)

        ax1a.plot(
            t_disp,
            self.sig_row1_curr[disp_idx],
            color=(0.10, 0.10, 0.10),
            lw=1.7,
            label="Sum x(t)",
        )
        for idx in range(5):
            if active_mask[idx]:
                ax1a.plot(
                    t_disp,
                    self.basis_cont[disp_idx, idx],
                    "--",
                    color=self.comp_colors[idx],
                    lw=1.1,
                    label=self.comp_names[idx],
                )
        ax1a.grid(True, alpha=0.35)
        ax1a.set_xlim(*x_lim_row1)
        ax1a.set_ylim(-y_amp, y_amp)
        ax1a.set_title("1a. What FT Does: Selected Components & Composite Signal x(t)")
        ax1a.set_xlabel(x_unit_str)
        ax1a.set_ylabel("Amplitude")
        ax1a.legend(loc="upper right", fontsize=8)
        _style_highlight(ax1a, self.is_highlighted("1a", "sig"))

        spec_row1 = (
            2.0 * np.abs(np.fft.rfft(sig_active, n=self.nfft1)) / float(self.active_len_row1)
        )
        probe_cos = np.cos(2.0 * np.pi * f_probe * t_active)
        probe_sin = np.sin(2.0 * np.pi * f_probe * t_active)
        prod_wave = sig_active * probe_cos
        mean_prod = float(np.mean(prod_wave))
        mean_sin = float(np.mean(sig_active * probe_sin))
        mag_at_probe = 2.0 * float(np.hypot(mean_prod, mean_sin))

        y_top = max(1.1, float(np.max(spec_row1)) * 1.15) + EPS

        ax1b.plot(
            self.f_axis1,
            spec_row1,
            color=(0.05, 0.30, 0.70),
            lw=1.6,
            label="Signal |X(f)|",
        )
        ax1b.axvline(f_probe, linestyle="--", color=(0.15, 0.55, 0.25), lw=1.6)
        ax1b.text(
            f_probe + 18,
            y_top * 0.92,
            f"$f_{{probe}} = {f_probe}$ Hz",
            color=(0.15, 0.55, 0.25),
            fontsize=9,
            verticalalignment="top",
        )
        ax1b.plot(
            f_probe,
            mag_at_probe,
            marker="s",
            markersize=8,
            markeredgecolor=(0.10, 0.45, 0.20),
            markerfacecolor=(0.20, 0.75, 0.35),
        )
        ax1b.grid(True, alpha=0.35)
        ax1b.set_xlim(0.0, 3000.0 if (active_mask[3] or active_mask[4]) else 1500.0)
        ax1b.set_ylim(0.0, y_top)
        ax1b.set_title("1b. Global FT Magnitude |X(f)| with Probe Marker")
        ax1b.set_xlabel("Frequency (Hz)")
        ax1b.set_ylabel("Magnitude |X(f)|")

        n_zoom = int(np.sum(self.t_zoom_idx))
        ax2a.plot(
            self.t_zoom_ms,
            sig_active[:n_zoom],
            color=(0.15, 0.15, 0.15),
            lw=1.4,
            label="Signal x(t)",
        )
        ax2a.plot(
            self.t_zoom_ms,
            probe_cos[:n_zoom],
            "--",
            color=(0.85, 0.30, 0.05),
            lw=1.4,
            label=f"Probe cos(2π·{f_probe}t)",
        )
        ax2a.grid(True, alpha=0.35)
        ax2a.set_xlim(0.0, 60.0)
        ax2a.set_ylim(-y_amp, y_amp)
        ax2a.set_title(f"2a. How FT Works: Probing x(t) with Test Wave cos(2π·{f_probe} Hz·t)")
        ax2a.set_xlabel("Time (ms)")
        ax2a.set_ylabel("Amplitude")
        ax2a.legend(loc="upper right", fontsize=8)

        is_match = mag_at_probe > 0.04
        if is_match:
            fill_col = (0.20, 0.65, 0.35)
            edge_col = (0.10, 0.50, 0.25)
            state_tag = "MATCH"
        else:
            fill_col = (0.85, 0.30, 0.20)
            edge_col = (0.75, 0.20, 0.15)
            state_tag = "MISMATCH (~0)"

        ax2b.fill_between(
            self.t_zoom_ms,
            prod_wave[:n_zoom],
            0.0,
            facecolor=fill_col,
            alpha=0.35,
            edgecolor=edge_col,
            linewidth=1.1,
        )
        ax2b.axhline(mean_prod, linestyle="--", color="r", lw=1.7)
        ax2b.text(
            59.0,
            mean_prod + 0.08,
            f"Integral = {mean_prod:+.3f}  (|X({f_probe} Hz)| = {mag_at_probe:.3f})",
            color="r",
            fontsize=8.5,
            horizontalalignment="right",
            verticalalignment="bottom",
        )
        ax2b.axhline(0.0, linestyle="-", color="k", lw=0.8)
        ax2b.grid(True, alpha=0.35)
        ax2b.set_xlim(0.0, 60.0)
        ax2b.set_ylim(-y_amp, y_amp)
        ax2b.set_title(
            rf"$\mathbf{{2b.}}\quad \frac{{1}}{{T}}\int_0^T x(t)\cos(2\pi \cdot {f_probe}\,t)\,dt = {mean_prod:+.3f}"
            rf"\quad \Rightarrow \quad |X({f_probe}\,\mathrm{{Hz}})| = {mag_at_probe:.3f}\;(\mathrm{{{state_tag}}})$",
            fontsize=10.0,
        )
        ax2b.set_xlabel("Time (ms)")
        ax2b.set_ylabel(r"Product $x(t)\cdot\cos(2\pi f_{probe} t)$")
        return fig

    def render_slide_1b(self) -> Figure:
        active_mask = self.ft_active_mask
        sig_fwd = self._sig_1b_fwd
        f_lim_1b = 3000.0 if (active_mask[3] or active_mask[4]) else 1500.0
        y_amp_1b = max(2.4, 1.15 * float(np.max(np.abs(sig_fwd))) + 0.05)

        fig = Figure(figsize=(10.5, 4.5), constrained_layout=True)
        ax3a = fig.add_subplot(1, 2, 1)
        ax3b = fig.add_subplot(1, 2, 2)

        if self.reverse_1b:
            sig_rev = self.sig_row3_curr
            ax3a.plot(
                self.t1,
                sig_fwd,
                color=(0.55, 0.55, 0.55, 0.50),
                lw=1.0,
                label="Forward x(t)",
            )
            ax3a.plot(
                self.t1,
                sig_rev,
                color=(0.55, 0.15, 0.70, 0.90),
                lw=1.1,
                label="Reversed x(-t)",
            )
            ax3a.grid(True, alpha=0.35)
            ax3a.set_xlim(0.0, self.total_duration)
            ax3a.set_ylim(-y_amp_1b, y_amp_1b)
            ax3a.set_title(
                "3a. Time-Reversed Signal x(-t) — Completely Unintelligible Backward Audio"
            )
            ax3a.set_xlabel("Time (s)")
            ax3a.set_ylabel("Amplitude")
            if any(active_mask):
                ax3a.legend(loc="upper right", fontsize=8)

            spec_fwd = 2.0 * np.abs(np.fft.rfft(sig_fwd, n=self.nfft1)) / float(self.N1)
            spec_rev = 2.0 * np.abs(np.fft.rfft(sig_rev, n=self.nfft1)) / float(self.N1)
            self.last_rev_spec_max_diff = float(np.max(np.abs(spec_fwd - spec_rev)))

            ax3b.plot(
                self.f_axis1,
                spec_fwd,
                "-",
                color=(0.65, 0.65, 0.65),
                lw=2.6,
                label="Forward |FFT(x(t))|",
            )
            ax3b.plot(
                self.f_axis1,
                spec_rev,
                "--",
                color=(0.55, 0.15, 0.70),
                lw=1.6,
                label="Reversed |FFT(x(-t))|",
            )
            ax3b.grid(True, alpha=0.35)
            ax3b.set_xlim(0.0, f_lim_1b)
            ax3b.set_ylim(0.0, max(0.35, float(np.max(spec_fwd)) * 1.18 + EPS))
            ax3b.set_title(
                f"3b. ...Yet Global |X(f)| Is Pixel-Identical! (max |Δ| = {self.last_rev_spec_max_diff:.1e})"
            )
            ax3b.set_xlabel("Frequency (Hz)")
            ax3b.set_ylabel("Magnitude |X(f)|")
            ax3b.legend(loc="upper right", fontsize=8.5)
        else:
            for idx, shifted_comp, t0 in self._shifted_plots:
                r, g, b = self.comp_colors[idx]
                ax3a.plot(
                    self.t1,
                    shifted_comp,
                    color=(r, g, b, 0.75),
                    lw=1.1,
                    label=f"{self.comp_names[idx]} (t₀={t0:.2f}s)",
                )
            ax3a.plot(self.t1, sig_fwd, color=(0.10, 0.10, 0.10, 0.45), lw=0.8)
            ax3a.grid(True, alpha=0.35)
            ax3a.set_xlim(0.0, self.total_duration)
            ax3a.set_ylim(-y_amp_1b, y_amp_1b)
            ax3a.set_title("3a. Limitation of FT: Move Selected Signals Along Time Axis...")
            ax3a.set_xlabel("Time (s)")
            ax3a.set_ylabel("Amplitude")
            if any(active_mask):
                ax3a.legend(loc="upper right", fontsize=8)

            spec_ref = (
                2.0 * np.abs(np.fft.rfft(self.sig_row3_ref, n=self.nfft1)) / float(self.N1)
            )
            spec_shifted = 2.0 * np.abs(np.fft.rfft(sig_fwd, n=self.nfft1)) / float(self.N1)

            ax3b.plot(
                self.f_axis1,
                spec_ref,
                "-",
                color=(0.65, 0.65, 0.65),
                lw=2.6,
                label="Reference (All Aligned at t₀ = 0 s)",
            )
            ax3b.plot(
                self.f_axis1,
                spec_shifted,
                "--",
                color=(0.85, 0.20, 0.10),
                lw=1.6,
                label="Current Time-Shifted Signals",
            )
            ax3b.grid(True, alpha=0.35)
            ax3b.set_xlim(0.0, f_lim_1b)
            ax3b.set_ylim(0.0, max(0.35, float(np.max(spec_ref)) * 1.18 + EPS))
            ax3b.set_title("3b. ...Global FT Magnitude |X(f)| Remains Invariant to Time Shifts!")
            ax3b.set_xlabel("Frequency (Hz)")
            ax3b.set_ylabel("Magnitude |X(f)|")
            ax3b.legend(loc="upper right", fontsize=8.5)

        _style_highlight(ax3a, self.is_highlighted("1b", "sig"))
        return fig

    # ====================================================================
    # SLIDE 2: STFT EXPLORER
    # ====================================================================
    def get_stft_max_win_ms(
        self,
        mask2: Optional[Sequence[bool]] = None,
        use_shifted: Optional[bool] = None,
    ) -> int:
        m2 = self.stft_active_mask if mask2 is None else [bool(x) for x in mask2]
        ushift = self.stft_use_shifted if use_shifted is None else bool(use_shifted)
        if not any(m2):
            longest_samples = int(round(self.tone_cont_dur * self.fs))
        elif ushift:
            end_samples = [
                int(round(self.shift_times_sec[idx] * self.fs)) + self.packet_lengths[idx]
                for idx in range(5)
                if m2[idx]
            ]
            longest_samples = min(self.N1, max(end_samples))
        else:
            longest_samples = max(self.cont_lengths[idx] for idx in range(5) if m2[idx])
        return max(20, int(round(1000.0 * longest_samples / float(self.fs))))

    def recompute_part2_stft(
        self,
        mask2: Optional[Sequence[bool]] = None,
        use_shifted: Optional[bool] = None,
        win_ms: Optional[float] = None,
        tau_sec: Optional[float] = None,
    ) -> None:
        if mask2 is not None:
            self.stft_active_mask = [bool(x) for x in mask2]
        if use_shifted is not None:
            self.stft_use_shifted = bool(use_shifted)
        if win_ms is not None:
            self.stft_win_ms = float(win_ms)
        if tau_sec is not None:
            self.stft_tau_sec = float(tau_sec)

        m2 = self.stft_active_mask
        if not any(m2):
            l_sig = int(round(self.tone_cont_dur * self.fs))
            self.sig_part2_curr = np.zeros(l_sig, dtype=np.float64)
        elif self.stft_use_shifted:
            end_samples = [
                int(round(self.shift_times_sec[idx] * self.fs)) + self.packet_lengths[idx]
                for idx in range(5)
                if m2[idx]
            ]
            l_sig = min(self.N1, max(end_samples))
            self.sig_part2_curr = np.zeros(l_sig, dtype=np.float64)
            for idx in range(5):
                if m2[idx]:
                    pkt = self.packets[idx]
                    lp = len(pkt)
                    start_s = max(
                        0,
                        min(l_sig - lp, int(round(self.shift_times_sec[idx] * self.fs))),
                    )
                    self.sig_part2_curr[start_s : start_s + lp] += pkt
        else:
            l_sig = max(self.cont_lengths[idx] for idx in range(5) if m2[idx])
            self.sig_part2_curr = np.zeros(l_sig, dtype=np.float64)
            for idx in range(5):
                if m2[idx]:
                    self.sig_part2_curr += self.basis_cont[:l_sig, idx]

        self.dur_part2_curr = l_sig / float(self.fs)
        self.t_part2_curr = np.arange(l_sig, dtype=np.float64) / float(self.fs)

        w_len = max(16, min(l_sig, 2 * int(round((self.stft_win_ms / 1000.0) * self.fs / 2.0))))
        self.hop_curr = min(256, max(4, int(round(w_len / 8.0))))
        next_pow2 = 1 << (w_len - 1).bit_length()
        self.nfft_curr = max(512, next_pow2)
        self.win_curr = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(w_len) / float(w_len - 1))

        self.S_curr, self.t_frames_curr, self.f_hz_curr = local_stft_centered(
            self.sig_part2_curr, self.fs, self.win_curr, self.hop_curr, self.nfft_curr
        )
        if len(self.t_frames_curr) > 0:
            self.stft_tau_sec = min(
                max(float(self.t_frames_curr[0]), self.stft_tau_sec),
                float(self.t_frames_curr[-1]),
            )

    def _plot_heatmap(
        self,
        fig: Figure,
        ax,
        x_coords: np.ndarray,
        y_coords: np.ndarray,
        data: np.ndarray,
        cmap,
        vmin: float,
        vmax: float,
        with_colorbar: bool = True,
    ) -> None:
        dx = (
            (x_coords[-1] - x_coords[0]) / max(1, len(x_coords) - 1)
            if len(x_coords) > 1
            else 1.0 / self.fs
        )
        dy = (
            (y_coords[-1] - y_coords[0]) / max(1, len(y_coords) - 1)
            if len(y_coords) > 1
            else 1.0
        )
        extent = [
            float(x_coords[0] - 0.5 * dx),
            float(x_coords[-1] + 0.5 * dx),
            float(y_coords[0] - 0.5 * dy),
            float(y_coords[-1] + 0.5 * dy),
        ]
        im = ax.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        if with_colorbar:
            fig.colorbar(im, ax=ax)

    def render_slide_2(self, figsize: Tuple[float, float] = (10.5, 4.9)) -> Tuple[Figure, str]:
        l_sig = len(self.sig_part2_curr)
        w_len = len(self.win_curr)
        fig = Figure(figsize=figsize, constrained_layout=True)
        ax_wave = fig.add_subplot(2, 2, 1)
        ax_slice_spec = fig.add_subplot(2, 2, 2)
        ax_windowed = fig.add_subplot(2, 2, 3)
        ax_spectrogram = fig.add_subplot(2, 2, 4)

        if l_sig == 0 or w_len == 0 or len(self.t_frames_curr) == 0:
            return fig, "No signal selected."

        win_ms_actual = 1000.0 * w_len / float(self.fs)
        max_possible_ms = 1000.0 * l_sig / float(self.fs)
        win_lbl = f"{win_ms_actual:.1f}" if win_ms_actual < 20.0 else f"{win_ms_actual:.0f}"

        frame_idx = int(np.argmin(np.abs(self.t_frames_curr - self.stft_tau_sec)))
        tau = float(self.t_frames_curr[frame_idx])

        half_w = w_len // 2
        center_sample = max(0, min(l_sig - 1, int(round(tau * self.fs))))
        raw_idx = np.arange(center_sample - half_w, center_sample - half_w + w_len)
        valid_mask = (raw_idx >= 0) & (raw_idx < l_sig)
        seg_raw = np.zeros(w_len, dtype=np.float64)
        seg_raw[valid_mask] = self.sig_part2_curr[raw_idx[valid_mask]]
        seg_win = seg_raw * self.win_curr
        t_win = raw_idx.astype(np.float64) / float(self.fs)

        peak_global = max(1.0, float(np.max(np.abs(self.sig_part2_curr))) * 1.05)

        ax_wave.plot(
            self.t_part2_curr,
            self.sig_part2_curr,
            color=(0.55, 0.55, 0.55),
            lw=0.9,
            label="Signal x(t)",
        )
        ax_wave.plot(
            t_win[valid_mask],
            seg_raw[valid_mask],
            color=(0.05, 0.30, 0.75),
            lw=1.2,
            label="Active Segment",
        )
        ax_wave.plot(
            t_win,
            self.win_curr * (0.9 * peak_global),
            color=(0.85, 0.30, 0.05),
            lw=2.0,
            label="Window w(t-τ)",
        )
        ax_wave.axvline(tau, linestyle="--", color="r", lw=1.2)
        ax_wave.grid(True, alpha=0.35)
        ax_wave.set_xlim(0.0, self.dur_part2_curr)
        ax_wave.set_ylim(-peak_global, peak_global)
        ax_wave.set_title(
            f"1. Signal x(t) with Sliding Hann Window (Width = {win_lbl} / {max_possible_ms:.0f} ms)"
        )
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.legend(loc="upper right", fontsize=8)
        _style_highlight(ax_wave, self.is_highlighted("2", "sig"))

        rel_ms = (t_win - tau) * 1000.0
        ax_windowed.plot(rel_ms, seg_raw, ":", color=(0.6, 0.6, 0.6), lw=1.0, label="Raw Segment")
        ax_windowed.plot(
            rel_ms,
            self.win_curr * float(np.max(np.abs(seg_raw)) + 0.05),
            "--",
            color=(0.85, 0.30, 0.05),
            lw=1.5,
            label="Hann Envelope",
        )
        ax_windowed.plot(
            rel_ms, seg_win, color=(0.05, 0.30, 0.75), lw=1.5, label="Windowed Signal"
        )
        ax_windowed.grid(True, alpha=0.35)
        half_span_ms = max(5.0, 500.0 * w_len / float(self.fs))
        ax_windowed.set_xlim(-half_span_ms, half_span_ms)
        ax_windowed.set_ylim(-peak_global, peak_global)
        ax_windowed.set_title(f"2. Isolated Windowed Segment x(t)·w(t - {tau:.3f} s)")
        ax_windowed.set_xlabel("Relative Time around τ (ms)")
        ax_windowed.set_ylabel("Amplitude")
        ax_windowed.legend(loc="upper right", fontsize=8)

        slice_mag_db = 20.0 * np.log10(np.abs(self.S_curr[:, frame_idx]) + 1e-5)
        ax_slice_spec.plot(self.f_hz_curr, slice_mag_db, color=(0.80, 0.20, 0.10), lw=1.5)
        ax_slice_spec.grid(True, alpha=0.35)
        ax_slice_spec.set_xlim(0.0, 4000.0)
        ax_slice_spec.set_ylim(-75.0, 30.0)
        ax_slice_spec.set_title(
            f"3. Local 1D FFT |X(τ={tau:.2f}s, f)| → Becomes Spectrogram Column #{frame_idx + 1}"
        )
        ax_slice_spec.set_xlabel("Frequency (Hz)")
        ax_slice_spec.set_ylabel("Magnitude (dB)")

        spec_db = 20.0 * np.log10(np.abs(self.S_curr) + 1e-5)
        self._plot_heatmap(
            fig,
            ax_spectrogram,
            self.t_frames_curr,
            self.f_hz_curr,
            spec_db,
            PARULA_CMAP,
            vmin=-70.0,
            vmax=20.0,
            with_colorbar=True,
        )
        ax_spectrogram.axvline(tau, linestyle="-", color="w", lw=2.2)
        ax_spectrogram.axvline(tau, linestyle="--", color="r", lw=1.5)
        ax_spectrogram.set_ylim(0.0, 4000.0)
        ax_spectrogram.set_xlim(0.0, self.dur_part2_curr)
        ax_spectrogram.set_title(
            f"4. 2D STFT Spectrogram — Window = {win_lbl} ms (Max = {max_possible_ms:.0f} ms)"
        )
        ax_spectrogram.set_xlabel("Time (s)")
        ax_spectrogram.set_ylabel("Frequency (Hz)")

        if win_ms_actual >= 0.95 * max_possible_ms:
            regime_str = "Full Signal Length Window (= Global FT)"
        elif win_ms_actual < 15.0:
            regime_str = "Wideband (Fine Time, Blurry Freq)"
        elif win_ms_actual > 300.0:
            regime_str = "Very Wide Window (High Freq Res, Blurry Time)"
        elif win_ms_actual > 60.0:
            regime_str = "Narrowband (Sharp Harmonics, Blurry Time)"
        else:
            regime_str = "Balanced Speech STFT"

        info_str = (
            f"Window: {win_lbl} / {max_possible_ms:.0f} ms | Δf ≈ {self.fs / w_len:.1f} Hz | "
            f"Frame {frame_idx + 1}/{len(self.t_frames_curr)} (τ = {tau:.2f} s) | Regime: {regime_str}"
        )
        return fig, info_str

    # ====================================================================
    # SLIDE 0 MIX VIEW & SLIDES 3a / 3b: IBM & IRM + BLIND A/B QUIZ
    # ====================================================================
    def recompute_mask_signals(
        self,
        lc_db: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> None:
        if lc_db is not None:
            self.ibm_lc_db = float(lc_db)
        if beta is not None:
            self.irm_beta = float(beta)

        sel_t = self.sel_target_idx
        sel_n = self.sel_noise_idx

        t_len = self.target_lengths[sel_t]
        self.t3_target = self.target_bank[sel_t][:t_len].copy()
        noise_full = self.noise_bank[sel_n]
        if len(noise_full) >= t_len:
            interferer = noise_full[:t_len]
        else:
            reps = int(np.ceil(t_len / float(len(noise_full))))
            interferer = np.tile(noise_full, reps)[:t_len]
        self.t3_duration = t_len / float(self.fs)

        gain = 10.0 ** (self.shared_gain_db / 20.0)
        scaled_noise = gain * interferer
        self.t0_noise_clip = scaled_noise.copy()
        self.t3_mixture = self.t3_target + scaled_noise

        w_len3 = 512
        hop3 = 128
        nfft3 = 1024
        win3 = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(w_len3) / float(w_len3 - 1))

        self.S3, self.t_frames3, self.f_hz3 = local_stft(
            self.t3_target, self.fs, win3, hop3, nfft3
        )
        self.N3, _, _ = local_stft(scaled_noise, self.fs, win3, hop3, nfft3)
        self.X3, _, _ = local_stft(self.t3_mixture, self.fs, win3, hop3, nfft3)

        target_pow = np.abs(self.S3) ** 2
        noise_pow = np.abs(self.N3) ** 2

        self.IBM = local_compute_mask(
            target_pow, noise_pow, "Ideal Binary Mask (IBM)", self.ibm_lc_db, self.irm_beta
        )
        self.IRM = local_compute_mask(
            target_pow, noise_pow, "Ideal Ratio Mask (IRM)", self.ibm_lc_db, self.irm_beta
        )

        self.Y_IBM = self.IBM * self.X3
        self.Y_IRM = self.IRM * self.X3

        self.t3_est_ibm = local_istft(self.Y_IBM, win3, hop3, nfft3, len(self.t3_mixture))
        self.t3_est_irm = local_istft(self.Y_IRM, win3, hop3, nfft3, len(self.t3_mixture))

        target_energy = float(np.sum(self.t3_target ** 2))
        self.in_snr_db = 10.0 * np.log10(
            target_energy / (float(np.sum((self.t3_mixture - self.t3_target) ** 2)) + EPS)
        )
        self.snr_ibm_db = 10.0 * np.log10(
            target_energy / (float(np.sum((self.t3_est_ibm - self.t3_target) ** 2)) + EPS)
        )
        self.snr_irm_db = 10.0 * np.log10(
            target_energy / (float(np.sum((self.t3_est_irm - self.t3_target) ** 2)) + EPS)
        )
        self._last_snr_ibm = self.snr_ibm_db
        self._last_snr_irm = self.snr_irm_db

        self.status_ibm_text = (
            f"Input SNR: {self.in_snr_db:.1f} dB  |  IBM Output SNR: {self.snr_ibm_db:.1f} dB  "
            f"(Gain: {self.snr_ibm_db - self.in_snr_db:+.1f} dB)"
        )
        self.status_irm_text = (
            f"Input SNR: {self.in_snr_db:.1f} dB  |  IRM Output SNR: {self.snr_irm_db:.1f} dB  "
            f"(Gain: {self.snr_irm_db - self.in_snr_db:+.1f} dB)"
        )

    def render_slide_0(self) -> Tuple[Figure, str]:
        sel_t = self.sel_target_idx
        sel_n = self.sel_noise_idx
        gain_db = self.shared_gain_db
        dur = len(self.t3_target) / float(self.fs)
        tt = np.arange(len(self.t3_target), dtype=np.float64) / float(self.fs)
        peak = max(
            0.3,
            float(np.max(np.abs(self.t3_target))),
            float(np.max(np.abs(self.t0_noise_clip))),
            float(np.max(np.abs(self.t3_mixture))),
        )
        y_lim = 1.08 * peak

        fig = Figure(figsize=(10.5, 4.4), constrained_layout=True)
        gs0 = fig.add_gridspec(2, 2)
        ax0_target = fig.add_subplot(gs0[0, 0])
        ax0_noise = fig.add_subplot(gs0[0, 1])
        ax0_mix = fig.add_subplot(gs0[1, :])

        ax0_target.plot(tt, self.t3_target, color=(0.05, 0.35, 0.75), lw=0.9)
        ax0_target.set_title(f"1. Active Sound s(t) — {self.target_names[sel_t]}")
        ax0_target.set_xlabel("Time (s)")
        ax0_target.set_ylabel("Amplitude")
        ax0_target.set_xlim(0.0, dur)
        ax0_target.set_ylim(-y_lim, y_lim)
        ax0_target.grid(True, alpha=0.35)
        _style_highlight(ax0_target, self.is_highlighted("0", "target"))

        ax0_noise.plot(tt, self.t0_noise_clip, color=(0.85, 0.30, 0.10), lw=0.9)
        ax0_noise.set_title(
            f"2. Interferer g·n(t) — {self.noise_names[sel_n]} ({gain_db:+.1f} dB)"
        )
        ax0_noise.set_xlabel("Time (s)")
        ax0_noise.set_ylabel("Amplitude")
        ax0_noise.set_xlim(0.0, dur)
        ax0_noise.set_ylim(-y_lim, y_lim)
        ax0_noise.grid(True, alpha=0.35)
        _style_highlight(ax0_noise, self.is_highlighted("0", "noise"))

        ax0_mix.plot(
            tt,
            self.t3_mixture,
            color=(0.12, 0.12, 0.15),
            lw=0.9,
            label="Mixture x(t) = s(t) + g·n(t)",
        )
        ax0_mix.plot(
            tt,
            self.t3_target,
            color=(0.05, 0.35, 0.75),
            alpha=0.35,
            lw=0.8,
            label="Clean Sound s(t) reference",
        )
        ax0_mix.set_title(
            f"3. Observed Mixture x(t) — Input SNR = {self.in_snr_db:+.1f} dB (Can we pull s(t) back out?)"
        )
        ax0_mix.set_xlabel("Time (s)")
        ax0_mix.set_ylabel("Amplitude")
        ax0_mix.set_xlim(0.0, dur)
        ax0_mix.set_ylim(-y_lim, y_lim)
        ax0_mix.grid(True, alpha=0.35)
        ax0_mix.legend(loc="upper right", fontsize=8)
        _style_highlight(ax0_mix, self.is_highlighted("0", "mix"))

        status = (
            f"Clip: {dur:.2f} s  |  Input SNR: {self.in_snr_db:+.1f} dB  |  "
            "Now step through Slides 1a → 3b!"
        )
        return fig, status

    def _plot_spec_axes(
        self,
        fig: Figure,
        ax,
        t_frames: np.ndarray,
        f_hz: np.ndarray,
        Z: np.ndarray,
        dur: float,
        title_str: str,
    ) -> None:
        self._plot_heatmap(
            fig,
            ax,
            t_frames,
            f_hz,
            20.0 * np.log10(np.abs(Z) + 1e-5),
            PARULA_CMAP,
            vmin=-70.0,
            vmax=15.0,
            with_colorbar=True,
        )
        ax.set_ylim(0.0, 4000.0)
        ax.set_xlim(0.0, dur)
        ax.set_title(title_str)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")

    def render_slide_3a(self) -> Figure:
        sel_t = self.sel_target_idx
        duration = self.t3_duration
        target_title = f"Clean Target Spectrogram |S| ({self.target_names[sel_t]})"
        mix_title = f"Mixture Spectrogram |X| (Input SNR = {self.in_snr_db:.1f} dB)"

        fig = Figure(figsize=(10.5, 4.9), constrained_layout=True)
        ax_target = fig.add_subplot(2, 2, 1)
        ax_mix = fig.add_subplot(2, 2, 2)
        ax_mask = fig.add_subplot(2, 2, 3)
        ax_est = fig.add_subplot(2, 2, 4)

        self._plot_spec_axes(
            fig, ax_target, self.t_frames3, self.f_hz3, self.S3, duration, target_title
        )
        self._plot_spec_axes(
            fig, ax_mix, self.t_frames3, self.f_hz3, self.X3, duration, mix_title
        )
        self._plot_spec_axes(
            fig,
            ax_est,
            self.t_frames3,
            self.f_hz3,
            self.Y_IBM,
            duration,
            f"IBM Separated Spectrogram |IBM · X| (Output SNR = {self.snr_ibm_db:.1f} dB)",
        )
        self._plot_heatmap(
            fig,
            ax_mask,
            self.t_frames3,
            self.f_hz3,
            self.IBM,
            IBM_BINARY_CMAP,
            vmin=0.0,
            vmax=1.0,
            with_colorbar=True,
        )
        ax_mask.set_ylim(0.0, 4000.0)
        ax_mask.set_xlim(0.0, duration)
        ax_mask.set_title(
            f"Ideal Binary Mask IBM ∈ {{0,1}} (LC = {self.ibm_lc_db:.1f} dB, "
            f"{100.0 * float(np.mean(self.IBM)):.1f}% bins kept)"
        )
        ax_mask.set_xlabel("Time (s)")
        ax_mask.set_ylabel("Frequency (Hz)")

        _style_highlight(ax_target, self.is_highlighted("3a", "target"))
        _style_highlight(ax_mix, self.is_highlighted("3a", "mix"))
        _style_highlight(ax_est, self.is_highlighted("3a", "est"))
        return fig

    def render_slide_3b(self) -> Figure:
        sel_t = self.sel_target_idx
        duration = self.t3_duration
        target_title = f"Clean Target Spectrogram |S| ({self.target_names[sel_t]})"
        mix_title = f"Mixture Spectrogram |X| (Input SNR = {self.in_snr_db:.1f} dB)"

        fig = Figure(figsize=(10.5, 4.7), constrained_layout=True)
        ax_target = fig.add_subplot(2, 2, 1)
        ax_mix = fig.add_subplot(2, 2, 2)
        ax_mask = fig.add_subplot(2, 2, 3)
        ax_est = fig.add_subplot(2, 2, 4)

        self._plot_spec_axes(
            fig, ax_target, self.t_frames3, self.f_hz3, self.S3, duration, target_title
        )
        self._plot_spec_axes(
            fig, ax_mix, self.t_frames3, self.f_hz3, self.X3, duration, mix_title
        )
        self._plot_spec_axes(
            fig,
            ax_est,
            self.t_frames3,
            self.f_hz3,
            self.Y_IRM,
            duration,
            f"IRM Separated Spectrogram |IRM · X| (Output SNR = {self.snr_irm_db:.1f} dB)",
        )
        self._plot_heatmap(
            fig,
            ax_mask,
            self.t_frames3,
            self.f_hz3,
            self.IRM,
            PARULA_CMAP,
            vmin=0.0,
            vmax=1.0,
            with_colorbar=True,
        )
        ax_mask.set_ylim(0.0, 4000.0)
        ax_mask.set_xlim(0.0, duration)
        ax_mask.set_title(
            f"Ideal Ratio Mask IRM ∈ [0,1] (β = {self.irm_beta:.2f}, "
            f"mean gain = {float(np.mean(self.IRM)):.2f})"
        )
        ax_mask.set_xlabel("Time (s)")
        ax_mask.set_ylabel("Frequency (Hz)")

        _style_highlight(ax_target, self.is_highlighted("3b", "target"))
        _style_highlight(ax_mix, self.is_highlighted("3b", "mix"))
        _style_highlight(ax_est, self.is_highlighted("3b", "est"))
        return fig

    def render_mask_panels(
        self, mode: str = "ibm", panel_figsize: Tuple[float, float] = (4.35, 2.25)
    ) -> List[Tuple[str, bytes, Optional[np.ndarray]]]:
        """Render the 4 mask-demo subplots individually as PNG bytes paired with audio."""
        sel_t = self.sel_target_idx
        duration = self.t3_duration
        is_ibm = mode.lower() == "ibm"

        def _fig_to_png(fig: Figure) -> bytes:
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=115)
            return buf.getvalue()

        # 1. Clean target spectrogram
        fig_s = Figure(figsize=panel_figsize, constrained_layout=True)
        ax_s = fig_s.add_subplot(1, 1, 1)
        self._plot_spec_axes(
            fig_s,
            ax_s,
            self.t_frames3,
            self.f_hz3,
            self.S3,
            duration,
            f"Clean Target |S| ({self.target_names[sel_t]})",
        )

        # 2. Noisy mixture spectrogram
        fig_x = Figure(figsize=panel_figsize, constrained_layout=True)
        ax_x = fig_x.add_subplot(1, 1, 1)
        self._plot_spec_axes(
            fig_x,
            ax_x,
            self.t_frames3,
            self.f_hz3,
            self.X3,
            duration,
            f"Mixture |X| (Input SNR = {self.in_snr_db:.1f} dB)",
        )

        # 3. Mask
        fig_m = Figure(figsize=panel_figsize, constrained_layout=True)
        ax_m = fig_m.add_subplot(1, 1, 1)
        if is_ibm:
            self._plot_heatmap(
                fig_m,
                ax_m,
                self.t_frames3,
                self.f_hz3,
                self.IBM,
                IBM_BINARY_CMAP,
                vmin=0.0,
                vmax=1.0,
                with_colorbar=True,
            )
            ax_m.set_title(
                f"IBM ∈ {{0,1}} (LC = {self.ibm_lc_db:.1f} dB, {100.0 * float(np.mean(self.IBM)):.1f}% kept)"
            )
        else:
            self._plot_heatmap(
                fig_m,
                ax_m,
                self.t_frames3,
                self.f_hz3,
                self.IRM,
                PARULA_CMAP,
                vmin=0.0,
                vmax=1.0,
                with_colorbar=True,
            )
            ax_m.set_title(
                f"IRM ∈ [0,1] (β = {self.irm_beta:.2f}, mean = {float(np.mean(self.IRM)):.2f})"
            )
        ax_m.set_ylim(0.0, 4000.0)
        ax_m.set_xlim(0.0, duration)
        ax_m.set_xlabel("Time (s)")
        ax_m.set_ylabel("Frequency (Hz)")

        # 4. Separated estimate spectrogram
        fig_e = Figure(figsize=panel_figsize, constrained_layout=True)
        ax_e = fig_e.add_subplot(1, 1, 1)
        if is_ibm:
            self._plot_spec_axes(
                fig_e,
                ax_e,
                self.t_frames3,
                self.f_hz3,
                self.Y_IBM,
                duration,
                f"IBM Separated |IBM · X| (Output SNR = {self.snr_ibm_db:.1f} dB)",
            )
            est_audio = self.t3_est_ibm
        else:
            self._plot_spec_axes(
                fig_e,
                ax_e,
                self.t_frames3,
                self.f_hz3,
                self.Y_IRM,
                duration,
                f"IRM Separated |IRM · X| (Output SNR = {self.snr_irm_db:.1f} dB)",
            )
            est_audio = self.t3_est_irm

        return [
            ("clean", _fig_to_png(fig_s), self.t3_target),
            ("mix", _fig_to_png(fig_x), self.t3_mixture),
            ("mask", _fig_to_png(fig_m), None),
            ("est", _fig_to_png(fig_e), est_audio),
        ]

    def reset_blind_quiz(self, reshuffle: bool = False) -> None:
        if reshuffle:
            self._quiz_order = (
                ("IBM", "IRM") if int(self._quiz_rng.integers(0, 2)) == 0 else ("IRM", "IBM")
            )
        self._quiz_revealed = False
        self.quiz_status_text = (
            "Blind A/B ready: play Mystery A & B on this mixture, vote, then click Reveal!"
        )

    def get_quiz_signal(self, slot_idx: int) -> np.ndarray:
        method = self._quiz_order[slot_idx]
        return self.t3_est_ibm if method == "IBM" else self.t3_est_irm

    def play_quiz_option(self, slot_idx: int) -> None:
        label = "A" if slot_idx == 0 else "B"
        sig = self.get_quiz_signal(slot_idx)
        self.play_signal(sig, highlight=None)
        if not self._quiz_revealed:
            self.quiz_status_text = (
                f"Playing Mystery {label}... (ask the room which sounds smoother/more natural)"
            )

    def reveal_blind_quiz(self) -> None:
        self._quiz_revealed = True
        a_m, b_m = self._quiz_order
        a_snr = self._last_snr_ibm if a_m == "IBM" else self._last_snr_irm
        b_snr = self._last_snr_ibm if b_m == "IBM" else self._last_snr_irm
        self.quiz_status_text = (
            f"REVEAL:  Mystery A = {a_m} ({a_snr:.1f} dB)   |   Mystery B = {b_m} ({b_snr:.1f} dB)"
        )

    # ====================================================================
    # SLIDE 4: LIVE MICROPHONE (IBM / IRM) — REAL-TIME STREAMING
    # ====================================================================
    def _format_mic_stopped_status(self) -> str:
        win_ms = 1000.0 * self.mic_win_len / float(self.fs)
        hop_ms = 1000.0 * self.mic_hop / float(self.fs)
        algo_ms = 1000.0 * (self.mic_win_len - self.mic_hop) / float(self.fs)
        return (
            f"Stopped (streaming OLA: {win_ms:.0f} ms win / {hop_ms:.0f} ms hop, "
            f"{algo_ms:.0f} ms DSP delay)."
        )

    def _reset_live_dsp_state(self) -> None:
        self._mic_target_buf = np.zeros(self.mic_win_len, dtype=np.float64)
        self._mic_noise_buf = np.zeros(self.mic_win_len, dtype=np.float64)
        self._mic_ola_buf = np.zeros(self.mic_win_len, dtype=np.float64)
        self._mic_ola_filt_buf = np.zeros(self.mic_win_len, dtype=np.float64)
        self._mic_norm_buf = np.zeros(self.mic_win_len, dtype=np.float64)
        self._mic_in_fifo = np.zeros(0, dtype=np.float64)
        self._mic_out_fifo = np.zeros(0, dtype=np.float64)
        self._zoom_live_fifo = np.zeros(0, dtype=np.float64)
        self._mic_fifo_primed = False
        self._mic_last_in_sample = 0.0

        self._vis_target = np.zeros(self.block_length, dtype=np.float64)
        self._vis_noise = np.zeros(self.block_length, dtype=np.float64)
        self._vis_mix = np.zeros(self.block_length, dtype=np.float64)
        self._vis_est = np.zeros(self.block_length, dtype=np.float64)
        self._vis_filt = np.zeros(self.block_length, dtype=np.float64)
        self._vis_n_frames = max(16, self.block_length // max(1, self.mic_hop))
        self._vis_mask = np.zeros(
            (max(1, self.mic_f_band_bins), self._vis_n_frames), dtype=np.float64
        )
        self._vis_noise_mask = np.ones(
            (max(1, self.mic_f_band_bins), self._vis_n_frames), dtype=np.float64
        )
        self._vis_dirty = False

    def sync_live_mic_params(
        self,
        mask_text: Optional[str] = None,
        noise_name: Optional[str] = None,
        play_mode: Optional[int] = None,
        noise_db: Optional[float] = None,
        thresh_db: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> None:
        if mask_text is not None:
            self._live_mask_text = str(mask_text)
            self._live_is_irm = "IRM" in self._live_mask_text
        if noise_name is not None and noise_name in self.noise_names:
            self._live_noise_idx = self.noise_names.index(noise_name)
        else:
            self._live_noise_idx = max(0, min(self._live_noise_idx, len(self.mic_noise_bank) - 1))
        if play_mode is not None:
            self._live_play_mode = int(play_mode)
        if noise_db is not None:
            self._live_noise_db = float(noise_db)
            self._live_noise_gain = float(10.0 ** (self._live_noise_db / 20.0))
        if thresh_db is not None:
            self._live_thresh_db = float(thresh_db)
        if beta is not None:
            self._live_beta = float(beta)

    def select_mic_output_mode(self, mode: int, play_if_stopped: bool = False) -> None:
        self._live_play_mode = int(mode)
        if play_if_stopped and self._mic_stream is None and self.mic_last_mixture.size > 0:
            sig_map = {
                1: self._vis_target,
                2: self.mic_last_mixture,
                3: self.mic_last_estimate,
                4: self.mic_last_filtered,
                5: self.mic_last_scaled_noise,
            }
            chosen = sig_map.get(int(mode))
            if chosen is not None and chosen.size > 0:
                self.play_signal(chosen)

    def set_mic_latency_preset(self, preset_label: str) -> None:
        match = next(
            (p for p in LIVE_MIC_LATENCY_PRESETS if p[0] == preset_label),
            None,
        )
        if match is None:
            return
        _, w_len, hop, nfft = match
        if (w_len, hop, nfft) == (self.mic_win_len, self.mic_hop, self.mic_nfft):
            return
        was_running = self._mic_stream is not None
        if was_running:
            self.stop_mic_demo()
        with self._mic_lock:
            self.mic_win_len = int(w_len)
            self.mic_hop = int(hop)
            self.mic_nfft = int(nfft)
            self.mic_win = 0.5 - 0.5 * np.cos(
                2.0 * np.pi * np.arange(self.mic_win_len, dtype=np.float64) / float(self.mic_win_len)
            )
            self.mic_win_sq = self.mic_win ** 2
            self.mic_f_hz = np.fft.rfftfreq(self.mic_nfft, d=1.0 / float(self.fs))
            self.mic_f_band_bins = int(np.count_nonzero(self.mic_f_hz <= 4000.0))
            self._reset_live_dsp_state()
        if was_running:
            self.start_mic_demo()
        else:
            self.mic_status_text = self._format_mic_stopped_status()

    def _step_live_mic_hop_unlocked(
        self, target_hop: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        H = self.mic_hop
        W = self.mic_win_len
        cur_noise = self.mic_noise_bank[self._live_noise_idx]
        n_len = len(cur_noise)
        idx0 = self.mic_noise_index % n_len
        if idx0 + H <= n_len:
            noise_hop = cur_noise[idx0 : idx0 + H]
        else:
            first_part = n_len - idx0
            noise_hop = np.concatenate((cur_noise[idx0:], cur_noise[: H - first_part]))
        self.mic_noise_index = (idx0 + H) % n_len

        scaled_noise_hop = self._live_noise_gain * noise_hop
        mix_hop_raw = target_hop + scaled_noise_hop

        self._mic_target_buf[:-H] = self._mic_target_buf[H:]
        self._mic_target_buf[-H:] = target_hop
        self._mic_noise_buf[:-H] = self._mic_noise_buf[H:]
        self._mic_noise_buf[-H:] = scaled_noise_hop

        S_frame = np.fft.rfft(self._mic_target_buf * self.mic_win, n=self.mic_nfft)
        N_frame = np.fft.rfft(self._mic_noise_buf * self.mic_win, n=self.mic_nfft)
        X_frame = S_frame + N_frame

        target_pow = S_frame.real * S_frame.real + S_frame.imag * S_frame.imag
        noise_pow = N_frame.real * N_frame.real + N_frame.imag * N_frame.imag
        if self._live_is_irm:
            mask_frame = np.power(
                target_pow / (target_pow + noise_pow + EPS), self._live_beta
            )
        else:
            local_snr_db = 10.0 * np.log10((target_pow + EPS) / (noise_pow + EPS))
            mask_frame = (local_snr_db >= self._live_thresh_db).astype(np.float64)
        noise_mask_frame = 1.0 - mask_frame

        est_frame = np.fft.irfft(mask_frame * X_frame, n=self.mic_nfft)[:W] * self.mic_win
        filt_frame = (self._mic_target_buf + self._mic_noise_buf) * self.mic_win_sq - est_frame

        self._mic_ola_buf += est_frame
        self._mic_ola_filt_buf += filt_frame
        self._mic_norm_buf += self.mic_win_sq

        denom = np.maximum(self._mic_norm_buf[:H], 1e-3)
        est_hop = (self._mic_ola_buf[:H] / denom).copy()
        filt_hop = (self._mic_ola_filt_buf[:H] / denom).copy()

        self._mic_ola_buf[:-H] = self._mic_ola_buf[H:]
        self._mic_ola_buf[-H:] = 0.0
        self._mic_ola_filt_buf[:-H] = self._mic_ola_filt_buf[H:]
        self._mic_ola_filt_buf[-H:] = 0.0
        self._mic_norm_buf[:-H] = self._mic_norm_buf[H:]
        self._mic_norm_buf[-H:] = 0.0

        self._vis_target[:-H] = self._vis_target[H:]
        self._vis_target[-H:] = target_hop
        self._vis_noise[:-H] = self._vis_noise[H:]
        self._vis_noise[-H:] = scaled_noise_hop
        self._vis_mix[:-H] = self._vis_mix[H:]
        self._vis_mix[-H:] = mix_hop_raw
        self._vis_est[:-H] = self._vis_est[H:]
        self._vis_est[-H:] = est_hop
        self._vis_filt[:-H] = self._vis_filt[H:]
        self._vis_filt[-H:] = filt_hop

        self._vis_mask[:, :-1] = self._vis_mask[:, 1:]
        self._vis_mask[:, -1] = mask_frame[: self.mic_f_band_bins]
        self._vis_noise_mask[:, :-1] = self._vis_noise_mask[:, 1:]
        self._vis_noise_mask[:, -1] = noise_mask_frame[: self.mic_f_band_bins]
        self._vis_dirty = True

        play_mode = self._live_play_mode
        if play_mode == 1:
            out_hop = target_hop
        elif play_mode == 2:
            out_hop = mix_hop_raw
        elif play_mode == 4:
            out_hop = filt_hop
        elif play_mode == 5:
            out_hop = scaled_noise_hop
        else:
            out_hop = est_hop

        return scaled_noise_hop, mix_hop_raw, est_hop, filt_hop, out_hop, mask_frame

    def _append_mic_input_with_drift_guard_unlocked(self, chunk: np.ndarray) -> None:
        self._mic_in_fifo = np.concatenate((self._mic_in_fifo, chunk))
        target_cushion = max(256, 3 * self.mic_hop)
        max_fifo = max(960, 10 * self.mic_hop)
        if not self._mic_fifo_primed and len(self._mic_in_fifo) >= target_cushion:
            self._mic_fifo_primed = True
        if len(self._mic_in_fifo) > max_fifo:
            keep = target_cushion + self.mic_hop
            xf = min(self.mic_hop, len(self._mic_in_fifo) - keep)
            if xf >= 8:
                alpha = np.linspace(0.0, 1.0, xf, dtype=np.float64)
                tail_merged = (
                    (1.0 - alpha) * self._mic_in_fifo[:xf]
                    + alpha * self._mic_in_fifo[-keep : -keep + xf]
                )
                self._mic_in_fifo = np.concatenate(
                    (tail_merged, self._mic_in_fifo[-keep + xf :])
                )
            else:
                self._mic_in_fifo = self._mic_in_fifo[-keep:]

    def _produce_live_output_frames_unlocked(
        self, n_frames: int, require_primed: bool = False
    ) -> np.ndarray:
        H = self.mic_hop
        while len(self._mic_out_fifo) < n_frames:
            avail = len(self._mic_in_fifo)
            if require_primed and not self._mic_fifo_primed:
                decay = np.exp(-np.arange(1, H + 1, dtype=np.float64) / 8.0)
                target_hop = self._mic_last_in_sample * decay
                self._mic_last_in_sample = float(target_hop[-1])
            elif avail >= H:
                target_hop = self._mic_in_fifo[:H].copy()
                self._mic_in_fifo = self._mic_in_fifo[H:]
                self._mic_last_in_sample = float(target_hop[-1])
            elif avail > 0:
                target_hop = np.empty(H, dtype=np.float64)
                target_hop[:avail] = self._mic_in_fifo
                self._mic_last_in_sample = float(self._mic_in_fifo[-1])
                self._mic_in_fifo = np.zeros(0, dtype=np.float64)
                if require_primed:
                    self._mic_fifo_primed = False
                rem = H - avail
                decay = np.exp(-np.arange(1, rem + 1, dtype=np.float64) / 8.0)
                target_hop[avail:] = self._mic_last_in_sample * decay
                self._mic_last_in_sample = float(target_hop[-1])
            else:
                if require_primed:
                    self._mic_fifo_primed = False
                decay = np.exp(-np.arange(1, H + 1, dtype=np.float64) / 8.0)
                target_hop = self._mic_last_in_sample * decay
                self._mic_last_in_sample = float(target_hop[-1])

            _, _, _, _, out_hop, _ = self._step_live_mic_hop_unlocked(target_hop)
            out_hop_clipped = np.clip(out_hop, -1.0, 1.0)
            if abs(self._mic_out_sr - float(self.fs)) >= 1.0:
                out_hop_primary = resample_audio_1d(
                    out_hop_clipped, float(self.fs), self._mic_out_sr
                )
            else:
                out_hop_primary = out_hop_clipped
            self._mic_out_fifo = np.concatenate((self._mic_out_fifo, out_hop_primary))

            if self._mic_zoom_active:
                if abs(self._mic_zoom_sr - float(self.fs)) >= 1.0:
                    out_hop_zoom = resample_audio_1d(
                        out_hop_clipped, float(self.fs), self._mic_zoom_sr
                    )
                else:
                    out_hop_zoom = out_hop_clipped
                self._zoom_live_fifo = np.concatenate((self._zoom_live_fifo, out_hop_zoom))
                max_zoom_fifo = max(int(0.15 * self._mic_zoom_sr), 16 * len(out_hop_zoom))
                if len(self._zoom_live_fifo) > max_zoom_fifo:
                    self._zoom_live_fifo = self._zoom_live_fifo[-8 * len(out_hop_zoom) :]

        out_chunk = self._mic_out_fifo[:n_frames]
        self._mic_out_fifo = self._mic_out_fifo[n_frames:]
        return out_chunk

    def _mic_duplex_callback(
        self, indata: np.ndarray, outdata: np.ndarray, frames: int, _time_info, _status
    ) -> None:
        in_chunk = np.asarray(indata[:, 0], dtype=np.float64)
        with self._mic_lock:
            self._append_mic_input_with_drift_guard_unlocked(in_chunk)
            out_chunk = self._produce_live_output_frames_unlocked(frames, require_primed=False)
        outdata[:] = out_chunk.astype(np.float32)[:, None]

    def _mic_audio_callback(self, indata: np.ndarray, _frames: int, _time_info, _status) -> None:
        chunk = np.asarray(indata[:, 0], dtype=np.float64)
        with self._mic_lock:
            self._append_mic_input_with_drift_guard_unlocked(chunk)

    def _mic_output_callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        with self._mic_lock:
            out_chunk = self._produce_live_output_frames_unlocked(frames, require_primed=True)
        outdata[:] = out_chunk.astype(np.float32)[:, None]

    def _mic_zoom_output_callback(
        self, outdata: np.ndarray, frames: int, _time_info, _status
    ) -> None:
        with self._mic_lock:
            avail = len(self._zoom_live_fifo)
            if avail >= frames:
                out_chunk = self._zoom_live_fifo[:frames].copy()
                self._zoom_live_fifo = self._zoom_live_fifo[frames:]
            elif avail > 0:
                out_chunk = np.pad(self._zoom_live_fifo, (0, frames - avail))
                self._zoom_live_fifo = np.zeros(0, dtype=np.float64)
            else:
                out_chunk = np.zeros(frames, dtype=np.float64)
        outdata[:] = out_chunk.astype(np.float32)[:, None]

    def _open_zoom_live_mirror_stream(self) -> Optional[sd.OutputStream]:
        zoom_dev = self._find_zoom_output_device()
        if (
            not self.zoom_share_enabled
            or zoom_dev is None
            or self.sel_out == zoom_dev.id
        ):
            self._mic_zoom_active = False
            return None

        n_ch = max(1, min(2, int(zoom_dev.max_output_channels or 2)))
        def_sr = float(zoom_dev.default_samplerate or 48000.0)
        candidate_srs = [def_sr]
        if abs(def_sr - float(self.fs)) >= 1.0:
            candidate_srs.append(float(self.fs))

        for target_sr in candidate_srs:
            try:
                blk = max(128, int(round(self.mic_hop * target_sr / float(self.fs))))
                with self._mic_lock:
                    self._mic_zoom_sr = target_sr
                    self._zoom_live_fifo = np.zeros(0, dtype=np.float64)
                    self._mic_zoom_active = True
                z_stream = sd.OutputStream(
                    samplerate=target_sr,
                    blocksize=blk,
                    device=zoom_dev.id,
                    channels=n_ch,
                    dtype="float32",
                    callback=self._mic_zoom_output_callback,
                )
                z_stream.start()
                return z_stream
            except Exception:
                continue
        self._mic_zoom_active = False
        return None

    def start_mic_demo(self) -> None:
        if self._mic_stream is not None:
            return
        self.stop_audio_playback()

        def _open_streams(
            in_dev_id: int, out_dev_id: int
        ) -> Tuple[object, Optional[sd.OutputStream]]:
            out_dev_info = self._get_output_device_info(out_dev_id)
            out_ch = (
                2
                if (out_dev_info is None or int(out_dev_info.max_output_channels or 2) >= 2)
                else 1
            )
            is_virtual_out = out_dev_info is not None and "zoom" in out_dev_info.name.lower()
            if (
                out_dev_info is not None
                and abs(float(out_dev_info.default_samplerate) - float(self.fs)) >= 1.0
            ):
                def_sr = float(out_dev_info.default_samplerate)
                candidate_out_srs = (
                    [def_sr, float(self.fs)] if is_virtual_out else [float(self.fs), def_sr]
                )
            else:
                candidate_out_srs = [float(self.fs)]

            for target_out_sr in candidate_out_srs:
                try:
                    in_kwargs = {
                        "samplerate": self.fs,
                        "blocksize": self.mic_hop,
                        "channels": 1,
                        "dtype": "float32",
                        "latency": "low",
                        "callback": self._mic_audio_callback,
                    }
                    if in_dev_id >= 0:
                        in_kwargs["device"] = in_dev_id
                    in_stream = sd.InputStream(**in_kwargs)

                    out_blk = max(64, int(round(self.mic_hop * target_out_sr / float(self.fs))))
                    self._mic_out_sr = target_out_sr
                    out_kwargs = {
                        "samplerate": target_out_sr,
                        "blocksize": out_blk,
                        "channels": out_ch,
                        "dtype": "float32",
                        "callback": self._mic_output_callback,
                    }
                    if not is_virtual_out:
                        out_kwargs["latency"] = "low"
                    if out_dev_id >= 0:
                        out_kwargs["device"] = out_dev_id
                    try:
                        out_stream = sd.OutputStream(**out_kwargs)
                    except Exception:
                        in_stream.close()
                        raise

                    in_stream.start()
                    out_stream.start()
                    return in_stream, out_stream
                except Exception:
                    continue

            self._mic_out_sr = float(self.fs)
            duplex_kwargs = {
                "samplerate": self.fs,
                "blocksize": self.mic_hop,
                "channels": (1, out_ch),
                "dtype": "float32",
                "latency": "low",
                "callback": self._mic_duplex_callback,
            }
            if in_dev_id >= 0 and out_dev_id >= 0:
                duplex_kwargs["device"] = (in_dev_id, out_dev_id)
            elif in_dev_id >= 0:
                duplex_kwargs["device"] = (in_dev_id, None)
            elif out_dev_id >= 0:
                duplex_kwargs["device"] = (None, out_dev_id)
            duplex_stream = sd.Stream(**duplex_kwargs)
            duplex_stream.start()
            return duplex_stream, None

        try:
            with self._mic_lock:
                self._mic_buffer = np.zeros(0, dtype=np.float64)
                self.mic_noise_index = 0
                self._mic_out_sr = float(self.fs)
                self._mic_zoom_active = False
                self._reset_live_dsp_state()
            self._mic_stream, self._mic_out_stream = _open_streams(self.sel_in, self.sel_out)
            self._mic_zoom_stream = self._open_zoom_live_mirror_stream()
            self.mic_status_text = f"Streaming live ({self._live_mask_text})..."
        except Exception as err:
            self._mic_stream = None
            self._mic_out_stream = None
            self._mic_zoom_stream = None
            self._mic_zoom_active = False
            self.mic_status_text = f"Could not start live stream: {err}"

    def stop_mic_demo(self) -> None:
        self._mic_zoom_active = False
        if self._mic_zoom_stream is not None:
            try:
                self._mic_zoom_stream.stop()
                self._mic_zoom_stream.close()
            except Exception:
                pass
            self._mic_zoom_stream = None
        if self._mic_out_stream is not None:
            try:
                self._mic_out_stream.stop()
                self._mic_out_stream.close()
            except Exception:
                pass
            self._mic_out_stream = None
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None
        with self._mic_lock:
            self._mic_buffer = np.zeros(0, dtype=np.float64)
            self._mic_in_fifo = np.zeros(0, dtype=np.float64)
            self._mic_out_fifo = np.zeros(0, dtype=np.float64)
            self._zoom_live_fifo = np.zeros(0, dtype=np.float64)
        self.mic_status_text = self._format_mic_stopped_status()

    def process_mic_samples(self, target_blk: np.ndarray, play_output: bool = True) -> None:
        """Process a target sample buffer through the streaming hop-by-hop OLA pipeline."""
        try:
            target_arr = np.asarray(target_blk, dtype=np.float64).ravel()
            n_total = len(target_arr)
            if n_total == 0:
                return

            H = self.mic_hop
            n_hops = (n_total + H - 1) // H
            padded_len = n_hops * H
            if padded_len > n_total:
                target_padded = np.pad(target_arr, (0, padded_len - n_total))
            else:
                target_padded = target_arr

            scaled_noise_hops: List[np.ndarray] = []
            mix_hops: List[np.ndarray] = []
            est_hops: List[np.ndarray] = []
            filt_hops: List[np.ndarray] = []
            out_hops: List[np.ndarray] = []

            with self._mic_lock:
                if self._mic_stream is None:
                    self._reset_live_dsp_state()
                for h_idx in range(n_hops):
                    t_hop = target_padded[h_idx * H : (h_idx + 1) * H]
                    sn_hop, mix_hop, est_hop, filt_hop, out_hop, _ = (
                        self._step_live_mic_hop_unlocked(t_hop)
                    )
                    scaled_noise_hops.append(sn_hop)
                    mix_hops.append(mix_hop)
                    est_hops.append(est_hop)
                    filt_hops.append(filt_hop)
                    out_hops.append(out_hop)

                self.mic_last_scaled_noise = np.concatenate(scaled_noise_hops)[:n_total]
                self.mic_last_mixture = np.concatenate(mix_hops)[:n_total]
                self.mic_last_estimate = np.concatenate(est_hops)[:n_total]
                self.mic_last_filtered = np.concatenate(filt_hops)[:n_total]
                out_blk = np.concatenate(out_hops)[:n_total]

            if play_output and self._mic_stream is None:
                self.play_signal(out_blk)
        except Exception as err:
            self.stop_mic_demo()
            self.mic_status_text = f"Stopped: {err}"

    def render_slide_4(self) -> Tuple[Figure, str]:
        with self._mic_lock:
            target_blk = self._vis_target.copy()
            scaled_noise = self._vis_noise.copy()
            mixture = self._vis_mix.copy()
            estimate = self._vis_est.copy()
            filtered = self._vis_filt.copy()
            mask_m = self._vis_mask.copy()
            noise_mask_m = self._vis_noise_mask.copy()
            self._vis_dirty = False

        target_rms = float(np.sqrt(np.mean(target_blk ** 2)))
        scaled_noise_rms = float(np.sqrt(np.mean(scaled_noise ** 2)))
        target_db_str = (
            f"{20.0 * np.log10(target_rms):.1f} dBFS"
            if target_rms >= 1e-5
            else "< -100 dBFS"
        )
        raw_snr_db = 20.0 * np.log10(max(target_rms, 1e-9) / max(scaled_noise_rms, 1e-9))
        if raw_snr_db < -40.0:
            snr_str = "< -40 dB"
        elif raw_snr_db > 40.0:
            snr_str = "> +40 dB"
        else:
            snr_str = f"{raw_snr_db:+.1f} dB"

        peak_amp = max(
            float(np.max(np.abs(target_blk))),
            float(np.max(np.abs(scaled_noise))),
            float(np.max(np.abs(mixture))),
            float(np.max(np.abs(estimate))),
            float(np.max(np.abs(filtered))),
        )
        y_lim = max(0.25, 1.1 * peak_amp)

        is_irm = self._live_is_irm
        beta_val = self._live_beta
        noise_level_db = self._live_noise_db
        play_mode = self._live_play_mode
        t_axis = np.arange(self.block_length, dtype=np.float64) / float(self.fs)
        ds = slice(None, None, 8)
        t_ds = t_axis[ds]

        mean_target_mask = float(np.mean(mask_m))
        mean_noise_mask = float(np.mean(noise_mask_m))

        if is_irm:
            target_mask_title = (
                f"2a. Target Mask IRM (β={beta_val:.2f}, mean={mean_target_mask:.2f})"
            )
            noise_mask_title = f"2b. Noise Mask 1 - IRM (mean={mean_noise_mask:.2f})"
            target_mask_cmap = PARULA_CMAP
            noise_mask_cmap = PARULA_CMAP
            mask_tag = "IRM"
        else:
            target_mask_title = f"2a. Target Mask IBM ({100.0 * mean_target_mask:.1f}% bins kept)"
            noise_mask_title = (
                f"2b. Noise Mask 1 - IBM ({100.0 * mean_noise_mask:.1f}% bins filtered)"
            )
            target_mask_cmap = IBM_BINARY_CMAP
            noise_mask_cmap = IBM_NOISE_BINARY_CMAP
            mask_tag = "IBM"

        def _title_with_play_badge(panel_modes: Sequence[int], base_title: str) -> str:
            if play_mode in panel_modes:
                badge = "▶ [PLAYING MIX] " if play_mode == 2 else "▶ [PLAYING] "
                return f"{badge}{base_title}"
            return base_title

        fig = Figure(figsize=(10.5, 4.9), constrained_layout=True)
        ax_mic_target = fig.add_subplot(3, 2, 1)
        ax_mic_noise = fig.add_subplot(3, 2, 2)
        ax_mic_mask = fig.add_subplot(3, 2, 3)
        ax_mic_noise_mask = fig.add_subplot(3, 2, 4)
        ax_mic_estimate = fig.add_subplot(3, 2, 5)
        ax_mic_filtered = fig.add_subplot(3, 2, 6)

        ax_mic_target.plot(t_ds, target_blk[ds], color=(0.05, 0.35, 0.75), lw=1.0)
        ax_mic_target.set_title(
            _title_with_play_badge((1, 2), f"1a. Microphone Input s(t) ({target_db_str})")
        )
        ax_mic_target.set_ylabel("Amplitude")
        ax_mic_target.set_xlim(0.0, self.block_duration)
        ax_mic_target.set_ylim(-y_lim, y_lim)
        ax_mic_target.grid(True, alpha=0.35)

        ax_mic_noise.plot(t_ds, scaled_noise[ds], color=(0.85, 0.30, 0.10), lw=1.0)
        ax_mic_noise.set_title(
            _title_with_play_badge(
                (5, 2), f"1b. Injected Noise g·n(t) ({noise_level_db:.1f} dBFS, SNR {snr_str})"
            )
        )
        ax_mic_noise.set_ylabel("Amplitude")
        ax_mic_noise.set_xlim(0.0, self.block_duration)
        ax_mic_noise.set_ylim(-y_lim, y_lim)
        ax_mic_noise.grid(True, alpha=0.35)

        ax_mic_mask.imshow(
            mask_m,
            aspect="auto",
            origin="lower",
            extent=[0.0, self.block_duration, 0.0, 4000.0],
            cmap=target_mask_cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        ax_mic_mask.set_ylim(0.0, 4000.0)
        ax_mic_mask.set_xlim(0.0, self.block_duration)
        ax_mic_mask.set_title(target_mask_title)
        ax_mic_mask.set_ylabel("Freq (Hz)")

        ax_mic_noise_mask.imshow(
            noise_mask_m,
            aspect="auto",
            origin="lower",
            extent=[0.0, self.block_duration, 0.0, 4000.0],
            cmap=noise_mask_cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        ax_mic_noise_mask.set_ylim(0.0, 4000.0)
        ax_mic_noise_mask.set_xlim(0.0, self.block_duration)
        ax_mic_noise_mask.set_title(noise_mask_title)
        ax_mic_noise_mask.set_ylabel("Freq (Hz)")

        ax_mic_estimate.plot(t_ds, estimate[ds], color=(0.05, 0.55, 0.25), lw=1.0)
        ax_mic_estimate.set_title(
            _title_with_play_badge((3,), f"3a. De-noised Mixture ŝ(t) ({mask_tag} Kept)")
        )
        ax_mic_estimate.set_xlabel("Time (s)")
        ax_mic_estimate.set_ylabel("Amplitude")
        ax_mic_estimate.set_xlim(0.0, self.block_duration)
        ax_mic_estimate.set_ylim(-y_lim, y_lim)
        ax_mic_estimate.grid(True, alpha=0.35)

        ax_mic_filtered.plot(t_ds, filtered[ds], color=(0.55, 0.15, 0.70), lw=1.0)
        ax_mic_filtered.set_title(
            _title_with_play_badge((4,), f"3b. Filtered-Out Signal n̂(t) ({mask_tag} Removed)")
        )
        ax_mic_filtered.set_xlabel("Time (s)")
        ax_mic_filtered.set_ylabel("Amplitude")
        ax_mic_filtered.set_xlim(0.0, self.block_duration)
        ax_mic_filtered.set_ylim(-y_lim, y_lim)
        ax_mic_filtered.grid(True, alpha=0.35)

        all_axes = (
            ax_mic_target,
            ax_mic_noise,
            ax_mic_mask,
            ax_mic_noise_mask,
            ax_mic_estimate,
            ax_mic_filtered,
        )
        for ax in all_axes:
            for spine in ax.spines.values():
                spine.set_edgecolor("#94A3B8")
                spine.set_linewidth(0.8)

        if play_mode == 1:
            _style_highlight(ax_mic_target, True, "#0D47A1", 2.8)
        elif play_mode == 5:
            _style_highlight(ax_mic_noise, True, "#D9480F", 2.8)
        elif play_mode == 2:
            _style_highlight(ax_mic_target, True, "#0D47A1", 2.5)
            _style_highlight(ax_mic_noise, True, "#D9480F", 2.5)
        elif play_mode == 4:
            _style_highlight(ax_mic_filtered, True, "#7E22CE", 2.8)
            _style_highlight(ax_mic_noise_mask, True, "#7E22CE", 1.8)
        else:
            _style_highlight(ax_mic_estimate, True, "#15803D", 2.8)
            _style_highlight(ax_mic_mask, True, "#15803D", 1.8)

        mode_labels = {
            1: "1a. Mic Input",
            2: "1a+1b. Noisy Mixture",
            3: "3a. De-noised Mixture",
            4: "3b. Filtered-Out Signal",
            5: "1b. Injected Noise",
        }
        out_label = mode_labels.get(play_mode, "3a. De-noised Mixture")
        hop_ms = 1000.0 * self.mic_hop / float(self.fs)
        algo_ms = 1000.0 * (self.mic_win_len - self.mic_hop) / float(self.fs)

        if self._mic_stream is not None:
            status = (
                f"LIVE STREAMING [{out_label}] | SNR {snr_str} | "
                f"{hop_ms:.0f} ms hop ({algo_ms:.0f} ms DSP delay)"
            )
        elif self.mic_last_mixture.size > 0:
            status = (
                f"Buffered Block [{out_label}] | SNR {snr_str} | "
                f"{hop_ms:.0f} ms hop ({algo_ms:.0f} ms DSP delay)"
            )
        else:
            status = self._format_mic_stopped_status()
        self.mic_status_text = status
        return fig, status


def run_self_test() -> int:
    """Run headless verification across DSP, assets, recording slots, and all 7 Marimo slides."""
    import json

    eng = SpeechSeparationEngine(enable_audio=False)
    assert len(eng.target_bank) == 8, f"Expected 8 base targets, got {len(eng.target_bank)}"
    assert len(eng.noise_bank) == 5, f"Expected 5 base noises, got {len(eng.noise_bank)}"

    # Verify STFT / ISTFT exact COLA reconstruction fidelity
    w_len = 512
    hop = 128
    nfft = 1024
    win_hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(w_len) / float(w_len - 1))
    Z, _, _ = local_stft(eng.t3_target, eng.fs, win_hann, hop, nfft)
    recon = local_istft(Z, win_hann, hop, nfft, len(eng.t3_target))
    err = float(np.max(np.abs(recon[w_len:-w_len] - eng.t3_target[w_len:-w_len])))
    assert err < 1e-10, f"ISTFT reconstruction error too high: {err}"

    # Verify Slide 0 recording injection, auto-trim, cross-slide propagation, and save/load
    silence = np.zeros(int(0.4 * eng.fs), dtype=np.float64)
    rec_speech_body = local_synth_speech(1.2, eng.fs)
    raw_rec_speech = np.concatenate([silence, rec_speech_body, silence])
    rng = np.random.default_rng(123)
    raw_rec_noise = 0.4 * rng.standard_normal(int(2.0 * eng.fs))
    t_whistle = np.arange(int(1.0 * eng.fs), dtype=np.float64) / float(eng.fs)
    raw_rec_extra = 0.6 * np.sin(2.0 * np.pi * 620.0 * t_whistle)

    assert eng.inject_recorded_slot("target", raw_rec_speech, auto_trim=True)
    assert eng.inject_recorded_slot("noise", raw_rec_noise, auto_trim=True)
    assert eng.inject_recorded_slot("extra", raw_rec_extra, auto_trim=True)
    assert len(eng.target_bank) == 10 and len(eng.noise_bank) == 7

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        assert eng.save_recorded_take(tmp_dir) == 3
        eng.clear_recorded_slots()
        assert len(eng.target_bank) == 8 and len(eng.noise_bank) == 5
        assert eng.load_recorded_take(tmp_dir) == 3
        assert len(eng.target_bank) == 10 and len(eng.noise_bank) == 7

    # Exercise Slide 1b time-reversal invariance
    eng.apply_tab1b_preset("mixture")
    eng.compute_ft_signals(eng.ft_active_mask, eng.probe_freq_hz, eng.shift_times_sec, True)
    eng.render_slide_1b()
    assert eng.last_rev_spec_max_diff < 1e-12

    # Exercise Slide 4 streaming OLA pipeline
    fake_mic = local_synth_speech(eng.block_duration, eng.fs)[: eng.block_length]
    eng.process_mic_samples(fake_mic, play_output=False)
    delay_samples = eng.mic_win_len - eng.mic_hop
    reconstructed_mix = (eng.mic_last_estimate + eng.mic_last_filtered)[eng.mic_win_len :]
    aligned_mix = eng.mic_last_mixture[
        eng.mic_win_len - delay_samples : len(eng.mic_last_mixture) - delay_samples
    ]
    assert np.allclose(reconstructed_mix, aligned_mix, atol=1e-12)

    # Verify Marimo notebook execution and 7-slide Reveal.js layout alignment
    import present_speech_separation_slides as slides

    outputs, _ = slides.app.run()
    layout_path = (
        Path(__file__).resolve().parent
        / "layouts"
        / "present_speech_separation_slides.slides.json"
    )
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    cells_cfg = layout["data"]["cells"]
    assert len(outputs) == len(cells_cfg) == 15
    slide_outputs = [out for out, cfg in zip(outputs, cells_cfg) if cfg["type"] == "slide"]
    assert len(slide_outputs) == 7 and all(out is not None for out in slide_outputs)

    print(
        "MARIMO SLIDES SELF-TEST PASSED:",
        f"slides={len(slide_outputs)},",
        f"targets={len(eng.target_names)} ({eng.target_names[:4]}...),",
        f"noises={len(eng.noise_names)},",
        f"ISTFT interior max err={err:.2e},",
        f"rev_spec_diff={eng.last_rev_spec_max_diff:.2e},",
        f"Slide3a='{eng.status_ibm_text}',",
        f"Slide3b='{eng.status_irm_text}'",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
