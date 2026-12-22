"""Audio processor: speech to text with whisper-base (ONNX, quantized), numpy only around it.

    load_pcm(path, lim, deadline) -> (int16 mono 16 kHz, warnings)      WAV by the standard library,
                                                                        others via ffmpeg / afconvert
    log_mel(window) -> (80, 3000) float32                               Whisper's feature extractor
    Transcriber.transcribe_pcm(pcm, language, lim, deadline) -> Extraction   30 s windows, greedy

Windows are decoded without timestamp tokens; a window's own time span is the locator
("00:30-01:00"). Guards: silent windows are skipped before the encoder; the no-speech probability of
the first decoding step, the mean log probability, a compression-ratio test and a repeated n-gram test
drop or trim what whisper hallucinates on silence, noise and music.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
import wave
import zlib
from pathlib import Path

import numpy as np

from archive.errors import FileError, FileLimitError, ProcessorUnavailable
from archive.files import runtime
from archive.files.base import Deadline, Extraction, Segment, clean_line
from archive.files.limits import DEFAULT, Limits

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 80
WINDOW = 30 * SR
MAX_TOKENS = 200
SILENCE_RMS = 0.0025  # a window quieter than this (float scale) is not sent to the model
NO_SPEECH_P = 0.6
MIN_AVG_LOGPROB = -1.0
MAX_COMPRESSION = 2.4


# ----------------------------------------------------------------- loading
def _wav_pcm(path: Path, lim: Limits) -> np.ndarray | None:
    """Mono 16 kHz int16 samples of a PCM WAV file, or None if the file needs a converter."""
    try:
        with wave.open(str(path), "rb") as w:
            ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if sr <= 0 or n / sr > lim.max_audio_seconds * 1.02 or n * ch * sw > lim.max_pcm_bytes * 4:
                raise FileLimitError(f"the WAV lasts {n / max(sr, 1):.0f} s; the limit is {lim.max_audio_seconds} s")
            raw = w.readframes(n)
    except (wave.Error, EOFError):
        return None
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.int16) - 128) << 8
    elif sw == 2:
        x = np.frombuffer(raw[: len(raw) // 2 * 2], "<i2")
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8)[: len(raw) // 3 * 3].reshape(-1, 3)
        x = ((b[:, 2].astype(np.int32) << 16 | b[:, 1].astype(np.int32) << 8 | b[:, 0].astype(np.int32)) << 8 >> 16).astype(np.int16)
    elif sw == 4:
        x = (np.frombuffer(raw[: len(raw) // 4 * 4], "<i4") >> 16).astype(np.int16)
    else:
        return None
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).astype(np.int32).mean(1).astype(np.int16)
    if sr != SR:
        x = resample(x, sr)
    return x


def resample(x: np.ndarray, sr: int) -> np.ndarray:
    """Plain resampling to 16 kHz for a WAV that no converter handled: box averaging when
    downsampling (a crude low-pass), linear interpolation otherwise."""
    f = x.astype(np.float32)
    if sr > SR:
        k = max(1, int(round(sr / SR)))
        f = f[: len(f) // k * k].reshape(-1, k).mean(1)
        sr = sr / k
    n = int(len(f) * SR / sr)
    if n <= 0:
        return np.zeros(0, np.int16)
    t = np.arange(n) * (sr / SR)
    return np.interp(t, np.arange(len(f)), f).astype(np.int16)


def find_converter() -> tuple[str, str] | None:
    for name in ("ffmpeg", "afconvert"):
        p = shutil.which(name)
        if p:
            return name, p
    return None


def _run_ffmpeg(exe: str, path: Path, lim: Limits, deadline: Deadline | None) -> np.ndarray:
    cmd = [exe, "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", str(path), "-vn", "-sn",
           "-ac", "1", "-ar", str(SR), "-t", str(lim.max_audio_seconds), "-f", "s16le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, shell=False)
    buf = bytearray()
    try:
        end = time.monotonic() + lim.convert_seconds
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            if len(buf) > lim.max_pcm_bytes:
                raise FileLimitError("the decoded audio is larger than the limit; refused")
            if time.monotonic() > end:
                raise FileLimitError("audio conversion took longer than the time limit")
            if deadline is not None:
                deadline.check("audio conversion")
        proc.wait(timeout=10)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        if proc.stdout:
            proc.stdout.close()
    if proc.returncode != 0 or len(buf) < 2:
        raise FileError("ffmpeg could not read an audio stream from the file")
    return np.frombuffer(bytes(buf[: len(buf) // 2 * 2]), "<i2").copy()


def _run_afconvert(exe: str, path: Path, lim: Limits) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="archive-audio-") as d:
        out = Path(d) / "a.wav"
        try:
            r = subprocess.run([exe, "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(path), str(out)],
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=lim.convert_seconds, shell=False)
        except subprocess.TimeoutExpired as exc:
            raise FileLimitError("audio conversion took longer than the time limit") from exc
        if r.returncode != 0 or not out.exists():
            raise FileError("afconvert could not read the audio")
        pcm = _wav_pcm(out, lim)
        if pcm is None:
            raise FileError("afconvert produced an unreadable file")
        return pcm


def load_pcm(path: str | Path, lim: Limits = DEFAULT, deadline: Deadline | None = None) -> tuple[np.ndarray, list[str]]:
    """Mono 16 kHz int16 samples and warnings. Raises FileError when no converter can read it."""
    p = Path(path).resolve()
    warn: list[str] = []
    x = _wav_pcm(p, lim)
    if x is None:
        conv = find_converter()
        if conv is None:
            raise ProcessorUnavailable(
                "this audio format needs ffmpeg or (macOS) afconvert, and neither was found on PATH; "
                "install ffmpeg or convert the file to WAV")
        x = _run_ffmpeg(conv[1], p, lim, deadline) if conv[0] == "ffmpeg" else _run_afconvert(conv[1], p, lim)
    if len(x) / SR > lim.max_audio_seconds:
        x = x[: lim.max_audio_seconds * SR]
        warn.append(f"ses {lim.max_audio_seconds // 60} dakikaya kısaltıldı (sınır)")
    return x, warn


# ---------------------------------------------------------------- features
def _hz_to_mel(f):
    f = np.asarray(f, np.float64)
    log_step = np.log(6.4) / 27.0
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / log_step, f / (200.0 / 3))


def _mel_to_hz(m):
    m = np.asarray(m, np.float64)
    log_step = np.log(6.4) / 27.0
    return np.where(m >= 15.0, 1000.0 * np.exp(log_step * (m - 15.0)), m * (200.0 / 3))


_FB: np.ndarray | None = None
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def mel_filters() -> np.ndarray:
    """(80, 201) Slaney-scale, Slaney-normalised triangular filters (as transformers builds them)."""
    global _FB
    if _FB is not None:
        return _FB
    n_freq = N_FFT // 2 + 1
    freqs = np.linspace(0, SR / 2, n_freq)
    pts = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(SR / 2), N_MELS + 2))
    diff = np.diff(pts)
    slopes = pts[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up)) * (2.0 / (pts[2 : N_MELS + 2] - pts[:N_MELS]))[None, :]
    _FB = fb.T.astype(np.float32)
    return _FB


def log_mel(x: np.ndarray) -> np.ndarray:
    """Log-mel spectrogram of up to 30 s of float32 samples in [-1, 1], zero padded to 30 s: (80, 3000)."""
    w = np.zeros(WINDOW, np.float32)
    w[: min(len(x), WINDOW)] = x[:WINDOW]
    pad = np.pad(w, (N_FFT // 2, N_FFT // 2), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(pad, N_FFT)[::HOP][:-1] * _WIN
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).astype(np.float32)  # (3000, 201)
    mel = mel_filters() @ power.T
    logs = np.log10(np.maximum(mel, 1e-10))
    logs = np.maximum(logs, logs.max() - 8.0)
    return ((logs + 4.0) / 4.0).astype(np.float32)


# ------------------------------------------------------------------ decoder
def compression_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(b) / max(1, len(zlib.compress(b)))


def trim_repeats(ids: list[int], max_n: int = 8, times: int = 4) -> list[int]:
    """Cut a token list where one short n-gram repeats `times` times in a row."""
    for n in range(1, max_n + 1):
        for i in range(0, len(ids) - n * times + 1):
            blk = ids[i : i + n]
            if all(ids[i + k * n : i + (k + 1) * n] == blk for k in range(1, times)):
                return ids[: i + n]
    return ids


class Transcriber:
    def __init__(self, base: Path | None = None) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ProcessorUnavailable("speech to text needs the tokenizers package: pip install tokenizers") from exc
        base = runtime.model_dir("whisper-base") if base is None else base
        self.enc = runtime.session(base / "onnx/encoder_model_quantized.onnx")
        self.dec = runtime.session(base / "onnx/decoder_model_merged_quantized.onnx")
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        gc = json.loads((base / "generation_config.json").read_text(encoding="utf-8"))
        pc = json.loads((base / "preprocessor_config.json").read_text(encoding="utf-8"))
        if pc.get("feature_size") != N_MELS or pc.get("sampling_rate") != SR:
            raise FileError("whisper preprocessor_config.json does not match 80 mel bins at 16 kHz")
        self.sot = gc["decoder_start_token_id"]
        self.eos = gc["eos_token_id"]
        self.langs = {k.strip("<|>"): v for k, v in gc["lang_to_id"].items()}
        self.transcribe = gc["task_to_id"]["transcribe"]
        self.no_ts = gc["no_timestamps_token_id"]
        self.suppress = np.array(gc.get("suppress_tokens", []), np.int64)
        self.begin_suppress = np.array(gc.get("begin_suppress_tokens", []), np.int64)
        self.nospeech = self.tok.token_to_id("<|nocaptions|>")
        self.layers = sum(1 for i in self.dec.get_inputs() if i.name.endswith(".decoder.key"))
        self.lock = threading.Lock()

    def _step(self, ids: np.ndarray, hidden: np.ndarray, past: dict | None):
        feed: dict = {"input_ids": ids, "encoder_hidden_states": hidden}
        use = past is not None
        for i in range(self.layers):
            for part in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
                name = f"past_key_values.{i}.{part}"
                feed[name] = past[name] if use else np.zeros((1, 8, 0, 64), np.float32)
        feed["use_cache_branch"] = np.array([use], dtype=bool)
        outs = self.dec.run(None, feed)
        names = [o.name for o in self.dec.get_outputs()]
        new = {}
        for n, v in zip(names[1:], outs[1:], strict=True):
            key = n.replace("present.", "past_key_values.")
            new[key] = past[key] if (past is not None and ".encoder." in n) else v  # cross keys never change
        return outs[0][0, -1], new

    def detect_language(self, hidden: np.ndarray) -> tuple[str, float, float]:
        """(language code, its probability among languages, no-speech probability) from the first step."""
        logits, _ = self._step(np.array([[self.sot]], np.int64), hidden, None)
        ids = np.array(list(self.langs.values()))
        lp = logits[ids] - np.logaddexp.reduce(logits[ids])
        k = int(np.argmax(lp))
        full = logits - np.logaddexp.reduce(logits)
        ns = float(np.exp(full[self.nospeech])) if self.nospeech is not None else 0.0
        return list(self.langs)[k], float(np.exp(lp[k])), ns

    def decode_window(self, hidden: np.ndarray, lang: str) -> tuple[str, float, float]:
        """Greedy decoding of one window: (text, mean log probability, no-speech probability)."""
        prompt = [self.sot, self.langs[lang], self.transcribe, self.no_ts]
        logits, past = self._step(np.array([prompt], np.int64), hidden, None)
        out: list[int] = []
        lps: list[float] = []
        for step in range(MAX_TOKENS):
            lg = logits.astype(np.float64).copy()
            lg[self.suppress] = -np.inf
            if step == 0:
                lg[self.begin_suppress] = -np.inf
            lg[self.sot :] = -np.inf  # only text tokens and the end token stay
            lp = lg - np.logaddexp.reduce(lg)
            tok = int(np.argmax(lg))
            if tok == self.eos:
                break
            out.append(tok)
            lps.append(float(lp[tok]))
            if len(out) >= 12 and trim_repeats(out) != out:
                out = trim_repeats(out)
                break
            logits, past = self._step(np.array([[tok]], np.int64), hidden, past)
        text = self.tok.decode(out, skip_special_tokens=True).strip()
        return text, (float(np.mean(lps)) if lps else 0.0), 0.0

    def transcribe_pcm(self, pcm: np.ndarray, language: str, lim: Limits = DEFAULT,
                       deadline: Deadline | None = None) -> Extraction:
        out = Extraction(info={"seconds": round(len(pcm) / SR, 1)})
        lang = None if language in ("auto", "") else language
        if lang is not None and lang not in self.langs:
            raise FileError(f"files_audio_language {lang!r} is not a whisper language code")
        skipped = dropped = 0
        pinned = None
        found: dict[str, int] = {}
        with self.lock:
            for start in range(0, max(len(pcm), 1), WINDOW):
                if deadline is not None:
                    deadline.check("transcription")
                chunk = pcm[start : start + WINDOW]
                if len(chunk) < SR // 2:
                    break
                x = chunk.astype(np.float32) / 32768.0
                if float(np.sqrt(np.mean(x * x))) < SILENCE_RMS:
                    skipped += 1
                    continue
                hidden = self.enc.run(None, {"input_features": log_mel(x)[None]})[0]
                ns = 0.0
                if lang is None:
                    use, prob, ns = self.detect_language(hidden)
                    if prob >= 0.6:
                        pinned = use  # the later windows of this file keep a confident language
                    elif pinned is not None:
                        use = pinned
                else:
                    use = lang
                text, avg, _ = self.decode_window(hidden, use)
                if not text or (ns > NO_SPEECH_P and avg < MIN_AVG_LOGPROB) or avg < MIN_AVG_LOGPROB - 0.5 \
                        or compression_ratio(text) > MAX_COMPRESSION:
                    dropped += 1
                    continue
                found[use] = found.get(use, 0) + 1
                end = min(len(pcm), start + WINDOW)
                out.segments.append(Segment(f"{_ts(start / SR)}-{_ts(end / SR)}", clean_line(text)))
        out.info.update(silent_windows=skipped, dropped_windows=dropped, languages=found)
        if dropped:
            out.warnings.append(f"{dropped} pencerede güvenilir konuşma bulunamadı")
        return out


def _ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


_T: Transcriber | None = None
_TL = threading.Lock()


def transcriber() -> Transcriber:
    global _T
    with _TL:
        if _T is None:
            _T = Transcriber()
        return _T


def extract_audio(path: str | Path, language: str = "auto", lim: Limits = DEFAULT,
                  deadline: Deadline | None = None) -> Extraction:
    pcm, warn = load_pcm(path, lim, deadline)
    ex = transcriber().transcribe_pcm(pcm, language, lim, deadline)
    ex.warnings = warn + ex.warnings
    return ex
