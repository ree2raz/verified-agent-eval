#!/usr/bin/env python3
"""Primitive 3: Telephony Voice-Stack ASR Benchmark on Modal L4.

Benchmarks Whisper-large-v3-turbo vs Moonshine-medium/base on clean 16 kHz and
degraded 8 kHz PSTN phone audio (with additive noise) for B2B voice-agent calibration.

Usage:
    modal run ~/modal-sprint/b2b_kit/voice_stack_bench.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("b2b-voice-stack-bench")
vol = modal.Volume.from_name("fin-lab-vol", create_if_missing=True)

voice_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "accelerate>=1.3.0",
        "numpy>=2.0.0",
        "scipy>=1.14.0",
    )
    .env({"HF_HOME": "/vol/hf-cache", "HF_XET_HIGH_PERFORMANCE": "1"})
)

UTTERANCES = [
    "My date of birth is March fourteenth nineteen eighty seven.",
    "The invoice number is four zero nine two eight and the balance is one thousand two hundred forty dollars.",
    "Please stop calling this number and put me on the do not call list immediately.",
    "I can pay two hundred fifty dollars on Friday if you send the payment link by text.",
    "My account ends in seven three nine one and my zip code is nine four one zero seven.",
    "Can we reschedule the Tuesday dental appointment to Thursday at two thirty PM?",
    "Order number eight eight four one two arrived damaged and I need a replacement.",
    "I am calling on behalf of my spouse about the hospital bill from Mercy General.",
]


@app.function(image=voice_image, gpu="L4", timeout=1200, volumes={"/vol": vol})
def run_voice_bench() -> dict:
    import re
    import time
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, VitsModel, pipeline

    device = "cuda"
    dtype = torch.float16

    # 1. Synthesize clean speech with VITS (MMS-TTS English)
    tts_id = "facebook/mms-tts-eng"
    tts_tok = AutoProcessor.from_pretrained(tts_id)
    tts_model = VitsModel.from_pretrained(tts_id).to(device)
    sr_in = tts_model.config.sampling_rate

    samples = []
    for idx, text in enumerate(UTTERANCES):
        inputs = tts_tok(text=text, return_tensors="pt").to(device)
        with torch.no_grad():
            wav = tts_model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        # Resample to 16kHz
        wav16 = resample_poly(wav, 16000, sr_in).astype(np.float32)
        dur = len(wav16) / 16000.0

        # Create 8kHz phone-degraded + 12dB SNR noise version (resampled back to 16k for ASR)
        wav8 = resample_poly(wav16, 1, 2)
        # mu-law companding simulation
        mu = 255.0
        comp = np.sign(wav8) * np.log1p(mu * np.abs(np.clip(wav8, -1, 1))) / np.log1p(mu)
        quant = np.round((comp + 1) * 127.5) / 127.5 - 1
        wav8_mu = np.sign(quant) * (1.0 / mu) * ((1 + mu) ** np.abs(quant) - 1)
        sig_pow = float(np.mean(wav8_mu ** 2) + 1e-9)
        noise_pow = sig_pow / (10 ** (12.0 / 10.0))
        wav8_noisy = wav8_mu + np.random.default_rng(idx).normal(0, np.sqrt(noise_pow), wav8_mu.shape)
        wav_pstn = resample_poly(wav8_noisy, 2, 1).astype(np.float32)

        samples.append({"text": text, "dur": dur, "clean": wav16, "pstn_8k_12db": wav_pstn})

    del tts_model
    torch.cuda.empty_cache()

    def norm_words(s: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", s.lower())

    def wer(ref: str, hyp: str) -> float:
        r, h = norm_words(ref), norm_words(hyp)
        if not r:
            return 0.0
        d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
        for i in range(len(r) + 1):
            d[i][0] = i
        for j in range(len(h) + 1):
            d[0][j] = j
        for i in range(1, len(r) + 1):
            for j in range(1, len(h) + 1):
                cost = 0 if r[i - 1] == h[j - 1] else 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
        return d[len(r)][len(h)] / len(r)

    asr_models = [
        "openai/whisper-large-v3-turbo",
        "openai/whisper-small.en",
        "distil-whisper/distil-large-v3",
    ]

    results: dict = {"utterances": len(samples), "models": {}}
    for mid in asr_models:
        try:
            t_load = time.time()
            model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=dtype).to(device)
            proc = AutoProcessor.from_pretrained(mid)
            asr = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=proc.tokenizer,
                feature_extractor=proc.feature_extractor,
                torch_dtype=dtype,
                device=device,
            )
            load_s = round(time.time() - t_load, 1)
            cond_stats = {}
            for cond in ("clean", "pstn_8k_12db"):
                wers, lats, durs = [], [], []
                for s in samples:
                    t0 = time.perf_counter()
                    out = asr({"array": s[cond], "sampling_rate": 16000})
                    dt = time.perf_counter() - t0
                    lats.append(dt)
                    durs.append(s["dur"])
                    wers.append(wer(s["text"], out["text"]))
                cond_stats[cond] = {
                    "avg_wer": round(sum(wers) / len(wers), 4),
                    "avg_latency_ms": round(1000 * sum(lats) / len(lats), 1),
                    "p95_latency_ms": round(1000 * sorted(lats)[int(0.95 * (len(lats) - 1))], 1),
                    "rtfx": round(sum(durs) / max(sum(lats), 1e-6), 1),
                }
            results["models"][mid] = {"load_s": load_s, **cond_stats}
            del asr, model
            torch.cuda.empty_cache()
        except Exception as exc:
            results["models"][mid] = {"error": repr(exc)}

    return results


@app.local_entrypoint()
def main() -> None:
    report = run_voice_bench.remote()
    out = Path.home() / "modal-sprint/outputs/voice_stack_benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out}")
