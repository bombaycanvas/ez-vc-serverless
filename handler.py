"""EZ-VC RunPod Serverless handler.

Cold start (once per worker):
  - Loads XEUS + KMeans + BigVGAN vocoder + EZ-VC F5-TTS checkpoint.
  - ~30-60 s on A100, ~60-90 s on RTX 4090.

Per request:
  - Decodes source + reference base64 wavs.
  - Extracts XEUS units for both.
  - Runs EZ-VC inference.
  - Returns base64-encoded 16 kHz mono WAV.

Tunable knobs are exposed via the request body — defaults match the finalized notebook config
(NFE=32, CFG=2.5, SWAY=-1.0, SPEED=1.0, TARGET_REF_SEC=20.0).
"""

import os

# Persist HF cache to RunPod network volume (mounted at /runpod-volume).
# Falls back to a writable in-container path if no volume is attached.
os.environ.setdefault(
    "HF_HOME",
    "/runpod-volume/hf_cache" if os.path.isdir("/runpod-volume") else "/root/.cache/huggingface",
)

import base64
import io
import re
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# CRITICAL: chdir BEFORE importing f5_tts.infer.utils_xeus — that module opens
# "xeus/char_map.json" via a relative path at import time.
INFER_DIR = "/app/ez-vc/src/f5_tts/infer"
os.chdir(INFER_DIR)
sys.path.insert(0, str(Path(INFER_DIR).parents[2]))

import runpod  # noqa: E402
from cached_path import cached_path  # noqa: E402
from hydra.utils import get_class  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from f5_tts.infer.utils_infer import (  # noqa: E402
    cross_fade_duration as DEFAULT_CROSS_FADE,
    fix_duration as DEFAULT_FIX_DUR,
    infer_process,
    load_model,
    load_vocoder,
    target_rms as DEFAULT_RMS,
)
from f5_tts.infer.utils_xeus import ApplyKmeans, extract_units, load_xeus_model  # noqa: E402

# ----------------------------------------------------------------------------
# One-time model load (cold start)
# ----------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[init] device={DEVICE}", flush=True)
if DEVICE == "cuda":
    print(f"[init] gpu={torch.cuda.get_device_name(0)}", flush=True)

# Where to fetch the EZ-VC checkpoint + vocab + kmeans.
# Default to the public SPRINGLab repo. Set EZ_VC_HF_REPO env var on the endpoint
# if you want to pull from your own re-uploaded copy.
HF_REPO = os.environ.get("EZ_VC_HF_REPO", "SPRINGLab/EZ-VC")
print(f"[init] EZ_VC_HF_REPO={HF_REPO}", flush=True)

CKPT_FILE = str(cached_path(f"hf://{HF_REPO}/model_2700000.safetensors"))
VOCAB_FILE = str(cached_path(f"hf://{HF_REPO}/vocab.txt"))
print(f"[init] ckpt loaded: {CKPT_FILE}", flush=True)

xeus_model = load_xeus_model(DEVICE).eval()
apply_kmeans = ApplyKmeans(DEVICE)
print("[init] xeus + kmeans ready", flush=True)

vocoder = load_vocoder(vocoder_name="bigvgan", device=DEVICE)
print("[init] bigvgan vocoder ready", flush=True)

model_cfg = OmegaConf.load("../configs/F5TTS_Base_EZ-VC.yaml")
model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
ema_model = load_model(
    model_cls,
    model_cfg.model.arch,
    CKPT_FILE,
    mel_spec_type="bigvgan",
    vocab_file=VOCAB_FILE,
    device=DEVICE,
)
print("[init] ez-vc f5-tts model ready — handler armed", flush=True)


# ----------------------------------------------------------------------------
# Request helpers
# ----------------------------------------------------------------------------
def _b64_to_tmpwav(b64_str: str) -> str:
    raw = base64.b64decode(b64_str)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(raw)
    tmp.flush()
    tmp.close()
    return tmp.name


def _audio_to_b64(arr: np.ndarray, sr: int = 16000) -> str:
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _run_inference(
    ref_audio_path: str,
    ref_units: str,
    src_units: str,
    nfe: int,
    cfg_strength: float,
    sway: float,
    speed: float,
    rms: float,
    cross_fade: float,
    fix_dur,
) -> np.ndarray:
    segments = []
    for chunk in re.split(r"(?=\[\w+\])", src_units):
        text = re.sub(r"\[(\w+)\]", "", chunk).strip()
        audio_segment, _, _ = infer_process(
            ref_audio_path,
            ref_units,
            text,
            ema_model,
            vocoder,
            mel_spec_type="bigvgan",
            target_rms=rms,
            cross_fade_duration=cross_fade,
            nfe_step=nfe,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway,
            speed=speed,
            fix_duration=fix_dur,
            device=DEVICE,
        )
        segments.append(audio_segment)
    if not segments:
        return None
    return np.concatenate(segments)


# ----------------------------------------------------------------------------
# RunPod entrypoint
# ----------------------------------------------------------------------------
def handler(event):
    try:
        payload = event.get("input") or {}

        if "src_audio_b64" not in payload or "ref_audio_b64" not in payload:
            return {
                "error": "Missing required fields. Expected: src_audio_b64, ref_audio_b64 (base64 WAV).",
            }

        nfe = int(payload.get("nfe", 32))
        cfg_strength = float(payload.get("cfg", 2.5))
        sway = float(payload.get("sway", -1.0))
        speed = float(payload.get("speed", 1.0))
        rms = float(payload.get("rms", DEFAULT_RMS))
        cross_fade = float(payload.get("cross_fade", DEFAULT_CROSS_FADE))
        fix_dur_raw = payload.get("fix_duration", DEFAULT_FIX_DUR)
        fix_dur = float(fix_dur_raw) if fix_dur_raw is not None else None

        # sway range guard — torchdiffeq breaks if sway < -1.0 (timesteps not strictly increasing).
        if sway < -1.0 or sway > 0.0:
            return {"error": f"sway out of range: got {sway}, must be in (-1.0, 0]"}

        src_path = _b64_to_tmpwav(payload["src_audio_b64"])
        ref_path = _b64_to_tmpwav(payload["ref_audio_b64"])

        try:
            ref_units = extract_units(ref_path, xeus_model, apply_kmeans, DEVICE)
            src_units = extract_units(src_path, xeus_model, apply_kmeans, DEVICE)

            gen = _run_inference(
                ref_audio_path=ref_path,
                ref_units=ref_units,
                src_units=src_units,
                nfe=nfe,
                cfg_strength=cfg_strength,
                sway=sway,
                speed=speed,
                rms=rms,
                cross_fade=cross_fade,
                fix_dur=fix_dur,
            )
            if gen is None:
                return {"error": "Inference produced no output segments."}

            return {
                "audio_b64": _audio_to_b64(gen, sr=16000),
                "sr": 16000,
                "duration_s": float(len(gen) / 16000.0),
                "params": {
                    "nfe": nfe,
                    "cfg": cfg_strength,
                    "sway": sway,
                    "speed": speed,
                },
            }
        finally:
            for p in (src_path, ref_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    except Exception as exc:
        return {"error": str(exc), "traceback": traceback.format_exc()}


runpod.serverless.start({"handler": handler})
