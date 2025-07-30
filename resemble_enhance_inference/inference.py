import os
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch.nn.utils.parametrize import remove_parametrizations
from torchaudio.functional import resample
from torchaudio.transforms import MelSpectrogram as TorchMelSpectrogram

from resemble_enhance_inference.denoiser import Denoiser
from resemble_enhance_inference.enhancer import Enhancer
from resemble_enhance_inference.hparams import HParams, HParamsEnhancer


@torch.inference_mode()
def inference_chunk(
    model: Denoiser | Enhancer,
    audio: torch.Tensor,
    device: torch.device,
    sr: int = 44100,
    npad: int = 441,
) -> torch.Tensor:
    assert model.hp.wav_rate == sr, f"Expected {model.hp.wav_rate} Hz, got {sr} Hz"
    assert audio.dim() == 1, f"Expected 1D waveform, got {audio.dim()}D"

    length = audio.shape[-1]
    audio = audio.to(device)

    abs_max = audio.abs().max().clamp(min=1e-7)

    audio = audio / abs_max  # Normalize
    audio = F.pad(audio, (0, npad))

    audio = model(audio[None])[0]  # (T,)
    audio = audio[:length]  # Trim padding
    audio = audio * abs_max  # Unnormalize

    return audio.to(torch.device("cpu"))


def compute_corr(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    fftx = torch.fft.fft(x)
    ffty = torch.fft.fft(y)
    prod = fftx * ffty.conj()
    return torch.fft.ifft(prod).abs()


def compute_offset(
    chunk1: torch.Tensor,
    chunk2: torch.Tensor,
    sr: int = 44100,
):
    """
    Args:
        chunk1: (T,)
        chunk2: (T,)
    Returns:
        offset: int, offset in samples such that chunk1 ~= chunk2.roll(-offset)
    """
    hop_length = sr // 200  # 5 ms
    win_length = hop_length * 4  # 20 ms
    n_fft = 2 ** (win_length - 1).bit_length()
    n_mels = 80

    mel_fn = TorchMelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=sr // 2,
    )

    spec1 = mel_fn(chunk1).log1p()
    spec2 = mel_fn(chunk2).log1p()

    corr = compute_corr(spec1, spec2)  # (F, T)
    corr = corr.mean(dim=0)  # (T,)

    argmax = corr.argmax().item()

    if argmax > len(corr) // 2:
        argmax -= len(corr)

    offset = -argmax * hop_length

    return offset


def merge_chunks(
    chunks: list[torch.Tensor],
    chunk_length: int,
    hop_length: int,
    sr: int = 44100,
    length: int = None,
):
    signal_length = (len(chunks) - 1) * hop_length + chunk_length
    overlap_length = chunk_length - hop_length
    signal = torch.zeros(signal_length, device=chunks[0].device)

    fadein = torch.linspace(0, 1, overlap_length, device=chunks[0].device)
    fadein = torch.cat([fadein, torch.ones(hop_length, device=chunks[0].device)])
    fadeout = torch.linspace(1, 0, overlap_length, device=chunks[0].device)
    fadeout = torch.cat([torch.ones(hop_length, device=chunks[0].device), fadeout])

    for i, chunk in enumerate(chunks):
        start = i * hop_length
        end = start + chunk_length

        if len(chunk) < chunk_length:
            chunk = F.pad(chunk, (0, chunk_length - len(chunk)))

        if i > 0:
            pre_region = chunks[i - 1][-overlap_length:]
            cur_region = chunk[:overlap_length]
            offset = compute_offset(pre_region, cur_region, sr)
            start -= offset
            end -= offset

        if i == 0:
            chunk = chunk * fadeout
        elif i == len(chunks) - 1:
            chunk = chunk * fadein
        else:
            chunk = chunk * fadein * fadeout

        signal[start:end] += chunk[: len(signal[start:end])]

    signal = signal[:length]

    return signal


def inference(
    model: Denoiser | Enhancer,
    device: torch.device,
    audio: torch.Tensor,
    sr: int,
    sr_out: int | None = None,
    chunk_seconds: float = 30.0,
    overlap_seconds: float = 1.0,
):
    for _, module in model.named_modules():
        try:
            remove_parametrizations(module, "weight")
        except Exception:
            pass

    hp: HParams = model.hp

    audio = resample(
        audio,
        orig_freq=sr,
        new_freq=hp.wav_rate,
        lowpass_filter_width=64,
        rolloff=0.9475937167399596,
        resampling_method="sinc_interp_kaiser",
        beta=14.769656459379492,
    )

    original_sr = sr
    sr = hp.wav_rate

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    chunk_length = int(sr * chunk_seconds)
    overlap_length = int(sr * overlap_seconds)
    hop_length = chunk_length - overlap_length

    chunks = []
    for start in range(0, audio.shape[-1], hop_length):
        end = start + chunk_length
        chunks.append(
            inference_chunk(model=model, audio=audio[start:end], sr=sr, device=device)
        )

    audio = merge_chunks(
        chunks=chunks,
        chunk_length=chunk_length,
        hop_length=hop_length,
        sr=sr,
        length=audio.shape[-1],
    )

    if sr_out is None:
        sr_out = original_sr

    if original_sr != sr:
        audio = resample(
            audio,
            orig_freq=sr,
            new_freq=original_sr,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )

        sr = original_sr

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return audio, sr


def download(
    cache_dir: Path | str | None = None,
):
    RUN_NAME = "enhancer_stage2"
    BASE_URL = "https://huggingface.co/ResembleAI/resemble-enhance/resolve/main"

    if cache_dir is None:
        cache_dir = (
            os.getenv("HF_HOME", Path.home() / ".cache" / "models") / "resemble_enhance"
        )
        cache_dir = cache_dir / RUN_NAME

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    relpaths = [
        "hparams.yaml",
        "ds/G/latest",
        "ds/G/default/mp_rank_00_model_states.pt",
    ]

    for relpath in relpaths:
        path = cache_dir / relpath
        if path.exists():
            continue

        url = f"{BASE_URL}/{RUN_NAME}/{relpath}?download=true"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path))

    return cache_dir


def load_enhancer(
    cache_dir: Path | str | None = None,
    device: torch.device | None = None,
) -> tuple[Enhancer, torch.device]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = download(cache_dir)
    path = cache_dir / "ds" / "G" / "default" / "mp_rank_00_model_states.pt"
    state_dict = torch.load(path, map_location="cpu")["module"]

    enhancer = Enhancer(HParamsEnhancer.load(cache_dir))
    enhancer.load_state_dict(state_dict)
    enhancer.eval()
    enhancer.to(device)

    return enhancer, device


def load_denoiser(
    cache_dir: Path | str | None = None,
    device: torch.device | None = None,
) -> tuple[Denoiser, torch.device]:
    enhancer, device = load_enhancer(
        cache_dir=cache_dir,
        device=device,
    )

    return enhancer.denoiser, device


@torch.inference_mode()
def denoise(
    audio: torch.Tensor,
    sr: int,
    sr_out: int | None = None,
    device: torch.device | None = None,
    cache_dir: Path | str | None = None,
) -> tuple[torch.Tensor, int]:
    denoiser, device = load_denoiser(cache_dir)

    return inference(
        model=denoiser,
        device=device,
        audio=audio,
        sr=sr,
        sr_out=sr_out,
    )


@torch.inference_mode()
def enhance(
    audio: torch.Tensor,
    sr: int,
    sr_out: int | None = None,
    nfe: int = 32,
    solver: Literal["midpoint", "rk4", "euler"] = "midpoint",
    lambd: float = 0.5,
    tau: float = 0.5,
    device: torch.device | None = None,
    cache_dir: Path | str | None = None,
) -> tuple[torch.Tensor, int]:
    enhancer, device = load_enhancer(
        cache_dir=cache_dir,
        device=device,
    )

    enhancer.configurate_(
        nfe=nfe,
        solver=solver,
        lambd=lambd,
        tau=tau,
    )

    return inference(
        model=enhancer,
        audio=audio,
        sr=sr,
        sr_out=sr_out,
        device=device,
    )
