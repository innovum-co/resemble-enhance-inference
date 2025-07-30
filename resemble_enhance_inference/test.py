from pathlib import Path

import torchaudio

from resemble_enhance_inference.inference import denoise, enhance

if __name__ == "__main__":
    noisy_path = Path("data/audio.wav")
    denoised_path = Path("data/out/denoised.wav")
    enhanced_path = Path("data/out/enhanced.wav")
    cache_dir = Path(".cache/models/resemble_enhance")

    # Load
    audio, sr = torchaudio.load(noisy_path)
    audio = audio.mean(dim=0)  # Convert to mono if stereo
    print(f"Loaded audio with shape {audio.shape} and sample rate {sr} Hz")

    # Denoise
    denoised, sr = denoise(audio=audio, sr=sr, cache_dir=cache_dir)
    denoised_path.parent.mkdir(parents=True, exist_ok=True)
    denoised_path.unlink(missing_ok=True)
    torchaudio.save(denoised_path, denoised.unsqueeze(0).to("cpu"), sr)
    print(f"Denoised audio with shape {denoised.shape} and sample rate {sr} Hz")

    # Enhance
    enhanced, sr = enhance(audio=audio, sr=sr, cache_dir=cache_dir)
    enhanced_path.parent.mkdir(parents=True, exist_ok=True)
    enhanced_path.unlink(missing_ok=True)
    torchaudio.save(enhanced_path, enhanced.unsqueeze(0).to("cpu"), sr)
    print(f"Enhanced audio with shape {enhanced.shape} and sample rate {sr} Hz")
