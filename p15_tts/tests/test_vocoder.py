"""The spectrogram has to match what HiFi-GAN was trained on, or it can only hiss."""
import numpy as np
import pytest

from p15_tts import MODEL_RATE_HZ
from p15_tts.vocoder import griffin_lim, log_mel, rebuild, spectrum


@pytest.fixture(scope="module")
def sound():
    t = np.arange(MODEL_RATE_HZ) / MODEL_RATE_HZ
    return (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.02 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


def test_log_mel_matches_the_published_one(sound):
    from transformers import SpeechT5FeatureExtractor

    theirs = SpeechT5FeatureExtractor()(audio_target=sound, sampling_rate=MODEL_RATE_HZ, return_tensors="np")["input_values"][0]
    assert np.abs(log_mel(sound) - theirs).max() < 1e-2


def test_spectrum_and_back_is_the_same_sound(sound):
    # The last partial hop has no frame of its own, so it is left out.
    end = len(sound) // 256 * 256 - 256
    assert np.allclose(rebuild(spectrum(sound), len(sound))[:end], sound[:end], atol=1e-6)


def test_more_rounds_get_closer(sound):
    mel = log_mel(sound)
    error = [np.abs(log_mel(griffin_lim(mel, len(sound), rounds)) - mel).mean() for rounds in (0, 32)]
    assert error[1] < error[0]
