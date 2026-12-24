"""The GPU script, on made-up codes and a tiny model."""
import numpy as np

from p15_tts.finetune_gpu import AI_END, AUDIO_START, CODEBOOK, HUMAN_START, VOCABULARY, example, flatten


def test_code_order_matches_the_published_one():
    layers = [np.array([1, 2]), np.array([10, 11, 12, 13]), np.arange(20, 28)]
    tokens = np.array(flatten(layers)).reshape(2, 7) - AUDIO_START - np.arange(7) * CODEBOOK
    assert tokens.tolist() == [[1, 10, 20, 21, 11, 22, 23], [2, 12, 24, 25, 13, 26, 27]]


def test_a_held_sound_is_kept_once():
    layers = [np.array([5, 5, 6]), np.zeros(6, int), np.zeros(12, int)]
    assert len(flatten(layers)) == 14


def test_every_token_fits_the_vocabulary():
    top = [np.full(n, CODEBOOK - 1) for n in (1, 2, 4)]
    line = example([1, 2], flatten(top))
    assert line[0] == HUMAN_START and line[-1] == AI_END and max(line) == VOCABULARY - 1
