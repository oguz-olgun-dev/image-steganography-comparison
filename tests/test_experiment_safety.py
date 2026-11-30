import numpy as np
import pytest

from src.steganography.dct import encode_dct, calculate_dct_capacity
from src.extraction.dct_extractor import decode_dct, extract_dct_payload_bits
from src.steganography.lsb import encode_lsb
from src.utils.experiment_helpers import validate_baseline
from src.utils.dataset_experiment import prepare_stego_outputs


@pytest.mark.parametrize("step", [float("nan"), float("inf"), -float("inf"), 0, -1])
def test_dct_invalid_step(step):
    image = np.full((16, 16), 128, dtype=np.uint8)
    with pytest.raises(ValueError):
        encode_dct(image, "A", quantization_step=step)
    with pytest.raises(ValueError):
        decode_dct(image, quantization_step=step)
    with pytest.raises(ValueError):
        extract_dct_payload_bits(image, 1, quantization_step=step)


@pytest.mark.parametrize("image", [
    np.empty((0, 8), dtype=np.uint8),
    np.zeros((16, 16), dtype=np.float64),
    np.zeros((16, 16), dtype=np.int16),
])
def test_invalid_dct_image(image):
    for fn in (calculate_dct_capacity, decode_dct):
        with pytest.raises(ValueError):
            fn(image)
    with pytest.raises(ValueError):
        encode_dct(image, "")


def test_dct_header_does_not_fit():
    with pytest.raises(ValueError):
        encode_dct(np.full((8, 8), 128, dtype=np.uint8), "")


def test_baseline_success_and_payload_failure():
    cover = np.full((16, 16), 128, dtype=np.uint8)
    stego = encode_lsb(cover, "A")
    assert validate_baseline("LSB", stego, "A", 10.0, cover.shape) == 0.0
    broken = stego.copy()
    broken.flat[32] ^= 1
    with pytest.raises(ValueError, match="Baseline BER"):
        validate_baseline("LSB", broken, "A", 10.0)


def test_baseline_header_failure():
    cover = np.full((16, 16), 128, dtype=np.uint8)
    stego = encode_lsb(cover, "A")
    stego.flat[31] ^= 1
    with pytest.raises(ValueError):
        validate_baseline("LSB", stego, "A", 10.0)


def test_prepare_stego_outputs(tmp_path, monkeypatch):
    from src.utils import paths
    monkeypatch.setattr(paths, "STEGO_DIR", tmp_path / "stego")
    source = tmp_path / "original" / "1.pgm"
    source.parent.mkdir()
    source.write_bytes(b"source")
    target = paths.get_stego_dir("DCT", bpp=0.1) / "1.pgm"
    target.write_bytes(b"stale")
    unrelated = target.with_name("2.pgm")
    unrelated.write_bytes(b"keep")
    prepare_stego_outputs([source], [0.1], "DCT")
    assert not target.exists()
    assert unrelated.read_bytes() == b"keep"
    assert source.read_bytes() == b"source"
