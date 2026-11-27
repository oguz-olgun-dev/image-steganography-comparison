from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.steganography.dct import (
    encode_dct,
    calculate_dct_capacity,
)

from src.extraction.dct_extractor import decode_dct


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "original" / "BOSSbase"


# ==========================================
# 2. GERCEK BOSSBASE GORUNTULERINDE
#    GOMME / CIKARMA TESTI
# ==========================================

def test_dct_real_bossbase_images():

    message = "Merhaba DCT"

    passed = []
    failed = []

    for image_number in range(1, 11):

        image_path = DATASET_PATH / f"{image_number}.pgm"

        image = np.array(
            Image.open(image_path).convert("L"),
            dtype=np.uint8
        )

        try:
            stego = encode_dct(
                image,
                message
            )

            extracted = decode_dct(
                stego
            )

            if extracted == message:

                passed.append(image_number)

                print(
                    f"{image_number}.pgm -> PASSED"
                )

            else:

                failed.append(image_number)

                print(
                    f"{image_number}.pgm -> FAILED "
                    f"| Extracted: {repr(extracted)}"
                )

        except Exception as exc:

            failed.append(image_number)

            print(
                f"{image_number}.pgm -> ERROR "
                f"| {type(exc).__name__}: {exc}"
            )

    print("\n========== DCT SONUC ==========")

    print(
        f"Basarili: {len(passed)}/10 -> {passed}"
    )

    print(
        f"Basarisiz: {len(failed)}/10 -> {failed}"
    )

    assert not failed, (
        f"DCT decode basarisiz olan goruntuler: {failed}"
    )


# ==========================================
# 3. GORUNTU OZELLIKLERI
# ==========================================

def test_dct_image_properties():

    image_path = DATASET_PATH / "1.pgm"

    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    stego = encode_dct(
        image,
        "Test"
    )

    assert stego.shape == image.shape
    assert stego.dtype == np.uint8

    assert stego.min() >= 0
    assert stego.max() <= 255


# ==========================================
# 4. ORIJINAL GORUNTU DEGISMEMELI
# ==========================================

def test_dct_original_unchanged():

    image_path = DATASET_PATH / "1.pgm"

    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    original = image.copy()

    encode_dct(
        image,
        "Test"
    )

    assert np.array_equal(
        image,
        original
    )


# ==========================================
# 5. KAPASITE TESTI
# ==========================================

def test_dct_capacity():

    image_path = DATASET_PATH / "1.pgm"

    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    capacity = calculate_dct_capacity(
        image
    )

    assert capacity > 0


def test_dct_capacity_exceeded():

    image_path = DATASET_PATH / "1.pgm"

    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    capacity = calculate_dct_capacity(
        image
    )

    message = "A" * (
        capacity + 1
    )

    with pytest.raises(
        ValueError,
        match="kapasiteyi aşıyor"
    ):

        encode_dct(
            image,
            message
        )


# ==========================================
# 6. GECERSIZ QUANTIZATION STEP
# ==========================================

@pytest.mark.parametrize(
    "step",
    [
        0,
        -1,
        -12
    ]
)
def test_dct_invalid_quantization_step(step):

    image_path = DATASET_PATH / "1.pgm"

    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        encode_dct(
            image,
            "Test",
            quantization_step=step
        )

    with pytest.raises(ValueError):

        decode_dct(
            image,
            quantization_step=step
        )