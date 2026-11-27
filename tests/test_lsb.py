from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.steganography.lsb import (
    encode_lsb,
    encode_lsb_keyed,
    generate_positions,
    calculate_capacity,
)

from src.extraction.lsb_extractor import (
    decode_lsb,
    decode_lsb_keyed,
)


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "original" / "BOSSbase"


def load_bossbase_image(image_number):
    image_path = DATASET_PATH / f"{image_number}.pgm"

    return np.array(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )


# ==========================================
# 2. NORMAL LSB - GERCEK GORUNTULER
# ==========================================

def test_normal_lsb_real_bossbase_images():

    message = "Merhaba LSB"

    passed = []
    failed = []

    for image_number in range(1, 11):

        image = load_bossbase_image(image_number)

        try:
            stego = encode_lsb(
                image,
                message
            )

            extracted = decode_lsb(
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

    print("\n========== NORMAL LSB SONUC ==========")

    print(
        f"Basarili: {len(passed)}/10 -> {passed}"
    )

    print(
        f"Basarisiz: {len(failed)}/10 -> {failed}"
    )

    assert not failed, (
        f"Normal LSB basarisiz goruntuler: {failed}"
    )


# ==========================================
# 3. KEYED LSB - GERCEK GORUNTULER
# ==========================================

def test_keyed_lsb_real_bossbase_images():

    message = "Merhaba Keyed LSB"
    key = "gizli_anahtar_123"

    passed = []
    failed = []

    for image_number in range(1, 11):

        image = load_bossbase_image(image_number)

        try:
            stego = encode_lsb_keyed(
                image,
                message,
                key
            )

            extracted = decode_lsb_keyed(
                stego,
                key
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

    print("\n========== KEYED LSB SONUC ==========")

    print(
        f"Basarili: {len(passed)}/10 -> {passed}"
    )

    print(
        f"Basarisiz: {len(failed)}/10 -> {failed}"
    )

    assert not failed, (
        f"Keyed LSB basarisiz goruntuler: {failed}"
    )


# ==========================================
# 4. GORUNTU OZELLIKLERI
# ==========================================

def test_lsb_image_properties():

    image = load_bossbase_image(1)

    normal_stego = encode_lsb(
        image,
        "Test"
    )

    keyed_stego = encode_lsb_keyed(
        image,
        "Test",
        "anahtar"
    )

    assert normal_stego.shape == image.shape
    assert keyed_stego.shape == image.shape

    assert normal_stego.dtype == np.uint8
    assert keyed_stego.dtype == np.uint8

    assert normal_stego.min() >= 0
    assert normal_stego.max() <= 255

    assert keyed_stego.min() >= 0
    assert keyed_stego.max() <= 255


# ==========================================
# 5. ORIJINAL GORUNTU DEGISMEMELI
# ==========================================

def test_lsb_original_unchanged():

    image = load_bossbase_image(1)

    original = image.copy()

    encode_lsb(
        image,
        "Test"
    )

    assert np.array_equal(
        image,
        original
    )

    encode_lsb_keyed(
        image,
        "Test",
        "anahtar"
    )

    assert np.array_equal(
        image,
        original
    )


# ==========================================
# 6. KAPASITE TESTLERI
# ==========================================

def test_lsb_capacity():

    image = load_bossbase_image(1)

    result = calculate_capacity(
        image
    )

    assert result["total_pixels"] == image.size
    assert result["available_bits"] == image.size - 32

    expected_bytes = (
        image.size - 32
    ) // 8

    assert result["available_bytes"] == expected_bytes


def test_normal_lsb_capacity_exceeded():

    image = load_bossbase_image(1)

    capacity = calculate_capacity(
        image
    )["available_bytes"]

    message = "A" * (
        capacity + 1
    )

    with pytest.raises(ValueError):

        encode_lsb(
            image,
            message
        )


def test_keyed_lsb_capacity_exceeded():

    image = load_bossbase_image(1)

    capacity = calculate_capacity(
        image
    )["available_bytes"]

    message = "A" * (
        capacity + 1
    )

    with pytest.raises(ValueError):

        encode_lsb_keyed(
            image,
            message,
            "anahtar"
        )


# ==========================================
# 7. ANAHTAR VE KONUM TESTLERI
# ==========================================

def test_positions_deterministic():

    first = generate_positions(
        1000,
        "anahtar"
    )

    second = generate_positions(
        1000,
        "anahtar"
    )

    assert np.array_equal(
        first,
        second
    )


def test_positions_different_keys():

    first = generate_positions(
        1000,
        "anahtar1"
    )

    second = generate_positions(
        1000,
        "anahtar2"
    )

    assert not np.array_equal(
        first,
        second
    )


def test_positions_unique():

    positions = generate_positions(
        1000,
        "anahtar"
    )

    assert len(positions) == 1000
    assert len(np.unique(positions)) == 1000

    assert np.array_equal(
        np.sort(positions),
        np.arange(1000)
    )


# ==========================================
# 8. BOS ANAHTAR TESTI
# ==========================================

def test_keyed_lsb_empty_key():

    image = load_bossbase_image(1)

    with pytest.raises(ValueError):

        encode_lsb_keyed(
            image,
            "Test",
            ""
        )

    with pytest.raises(ValueError):

        decode_lsb_keyed(
            image,
            ""
        )