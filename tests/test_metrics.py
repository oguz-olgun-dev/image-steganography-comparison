import numpy as np
import pytest

from src.metrics.image_metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)

from src.metrics.bit_metrics import (
    calculate_ber,
    calculate_bit_ber,
    message_to_bits,
)

from src.utils.experiment_helpers import (
    calculate_message_bytes,
    calculate_payload_bpp,
    calculate_actual_embedding_bpp,
)



# ==========================================
# MSE TESTLERI
# ==========================================

def test_mse_identical_images():

    original = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    stego = original.copy()

    assert calculate_mse(
        original,
        stego
    ) == 0.0


def test_mse_known_difference():

    original = np.array(
        [[10, 20],
         [30, 40]],
        dtype=np.uint8
    )

    stego = np.array(
        [[11, 22],
         [33, 44]],
        dtype=np.uint8
    )

    # MSE = (1 + 4 + 9 + 16) / 4
    expected_mse = 7.5

    assert calculate_mse(
        original,
        stego
    ) == pytest.approx(
        expected_mse
    )


def test_mse_maximum_difference():

    original = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    stego = np.full(
        (8, 8),
        255,
        dtype=np.uint8
    )

    assert calculate_mse(
        original,
        stego
    ) == 65025.0


def test_mse_symmetry():

    original = np.full(
        (8, 8),
        100,
        dtype=np.uint8
    )

    stego = np.full(
        (8, 8),
        110,
        dtype=np.uint8
    )

    assert calculate_mse(
        original,
        stego
    ) == calculate_mse(
        stego,
        original
    )




# ==========================================
# PSNR TESTLERI
# ==========================================

def test_psnr_identical_images():

    original = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    stego = original.copy()

    assert np.isinf(
        calculate_psnr(
            original,
            stego
        )
    )


def test_psnr_known_difference():

    original = np.full(
        (8, 8),
        100,
        dtype=np.uint8
    )

    stego = np.full(
        (8, 8),
        101,
        dtype=np.uint8
    )

    # MSE = 1
    # PSNR = 10 * log10(255^2 / 1)

    assert calculate_psnr(
        original,
        stego
    ) == pytest.approx(
        48.1308036087
    )


def test_psnr_maximum_difference():

    original = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    stego = np.full(
        (8, 8),
        255,
        dtype=np.uint8
    )

    assert calculate_psnr(
        original,
        stego
    ) == pytest.approx(
        0.0
    )


def test_psnr_decreases_with_distortion():

    original = np.full(
        (8, 8),
        100,
        dtype=np.uint8
    )

    stego_low = np.full(
        (8, 8),
        101,
        dtype=np.uint8
    )

    stego_high = np.full(
        (8, 8),
        120,
        dtype=np.uint8
    )

    psnr_low = calculate_psnr(
        original,
        stego_low
    )

    psnr_high = calculate_psnr(
        original,
        stego_high
    )

    assert psnr_low > psnr_high




# ==========================================
# SSIM TESTLERI
# ==========================================

def test_ssim_identical_images():

    original = np.arange(
        64,
        dtype=np.uint8
    ).reshape(8, 8)

    stego = original.copy()

    assert calculate_ssim(
        original,
        stego
    ) == pytest.approx(
        1.0
    )


def test_ssim_different_images():

    original = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    stego = np.full(
        (8, 8),
        255,
        dtype=np.uint8
    )

    ssim = calculate_ssim(
        original,
        stego
    )

    assert -1.0 <= ssim < 0.01


def test_ssim_decreases_with_distortion():

    original = np.full(
        (8, 8),
        100,
        dtype=np.uint8
    )

    stego_low = np.full(
        (8, 8),
        101,
        dtype=np.uint8
    )

    stego_high = np.full(
        (8, 8),
        200,
        dtype=np.uint8
    )

    ssim_low = calculate_ssim(
        original,
        stego_low
    )

    ssim_high = calculate_ssim(
        original,
        stego_high
    )

    assert ssim_low > ssim_high



# ==========================================
# RAW BIT BER TESTLERI
# ==========================================

def test_bit_ber_identical_bits():

    original = [0, 1, 1, 0]
    extracted = [0, 1, 1, 0]

    assert calculate_bit_ber(
        original,
        extracted
    ) == 0.0


def test_bit_ber_all_bits_wrong():

    original = [0, 1, 1, 0]
    extracted = [1, 0, 0, 1]

    assert calculate_bit_ber(
        original,
        extracted
    ) == 1.0


def test_bit_ber_partial_errors():

    original = [0, 1, 1, 0]
    extracted = [0, 0, 1, 0]

    # 1 hatali bit / 4 toplam bit

    assert calculate_bit_ber(
        original,
        extracted
    ) == 0.25


def test_bit_ber_missing_bits():

    original = [0, 1, 1, 0]
    extracted = [0, 1]

    # 2 eksik bit / 4 toplam bit

    assert calculate_bit_ber(
        original,
        extracted
    ) == 0.5


def test_bit_ber_extra_bits():

    original = [0, 1]
    extracted = [0, 1, 1, 0]

    # 2 fazla bit / 4 toplam bit

    assert calculate_bit_ber(
        original,
        extracted
    ) == 0.5


def test_bit_ber_empty_sequences():

    assert calculate_bit_ber(
        [],
        []
    ) == 0.0


def test_bit_ber_empty_extracted():

    assert calculate_bit_ber(
        [0, 1, 1, 0],
        []
    ) == 1.0


def test_bit_ber_empty_original():

    assert calculate_bit_ber(
        [],
        [0, 1]
    ) == 1.0


def test_bit_ber_string_input():

    assert calculate_bit_ber(
        "0110",
        "0010"
    ) == 0.25




# ==========================================
# MESSAGE TO BITS TESTLERI
# ==========================================

def test_message_to_bits_ascii():

    # A = 65 = 01000001

    expected_bits = [
        0, 1, 0, 0,
        0, 0, 0, 1
    ]

    assert message_to_bits(
        "A"
    ) == expected_bits


def test_message_to_bits_utf8():

    # UTF-8 karakteri: \u00e7
    # Hex: C3 A7

    expected_bits = [
        1, 1, 0, 0,
        0, 0, 1, 1,

        1, 0, 1, 0,
        0, 1, 1, 1
    ]

    assert message_to_bits(
        "\u00e7"
    ) == expected_bits


def test_message_to_bits_empty():

    assert message_to_bits(
        ""
    ) == []


# ==========================================
# TEXT BER TESTLERI
# ==========================================

def test_ber_identical_messages():

    assert calculate_ber(
        "Hello",
        "Hello"
    ) == 0.0


def test_ber_different_messages():

    # A = 01000001
    # B = 01000010
    #
    # 2 hatali bit / 8 toplam bit

    assert calculate_ber(
        "A",
        "B"
    ) == 0.25


def test_ber_missing_character():

    assert calculate_ber(
        "AB",
        "A"
    ) == 0.5


# ==========================================
# BPP TESTLERI
# ==========================================

def test_calculate_message_bytes():

    total_pixels = 512 * 512
    target_bpp = 0.1

    assert calculate_message_bytes(
        total_pixels,
        target_bpp
    ) == 3276


def test_calculate_payload_bpp():

    message = "ABCD"
    total_pixels = 64

    # 4 byte * 8 bit / 64 pixel

    assert calculate_payload_bpp(
        message,
        total_pixels
    ) == 0.5


def test_calculate_actual_embedding_bpp():

    message = "ABCD"
    total_pixels = 64
    header_bits = 32

    # (32 payload bit + 32 header bit) / 64

    assert calculate_actual_embedding_bpp(
        message,
        total_pixels,
        header_bits
    ) == 1.0


def test_payload_bpp_utf8():

    # UTF-8 karakteri 2 byte

    assert calculate_payload_bpp(
        "\u00e7",
        32
    ) == 0.5


def test_message_bytes_invalid_pixels():

    with pytest.raises(ValueError):

        calculate_message_bytes(
            total_pixels=0,
            target_bpp=0.1
        )


def test_message_bytes_negative_bpp():

    with pytest.raises(ValueError):

        calculate_message_bytes(
            total_pixels=262144,
            target_bpp=-0.1
        )


def test_payload_bpp_invalid_pixels():

    with pytest.raises(ValueError):

        calculate_payload_bpp(
            message="Hello",
            total_pixels=0
        )


def test_actual_bpp_negative_header():

    with pytest.raises(ValueError):

        calculate_actual_embedding_bpp(
            message="Hello",
            total_pixels=262144,
            header_bits=-1
        )