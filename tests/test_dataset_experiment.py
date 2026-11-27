import pytest

from src.utils.dataset_experiment import (
    prepare_message,
    mean_metric,
)

from src.utils.message_generator import (
    generate_message,
)


# ==========================================
# ORTAK MESAJ TESTLERI
# ==========================================

def test_prepare_message_seed_and_length():

    seed, message, payload_bpp, actual_bpp = prepare_message(
        message_bytes=4,
        total_pixels=64,
        image_index=2,
        bpp_index=1
    )

    assert seed == 243
    assert len(message.encode("utf-8")) == 4
    assert message == generate_message(4, 243)
    assert payload_bpp == 0.5
    assert actual_bpp == 1.0


def test_prepare_message_is_reproducible():

    settings = {
        "message_bytes": 16,
        "total_pixels": 512,
        "image_index": 3,
        "bpp_index": 2,
    }

    assert prepare_message(**settings) == prepare_message(**settings)


# ==========================================
# ORTALAMA METRIK TESTLERI
# ==========================================

def test_mean_metric_ignores_none():

    rows = [
        {"mse": 1.0},
        {"mse": None},
        {"mse": 3.0},
    ]

    assert mean_metric(rows, "mse") == pytest.approx(2.0)


def test_mean_metric_includes_zero():

    rows = [
        {"ber": 0.0},
        {"ber": 1.0},
    ]

    assert mean_metric(rows, "ber") == pytest.approx(0.5)


def test_mean_metric_empty():

    assert mean_metric([], "mse") is None


def test_mean_metric_all_missing():

    assert mean_metric([{"mse": None}], "mse") is None


def test_mean_metric_preserves_infinity():

    rows = [
        {"psnr": float("inf")},
        {"psnr": 48.0},
    ]

    assert mean_metric(rows, "psnr") == float("inf")
