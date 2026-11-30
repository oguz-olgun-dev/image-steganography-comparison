import numpy as np

from src.utils.experiment_helpers import (
    generate_experiment_seed,
    calculate_payload_bpp,
    calculate_actual_embedding_bpp,
)

from src.utils.message_generator import (
    generate_message,
)


# ==========================================
# ORTAK MESAJ VE BPP HESAPLARI
# ==========================================

def prepare_message(
    message_bytes,
    total_pixels,
    image_index,
    bpp_index
):
    """
    Ayni goruntu ve BPP icin ortak mesaj,
    seed ve BPP degerlerini olusturur.
    """

    seed = generate_experiment_seed(
        image_index=image_index,
        bpp_index=bpp_index
    )

    message = generate_message(
        message_bytes,
        seed
    )

    payload_bpp = calculate_payload_bpp(
        message,
        total_pixels
    )

    actual_embedding_bpp = calculate_actual_embedding_bpp(
        message,
        total_pixels,
        header_bits=32
    )

    return (
        seed,
        message,
        payload_bpp,
        actual_embedding_bpp
    )


# ==========================================
# ORTALAMA METRIK
# ==========================================

def mean_metric(
    rows,
    metric
):
    """
    Secilen kayitlardaki None olmayan metriklerin
    aritmetik ortalamasini hesaplar.

    Kayit secimi deney dosyasinda yapilir.
    """

    values = [
        row[metric]
        for row in rows
        if row[metric] is not None
    ]

    if not values:
        return None

    return float(
        np.mean(values)
    )

def prepare_stego_outputs(image_files, bpp_values, method, variant=None):
    """Clear only generated stego files targeted by the new dataset run."""
    from src.utils.paths import get_stego_dir

    for bpp in bpp_values:
        directory = get_stego_dir(method, bpp=bpp, variant=variant, create=False)
        for image_path in image_files:
            (directory / image_path.name).unlink(missing_ok=True)
