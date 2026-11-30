# ==========================================
# ORTAK DENEY AYARLARI
# ==========================================

DEFAULT_BASE_SEED = 42

DEFAULT_BPP_VALUES = [
    0.1,
    0.2,
    0.4,
]


# ==========================================
# SEED
# ==========================================

def generate_experiment_seed(
    image_index,
    bpp_index,
    base_seed=DEFAULT_BASE_SEED
):
    """
    Ayni goruntu ve ayni BPP icin
    tum algoritmalarda ayni seed'i uretir.

    Formul:
        base_seed
        + image_index * 100
        + bpp_index
    """

    if image_index < 0:
        raise ValueError(
            "image_index negatif olamaz."
        )

    if bpp_index < 0:
        raise ValueError(
            "bpp_index negatif olamaz."
        )

    return (
        base_seed
        + image_index * 100
        + bpp_index
    )


# ==========================================
# MESAJ BYTE SAYISI
# ==========================================

def calculate_message_bytes(
    total_pixels,
    target_bpp
):
    """
    Hedef BPP degerine gore
    mesaj uzunlugunu byte olarak hesaplar.
    """

    if total_pixels <= 0:
        raise ValueError(
            "total_pixels pozitif olmalidir."
        )

    if target_bpp < 0:
        raise ValueError(
            "target_bpp negatif olamaz."
        )

    return int(
        target_bpp
        * total_pixels
        / 8
    )


# ==========================================
# PAYLOAD BPP
# ==========================================

def calculate_payload_bpp(
    message,
    total_pixels
):
    """
    Yalnizca mesaj verisinin BPP degerini hesaplar.
    """

    if total_pixels <= 0:
        raise ValueError(
            "total_pixels pozitif olmalidir."
        )

    message_bits = (
        len(
            message.encode(
                "utf-8"
            )
        )
        * 8
    )

    return (
        message_bits
        / total_pixels
    )


# ==========================================
# ACTUAL EMBEDDING BPP
# ==========================================

def calculate_actual_embedding_bpp(
    message,
    total_pixels,
    header_bits=32
):
    """
    Mesaj bitleri + header bitleri dahil
    gercek gomulen bit miktarinin BPP degerini hesaplar.
    """

    if total_pixels <= 0:
        raise ValueError(
            "total_pixels pozitif olmalidir."
        )

    if header_bits < 0:
        raise ValueError(
            "header_bits negatif olamaz."
        )

    message_bits = (
        len(
            message.encode(
                "utf-8"
            )
        )
        * 8
    )

    total_embedded_bits = (
        header_bits
        + message_bits
    )

    return (
        total_embedded_bits
        / total_pixels
    )

def validate_baseline(method, stego, original_message, quantization_step,
                      expected_shape=None):
    """Validate clean stego payload and normal header-based extraction."""
    from src.extraction.extractor import decode_message, extract_payload_bits
    from src.metrics.bit_metrics import calculate_bit_ber, message_to_bits

    if expected_shape is not None and stego.shape != expected_shape:
        raise ValueError("Baseline image shape mismatch.")
    message_bytes = len(original_message.encode("utf-8"))
    bits = extract_payload_bits(
        method, stego, message_bytes, quantization_step=quantization_step
    )
    ber = calculate_bit_ber(message_to_bits(original_message), bits)
    if ber != 0.0:
        raise ValueError(f"Baseline BER is not zero: {ber}")
    if decode_message(method, stego, quantization_step=quantization_step) != original_message:
        raise ValueError("Baseline exact decode failed.")
    return ber
