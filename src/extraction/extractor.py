from src.extraction.lsb_extractor import (
    decode_lsb,
    extract_lsb_payload_bits,
)

from src.extraction.dct_extractor import (
    decode_dct,
    extract_dct_payload_bits,
)

from src.extraction.dwt_extractor import (
    decode_dwt,
    extract_dwt_payload_bits,
)

# ==========================================
# ORTAK DCT AYARI
# ==========================================

DCT_QUANTIZATION_STEP = 10.0


# ==========================================
# NORMAL MESAJ CIKARMA
# ==========================================

def decode_message(
    method,
    image,
    quantization_step=DCT_QUANTIZATION_STEP
):
    """Ana deneylerde kullanilan normal LSB, DCT ve DWT mesajini cikarir."""

    if method == "LSB":

        return decode_lsb(image)

    if method == "DCT":

        return decode_dct(
            image,
            quantization_step=quantization_step
        )

    if method == "DWT":

        return decode_dwt(image)

    raise ValueError(
        f"Bilinmeyen yontem: {method}"
    )


# ==========================================
# HAM PAYLOAD BITLERINI CIKARMA
# ==========================================

def extract_payload_bits(
    method,
    image,
    message_bytes,
    quantization_step=DCT_QUANTIZATION_STEP
):
    """Bilinen mesaj uzunlugu ile header haric ham payload bitlerini cikarir."""

    if method == "LSB":

        return extract_lsb_payload_bits(
            image,
            message_bytes
        )

    if method == "DCT":

        return extract_dct_payload_bits(
            image,
            message_bytes,
            quantization_step=quantization_step
        )

    if method == "DWT":

        return extract_dwt_payload_bits(
            image,
            message_bytes
        )

    raise ValueError(
        f"Bilinmeyen yontem: {method}"
    )
