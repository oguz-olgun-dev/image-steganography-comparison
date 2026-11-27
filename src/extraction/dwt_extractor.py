import numpy as np

from src.steganography.dwt import (
    _forward_integer_haar_2d,
)


HEADER_BITS = 32


# ==========================================
# 1. GIRDI KONTROLU
# ==========================================

def _validate_dwt_image(
    stego_image
):
    """
    DWT decoder giris kontrollerini yapar.
    """

    stego_image = np.asarray(
        stego_image
    )

    if stego_image.ndim != 2:

        raise ValueError(
            "DWT yalnizca gri seviye "
            "goruntuler icin uygulanabilir."
        )

    if stego_image.dtype != np.uint8:

        raise ValueError(
            "Goruntu uint8 formatinda olmalidir."
        )

    height, width = (
        stego_image.shape
    )

    if (
        height % 2 != 0
        or width % 2 != 0
    ):

        raise ValueError(
            "Integer Haar icin goruntu "
            "boyutlari cift olmalidir."
        )

    return stego_image


# ==========================================
# 2. CARRIER OLUSTUR
# ==========================================

def _get_dwt_carrier(
    stego_image
):
    """
    Encode ile ayni sirada LH ve HL
    katsayilarini tek bir tasiyici
    dizide birlestirir.
    """

    stego_image = (
        _validate_dwt_image(
            stego_image
        )
    )

    LL, LH, HL, HH = (
        _forward_integer_haar_2d(
            stego_image
        )
    )

    return np.concatenate(
        [
            LH.flatten(),
            HL.flatten(),
        ]
    )


# ==========================================
# 3. NORMAL DWT DECODE
# ==========================================

def decode_dwt(
    stego_image
):
    """
    Integer Haar DWT ile LH ve HL
    bantlarina gomulmus mesaji
    header kullanarak geri cikarir.
    """

    carrier = (
        _get_dwt_carrier(
            stego_image
        )
    )


    # ======================================
    # HEADER
    # ======================================

    if len(carrier) < HEADER_BITS:

        raise ValueError(
            "Header icin yeterli "
            "DWT kapasitesi yok."
        )

    length_bits = []

    for i in range(
        HEADER_BITS
    ):

        coefficient = int(
            carrier[i]
        )

        bit = (
            coefficient % 2
        )

        length_bits.append(
            str(bit)
        )


    message_length = int(
        "".join(
            length_bits
        ),
        2
    )

    message_bit_count = (
        message_length * 8
    )

    total_required = (
        HEADER_BITS
        + message_bit_count
    )


    # ======================================
    # HEADER KONTROLU
    # ======================================

    if total_required > len(carrier):

        raise ValueError(
            "Okunan mesaj uzunlugu "
            "DWT kapasitesini asiyor. "
            "Header bozulmus olabilir."
        )


    # ======================================
    # PAYLOAD
    # ======================================

    message_bits = []

    for i in range(
        HEADER_BITS,
        total_required
    ):

        coefficient = int(
            carrier[i]
        )

        bit = (
            coefficient % 2
        )

        message_bits.append(
            str(bit)
        )


    # ======================================
    # BYTE DONUSUMU
    # ======================================

    byte_values = []

    for i in range(
        0,
        len(message_bits),
        8
    ):

        byte_string = "".join(
            message_bits[
                i:i + 8
            ]
        )

        byte_values.append(
            int(
                byte_string,
                2
            )
        )


    # ======================================
    # UTF-8
    # ======================================

    try:

        return bytes(
            byte_values
        ).decode(
            "utf-8"
        )

    except UnicodeDecodeError as exc:

        raise ValueError(
            "DWT mesaj bitleri UTF-8 "
            "olarak decode edilemedi."
        ) from exc


# ==========================================
# 4. RAW DWT PAYLOAD BIT EXTRACTION
# ==========================================

def extract_dwt_payload_bits(
    stego_image,
    message_bytes
):
    """
    Header'a guvenmeden bilinen mesaj
    uzunlugu kadar DWT payload biti cikarir.

    JPEG / noise robustness deneyleri
    icin kullanilir.
    """

    if message_bytes < 0:

        raise ValueError(
            "message_bytes negatif olamaz."
        )

    carrier = (
        _get_dwt_carrier(
            stego_image
        )
    )

    payload_bit_count = (
        message_bytes * 8
    )

    start = HEADER_BITS

    end = (
        start
        + payload_bit_count
    )

    if end > len(carrier):

        raise ValueError(
            "Istenen payload bitleri "
            "DWT kapasitesini asiyor."
        )

    payload_bits = [
        int(
            int(coefficient)
            % 2
        )
        for coefficient in carrier[
            start:end
        ]
    ]

    return payload_bits