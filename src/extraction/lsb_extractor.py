import numpy as np

from src.steganography.lsb import (
    generate_positions,
)


HEADER_BITS = 32


# ==========================================
# 1. GIRDI KONTROLU
# ==========================================

def _validate_lsb_image(
    stego_image
):
    """
    LSB decoder giris kontrollerini yapar.
    """

    stego_image = np.asarray(
        stego_image
    )

    if (
        stego_image.ndim != 2
        or stego_image.dtype != np.uint8
    ):

        raise ValueError(
            "Image must be grayscale uint8."
        )

    if stego_image.size < HEADER_BITS:

        raise ValueError(
            "Image is too small."
        )

    return stego_image


# ==========================================
# 2. NORMAL LSB DECODING
# ==========================================

def decode_lsb(
    stego_image: np.ndarray
) -> str:
    """
    Sirali LSB yontemiyle gizlenmis
    mesaji header kullanarak cikarir.
    """

    stego_image = (
        _validate_lsb_image(
            stego_image
        )
    )

    flat_image = (
        stego_image.flatten()
    )


    # ======================================
    # HEADER
    # ======================================

    header_bits = (
        flat_image[
            :HEADER_BITS
        ]
        & 1
    )

    header_bytes = (
        np.packbits(
            header_bits
        )
        .tobytes()
    )

    message_length = int.from_bytes(
        header_bytes,
        byteorder="big"
    )

    total_bits = (
        HEADER_BITS
        + message_length * 8
    )


    # ======================================
    # HEADER KONTROLU
    # ======================================

    if total_bits > len(flat_image):

        raise ValueError(
            "Invalid message length."
        )


    # ======================================
    # PAYLOAD
    # ======================================

    message_bits = (
        flat_image[
            HEADER_BITS:
            total_bits
        ]
        & 1
    )

    message_bytes = (
        np.packbits(
            message_bits
        )
        .tobytes()
    )

    return message_bytes.decode(
        "utf-8"
    )


# ==========================================
# 3. RAW NORMAL LSB PAYLOAD BIT EXTRACTION
# ==========================================

def extract_lsb_payload_bits(
    stego_image,
    message_bytes
):
    """
    Header'a guvenmeden bilinen mesaj
    uzunlugu kadar normal LSB payload
    biti cikarir.

    JPEG / noise robustness deneyleri
    icin kullanilir.
    """

    stego_image = (
        _validate_lsb_image(
            stego_image
        )
    )

    if message_bytes < 0:

        raise ValueError(
            "message_bytes negatif olamaz."
        )

    flat_image = (
        stego_image.flatten()
    )

    payload_bit_count = (
        message_bytes * 8
    )

    start = HEADER_BITS

    end = (
        start
        + payload_bit_count
    )

    if end > len(flat_image):

        raise ValueError(
            "Istenen payload bitleri "
            "LSB kapasitesini asiyor."
        )

    payload_bits = (
        flat_image[
            start:end
        ]
        & 1
    )

    return (
        payload_bits
        .astype(int)
        .tolist()
    )


# ==========================================
# 4. KEYED LSB DECODING
# ==========================================

def decode_lsb_keyed(
    stego_image: np.ndarray,
    key: str
) -> str:
    """
    Anahtarla belirlenen piksel
    konumlarindan gizlenmis mesaji
    header kullanarak cikarir.
    """

    stego_image = (
        _validate_lsb_image(
            stego_image
        )
    )

    if not key:

        raise ValueError(
            "Key cannot be empty."
        )

    flat_image = (
        stego_image.flatten()
    )

    positions = (
        generate_positions(
            len(flat_image),
            key
        )
    )


    # ======================================
    # HEADER
    # ======================================

    header_positions = (
        positions[
            :HEADER_BITS
        ]
    )

    header_bits = (
        flat_image[
            header_positions
        ]
        & 1
    )

    header_bytes = (
        np.packbits(
            header_bits
        )
        .tobytes()
    )

    message_length = int.from_bytes(
        header_bytes,
        byteorder="big"
    )

    total_bits = (
        HEADER_BITS
        + message_length * 8
    )


    # ======================================
    # HEADER KONTROLU
    # ======================================

    if total_bits > len(flat_image):

        raise ValueError(
            "Invalid message length."
        )


    # ======================================
    # PAYLOAD
    # ======================================

    message_positions = (
        positions[
            HEADER_BITS:
            total_bits
        ]
    )

    message_bits = (
        flat_image[
            message_positions
        ]
        & 1
    )

    message_bytes = (
        np.packbits(
            message_bits
        )
        .tobytes()
    )

    return message_bytes.decode(
        "utf-8"
    )


# ==========================================
# 5. RAW KEYED LSB PAYLOAD BIT EXTRACTION
# ==========================================

def extract_lsb_keyed_payload_bits(
    stego_image,
    message_bytes,
    key
):
    """
    Header'a guvenmeden bilinen mesaj
    uzunlugu kadar keyed LSB payload
    biti cikarir.
    """

    stego_image = (
        _validate_lsb_image(
            stego_image
        )
    )

    if not key:

        raise ValueError(
            "Key cannot be empty."
        )

    if message_bytes < 0:

        raise ValueError(
            "message_bytes negatif olamaz."
        )

    flat_image = (
        stego_image.flatten()
    )

    positions = (
        generate_positions(
            len(flat_image),
            key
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

    if end > len(positions):

        raise ValueError(
            "Istenen payload bitleri "
            "Keyed LSB kapasitesini asiyor."
        )

    message_positions = (
        positions[
            start:end
        ]
    )

    payload_bits = (
        flat_image[
            message_positions
        ]
        & 1
    )

    return (
        payload_bits
        .astype(int)
        .tolist()
    )