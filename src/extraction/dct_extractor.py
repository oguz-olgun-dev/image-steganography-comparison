import numpy as np

from itertools import islice
from scipy.fft import dctn

from src.steganography.dct import (
    BLOCK_SIZE,
    DCT_POSITIONS,
    QUANTIZATION_STEP,
)


HEADER_BITS = 32


# ==========================================
# 1. QIM DECODE YARDIMCISI
# ==========================================

def _qim_decode(
    coefficient,
    step
):
    """
    DCT katsayisinin hangi QIM seviyesine
    daha yakin oldugunu belirler.
    """

    zero_value = (
        round(
            coefficient / step
        )
        * step
    )

    one_value = (
        round(
            (
                coefficient
                - step / 2
            )
            / step
        )
        * step
        + step / 2
    )

    if (
        abs(
            coefficient
            - one_value
        )
        <
        abs(
            coefficient
            - zero_value
        )
    ):
        return 1

    return 0


# ==========================================
# 2. BITLERI BYTE'A DONUSTUR
# ==========================================

def _bits_to_bytes(
    bits
):
    """
    Bit listesini byte dizisine donusturur.
    """

    result = bytearray()

    for i in range(
        0,
        len(bits),
        8
    ):

        byte_bits = (
            bits[
                i:i + 8
            ]
        )

        if len(byte_bits) < 8:
            break

        value = 0

        for bit in byte_bits:

            value = (
                value << 1
            ) | bit

        result.append(
            value
        )

    return bytes(
        result
    )


# ==========================================
# 3. QIM BIT ITERATOR
# ==========================================

def _iter_qim_bits(
    stego_image,
    step
):
    """
    DCT katsayilarindan QIM bitlerini
    encode sirasiyla uretir.
    """

    height, width = (
        stego_image.shape
    )

    for row in range(
        0,
        height,
        BLOCK_SIZE
    ):

        for col in range(
            0,
            width,
            BLOCK_SIZE
        ):

            block = (
                stego_image[
                    row:row + BLOCK_SIZE,
                    col:col + BLOCK_SIZE
                ]
                .astype(np.float64)
            )

            coeff = dctn(
                block,
                type=2,
                norm="ortho"
            )

            for position in DCT_POSITIONS:

                yield _qim_decode(
                    coeff[position],
                    step
                )


# ==========================================
# 4. GIRDI KONTROLU
# ==========================================

def _validate_dct_image(
    stego_image,
    quantization_step
):
    """
    DCT decoder giris kontrollerini yapar.
    """

    stego_image = np.asarray(
        stego_image
    )

    if stego_image.ndim != 2:

        raise ValueError(
            "DCT yalnizca gri tonlamali "
            "2D goruntu kabul eder."
        )

    if stego_image.dtype != np.uint8 or stego_image.size == 0:
        raise ValueError("DCT stego görüntüsü boş olmamalı ve uint8 olmalıdır.")

    if not np.isfinite(quantization_step) or quantization_step <= 0:

        raise ValueError(
            "Quantization step sifirdan "
            "buyuk olmalidir."
        )

    height, width = (
        stego_image.shape
    )

    if (
        height % BLOCK_SIZE != 0
        or width % BLOCK_SIZE != 0
    ):

        raise ValueError(
            "Goruntu boyutlari "
            "8'in kati olmalidir."
        )

    return stego_image


# ==========================================
# 5. NORMAL DCT DECODE
# ==========================================

def decode_dct(
    stego_image,
    quantization_step=QUANTIZATION_STEP
):
    """
    DCT-QIM ile gomulmus mesaji
    32 bit header kullanarak cikarir.
    """

    stego_image = (
        _validate_dct_image(
            stego_image,
            quantization_step
        )
    )

    height, width = (
        stego_image.shape
    )

    capacity = (
        (height // BLOCK_SIZE)
        * (width // BLOCK_SIZE)
        * len(DCT_POSITIONS)
    )

    iterator = _iter_qim_bits(
        stego_image,
        quantization_step
    )


    # ======================================
    # HEADER
    # ======================================

    header = list(
        islice(
            iterator,
            HEADER_BITS
        )
    )

    if len(header) != HEADER_BITS:

        raise ValueError(
            "Baslik icin yeterli kapasite yok."
        )

    length = int.from_bytes(
        _bits_to_bytes(
            header
        ),
        "big"
    )


    # ======================================
    # HEADER KONTROLU
    # ======================================

    if (
        HEADER_BITS
        + length * 8
        > capacity
    ):

        raise ValueError(
            "Bozuk baslik: mesaj uzunlugu "
            "kapasiteyi asiyor."
        )


    # ======================================
    # PAYLOAD
    # ======================================

    payload = list(
        islice(
            iterator,
            length * 8
        )
    )

    if (
        len(payload)
        != length * 8
    ):

        raise ValueError(
            "Eksik mesaj verisi."
        )


    # ======================================
    # UTF-8
    # ======================================

    try:

        return (
            _bits_to_bytes(
                payload
            )
            .decode(
                "utf-8"
            )
        )

    except UnicodeDecodeError as exc:

        raise ValueError(
            "Mesaj cozulemedi; "
            "bitler bozulmus olabilir."
        ) from exc


# ==========================================
# 6. RAW DCT PAYLOAD BIT EXTRACTION
# ==========================================

def extract_dct_payload_bits(
    stego_image,
    message_bytes,
    quantization_step=QUANTIZATION_STEP
):
    """
    DCT goruntuden header'a guvenmeden,
    bilinen mesaj uzunlugu kadar payload
    biti cikarir.

    JPEG / gurultu robustness deneyleri
    icin kullanilir.

    Ilk 32 bit header olarak atlanir.
    Daha sonra message_bytes * 8 kadar
    payload biti okunur.
    """

    stego_image = (
        _validate_dct_image(
            stego_image,
            quantization_step
        )
    )

    if message_bytes < 0:

        raise ValueError(
            "message_bytes negatif olamaz."
        )

    payload_bit_count = (
        message_bytes * 8
    )

    iterator = _iter_qim_bits(
        stego_image,
        quantization_step
    )


    # ======================================
    # HEADER'I ATLA
    # ======================================

    skipped_header = list(
        islice(
            iterator,
            HEADER_BITS
        )
    )

    if (
        len(skipped_header)
        != HEADER_BITS
    ):

        raise ValueError(
            "Header icin yeterli bit yok."
        )


    # ======================================
    # PAYLOAD BITLERINI OKU
    # ======================================

    payload_bits = list(
        islice(
            iterator,
            payload_bit_count
        )
    )

    if (
        len(payload_bits)
        != payload_bit_count
    ):

        raise ValueError(
            "Istenen payload bitlerinin "
            "tamami okunamadi."
        )

    return payload_bits