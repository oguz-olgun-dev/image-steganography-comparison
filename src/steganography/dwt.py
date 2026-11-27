import numpy as np


# ==========================================
# AYARLAR
# ==========================================

BOUNDARY_MARGIN = 2
HEADER_BITS = 32


# ==========================================
# 1. 1D INTEGER HAAR - FORWARD
# ==========================================

def _forward_integer_haar_1d(values):
    """
    Reversible Integer Haar Lifting Transform.

    even   = x[0], x[2], ...
    odd    = x[1], x[3], ...

    detail = odd - even
    approx = even + floor(detail / 2)
    """

    values = values.astype(np.int32)

    even = values[0::2]
    odd = values[1::2]

    detail = odd - even

    approx = (
        even
        + np.floor_divide(detail, 2)
    )

    return approx, detail


# ==========================================
# 2. 1D INTEGER HAAR - INVERSE
# ==========================================

def _inverse_integer_haar_1d(
    approx,
    detail
):
    """
    Integer Haar ters donusumu.
    """

    approx = approx.astype(np.int32)
    detail = detail.astype(np.int32)

    even = (
        approx
        - np.floor_divide(detail, 2)
    )

    odd = (
        detail
        + even
    )

    result = np.empty(
        approx.size + detail.size,
        dtype=np.int32
    )

    result[0::2] = even
    result[1::2] = odd

    return result


# ==========================================
# 3. 2D INTEGER HAAR - FORWARD
# ==========================================

def _forward_integer_haar_2d(image):
    """
    2D Integer Haar donusumu.

    Cikti:
    LL, LH, HL, HH
    """

    image = image.astype(np.int32)

    height, width = image.shape

    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            "Integer Haar icin goruntu "
            "boyutlari cift olmalidir."
        )

    # ======================================
    # SATIR DONUSUMU
    # ======================================

    row_low = np.empty(
        (height, width // 2),
        dtype=np.int32
    )

    row_high = np.empty(
        (height, width // 2),
        dtype=np.int32
    )

    for row in range(height):

        approx, detail = (
            _forward_integer_haar_1d(
                image[row, :]
            )
        )

        row_low[row, :] = approx
        row_high[row, :] = detail

    # ======================================
    # SUTUN DONUSUMU
    # ======================================

    LL = np.empty(
        (height // 2, width // 2),
        dtype=np.int32
    )

    LH = np.empty_like(LL)
    HL = np.empty_like(LL)
    HH = np.empty_like(LL)

    for column in range(width // 2):

        ll, lh = (
            _forward_integer_haar_1d(
                row_low[:, column]
            )
        )

        hl, hh = (
            _forward_integer_haar_1d(
                row_high[:, column]
            )
        )

        LL[:, column] = ll
        LH[:, column] = lh
        HL[:, column] = hl
        HH[:, column] = hh

    return LL, LH, HL, HH


# ==========================================
# 4. 2D INTEGER HAAR - INVERSE
# ==========================================

def _inverse_integer_haar_2d(
    LL,
    LH,
    HL,
    HH
):
    """
    2D Integer Haar ters donusumu.
    """

    half_height, half_width = LL.shape

    height = half_height * 2
    width = half_width * 2

    # ======================================
    # SUTUNLARI GERI OLUSTUR
    # ======================================

    row_low = np.empty(
        (height, half_width),
        dtype=np.int32
    )

    row_high = np.empty(
        (height, half_width),
        dtype=np.int32
    )

    for column in range(half_width):

        row_low[:, column] = (
            _inverse_integer_haar_1d(
                LL[:, column],
                LH[:, column]
            )
        )

        row_high[:, column] = (
            _inverse_integer_haar_1d(
                HL[:, column],
                HH[:, column]
            )
        )

    # ======================================
    # SATIRLARI GERI OLUSTUR
    # ======================================

    reconstructed = np.empty(
        (height, width),
        dtype=np.int32
    )

    for row in range(height):

        reconstructed[row, :] = (
            _inverse_integer_haar_1d(
                row_low[row, :],
                row_high[row, :]
            )
        )

    return reconstructed


# ==========================================
# 5. DWT KAPASITESI
# ==========================================

def calculate_dwt_capacity(image):
    """
    LH + HL bantlarinin kullanilabilir
    mesaj kapasitesini byte olarak hesaplar.

    Ilk 32 bit mesaj uzunlugu icin ayrilir.
    """

    if image.ndim != 2:
        raise ValueError(
            "DWT yalnizca gri seviye "
            "goruntuler icin uygulanabilir."
        )

    height, width = image.shape

    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            "Integer Haar icin goruntu "
            "boyutlari cift olmalidir."
        )

    band_size = (
        (height // 2)
        * (width // 2)
    )

    # LH + HL
    total_bits = (
        band_size * 2
    )

    available_bits = max(
        0,
        total_bits - HEADER_BITS
    )

    available_bytes = (
        available_bits // 8
    )

    return available_bytes


# ==========================================
# 6. DWT ENCODE
# ==========================================

def encode_dwt(
    image,
    message
):
    """
    Integer Haar DWT kullanarak mesaji
    LH ve HL bantlarina gomerek
    stego goruntu olusturur.

    Gomme sirasi:
    1. LH
    2. LH dolarsa HL

    bit 0 -> cift katsayi
    bit 1 -> tek katsayi

    LL ve HH bantlari degistirilmez.
    """

    # ======================================
    # GIRDI KONTROLLERI
    # ======================================

    if image.ndim != 2:
        raise ValueError(
            "DWT yalnizca gri seviye "
            "goruntuler icin uygulanabilir."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Goruntu uint8 formatinda olmalidir."
        )

    height, width = image.shape

    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            "Integer Haar icin goruntu "
            "boyutlari cift olmalidir."
        )

    # ======================================
    # SINIR GUVENLIGI
    # ======================================

    # Katsayi degisikliklerinin IDWT sonrasi
    # -1 veya 256 gibi degerler olusturmasini
    # azaltmak icin piksel sinirlarinda
    # kucuk bir guvenlik payi birakilir.

    working_image = np.clip(
        image,
        BOUNDARY_MARGIN,
        255 - BOUNDARY_MARGIN
    ).astype(np.uint8)

    # ======================================
    # MESAJI BITLERE CEVIR
    # ======================================

    message_bytes = (
        message.encode("utf-8")
    )

    message_length = len(
        message_bytes
    )

    length_bits = format(
        message_length,
        "032b"
    )

    message_bits = "".join(
        format(byte, "08b")
        for byte in message_bytes
    )

    all_bits = (
        length_bits
        + message_bits
    )

    # ======================================
    # INTEGER HAAR DWT
    # ======================================

    LL, LH, HL, HH = (
        _forward_integer_haar_2d(
            working_image
        )
    )

    lh_flat = LH.flatten()
    hl_flat = HL.flatten()

    # Once LH, sonra HL.
    carrier = np.concatenate(
        [
            lh_flat,
            hl_flat
        ]
    )

    # ======================================
    # KAPASITE KONTROLU
    # ======================================

    if len(all_bits) > len(carrier):

        raise ValueError(
            f"Mesaj DWT kapasitesini asiyor. "
            f"Gerekli: {len(all_bits)} bit, "
            f"Kapasite: {len(carrier)} bit."
        )

    carrier_modified = (
        carrier.copy()
    )

    # ======================================
    # BIT GOMME
    # ======================================

    for i, bit in enumerate(
        all_bits
    ):

        coefficient = int(
            carrier_modified[i]
        )

        bit_value = int(bit)

        # Parity zaten dogruysa
        # katsayi degistirilmez.
        if coefficient % 2 == bit_value:
            continue

        # Parity yanlissa katsayiyi
        # yalnizca 1 birim degistir.
        #
        # Pozitif -> +1
        # Negatif -> -1

        if coefficient >= 0:
            coefficient += 1

        else:
            coefficient -= 1

        carrier_modified[i] = (
            coefficient
        )

    # ======================================
    # LH VE HL BANTLARINI GERI AYIR
    # ======================================

    lh_size = (
        lh_flat.size
    )

    LH_modified = (
        carrier_modified[
            :lh_size
        ]
        .reshape(
            LH.shape
        )
    )

    HL_modified = (
        carrier_modified[
            lh_size:
            lh_size + hl_flat.size
        ]
        .reshape(
            HL.shape
        )
    )

    # ======================================
    # INTEGER TERS DWT
    # ======================================

    stego = (
        _inverse_integer_haar_2d(
            LL,
            LH_modified,
            HL_modified,
            HH
        )
    )

    # ======================================
    # SINIR KONTROLU
    # ======================================

    # Burada clipping yapmiyoruz.
    # Clipping yaparsak integer DWT'nin
    # reversibility avantaji bozulabilir.

    if stego.min() < 0 or stego.max() > 255:

        raise ValueError(
            "Gomme sonrasi piksel degerleri "
            "0-255 sinirini asti."
        )

    return stego.astype(
        np.uint8
    )