def calculate_ber(
    original_message,
    extracted_message
):
    """
    Basariyla decode edilmis iki metin mesaj arasindaki
    Bit Error Rate (BER) degerini hesaplar.

    Mesajlar UTF-8 byte dizilerine cevrilir ve
    bit seviyesinde karsilastirilir.

    Parameters
    ----------
    original_message : str
        Orijinal mesaj.

    extracted_message : str
        Goruntuden cikartilan mesaj.

    Returns
    -------
    float
        0.0 ile 1.0 arasinda BER degeri.
    """

    original_bits = message_to_bits(
        original_message
    )

    extracted_bits = message_to_bits(
        extracted_message
    )

    return calculate_bit_ber(
        original_bits,
        extracted_bits
    )


# ==========================================
# RAW BIT BER
# ==========================================

def calculate_bit_ber(
    original_bits,
    extracted_bits
):
    """
    Iki bit dizisi arasindaki Bit Error Rate (BER)
    degerini hesaplar.

    JPEG sikistirma veya gurultu gibi
    dayaniklilik testlerinde, mesaj UTF-8 metnine
    donusturulemese bile ham bitler uzerinden
    hata oraninin hesaplanmasini saglar.

    Parameters
    ----------
    original_bits : iterable
        Orijinal bit dizisi.

        Ornek:
            [0, 1, 1, 0]

        veya:
            "0110"

    extracted_bits : iterable
        Goruntuden cikartilan bit dizisi.

    Returns
    -------
    float
        0.0 ile 1.0 arasinda BER degeri.
    """

    original_bits = [
        int(bit)
        for bit in original_bits
    ]

    extracted_bits = [
        int(bit)
        for bit in extracted_bits
    ]


    # ======================================
    # BOS MESAJ KONTROLU
    # ======================================

    if len(original_bits) == 0:

        if len(extracted_bits) == 0:
            return 0.0

        return 1.0


    # ======================================
    # ORTAK UZUNLUK
    # ======================================

    common_length = min(
        len(original_bits),
        len(extracted_bits)
    )


    # ======================================
    # BIT HATALARI
    # ======================================

    error_count = sum(
        original_bits[index]
        != extracted_bits[index]
        for index in range(
            common_length
        )
    )


    # ======================================
    # EKSIK / FAZLA BITLER
    # ======================================

    length_difference = abs(
        len(original_bits)
        - len(extracted_bits)
    )

    error_count += (
        length_difference
    )


    # ======================================
    # TOPLAM KARSILASTIRMA UZUNLUGU
    # ======================================

    total_length = max(
        len(original_bits),
        len(extracted_bits)
    )


    return (
        error_count
        / total_length
    )


# ==========================================
# MESSAGE -> BITS
# ==========================================

def message_to_bits(
    message
):
    """
    UTF-8 metni bit listesine donusturur.

    Bu fonksiyon yalnizca mesaj payload bitlerini
    dondurur. 32 bit mesaj uzunluk basligi
    dahil edilmez.

    Parameters
    ----------
    message : str
        Bite donusturulecek mesaj.

    Returns
    -------
    list[int]
        0 ve 1 degerlerinden olusan bit listesi.
    """

    message_bytes = (
        message.encode("utf-8")
    )

    return [
        (byte >> bit) & 1
        for byte in message_bytes
        for bit in range(
            7,
            -1,
            -1
        )
    ]