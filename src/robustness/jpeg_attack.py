from io import BytesIO

import numpy as np
from PIL import Image


# ==========================================
# JPEG ATTACK
# ==========================================

def apply_jpeg_attack(
    image,
    quality
):
    """
    Gri tonlamali bir stego goruntuye
    JPEG sikistirma saldirisi uygular.

    Goruntu once JPEG formatinda sikistirilir,
    daha sonra tekrar decode edilerek numpy
    dizisine donusturulur.

    Parameters
    ----------
    image : numpy.ndarray
        JPEG sikistirma uygulanacak
        gri tonlamali stego goruntu.

    quality : int
        JPEG kalite seviyesi.
        1 ile 100 arasinda olmalidir.

        Yuksek deger:
            Daha az sikistirma / daha az bozulma.

        Dusuk deger:
            Daha fazla sikistirma / daha fazla bozulma.

    Returns
    -------
    numpy.ndarray
        JPEG sikistirma uygulanmis
        gri tonlamali uint8 goruntu.
    """

    image = np.asarray(image)

    # ======================================
    # GORUNTU KONTROLU
    # ======================================

    if image.ndim != 2:
        raise ValueError(
            "JPEG attack yalnizca gri tonlamali "
            "2D goruntu kabul eder."
        )

    if not 1 <= quality <= 100:
        raise ValueError(
            "JPEG quality 1 ile 100 "
            "arasinda olmalidir."
        )


    # ======================================
    # UINT8 DONUSUMU
    # ======================================

    if image.dtype != np.uint8:

        image = (
            np.clip(
                image,
                0,
                255
            )
            .astype(np.uint8)
        )


    # ======================================
    # JPEG ENCODE
    # ======================================

    buffer = BytesIO()

    pil_image = Image.fromarray(
        image,
        mode="L"
    )

    pil_image.save(
        buffer,
        format="JPEG",
        quality=quality
    )


    # ======================================
    # JPEG DECODE
    # ======================================

    buffer.seek(0)

    compressed_image = (
        Image.open(buffer)
        .convert("L")
    )

    attacked_image = np.array(
        compressed_image,
        dtype=np.uint8
    )

    buffer.close()

    return attacked_image