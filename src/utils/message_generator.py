import hashlib

import numpy as np


ALPHABET = np.array(
    list(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
    )
)


def generate_message(
    message_bytes,
    seed
):
    """
    Belirtilen byte uzunlugunda,
    verilen seed ile tekrar uretilebilir
    ASCII mesaj olusturur.
    """

    if message_bytes < 0:
        raise ValueError(
            "message_bytes negatif olamaz."
        )

    rng = np.random.default_rng(
        seed
    )

    return "".join(
        rng.choice(
            ALPHABET,
            size=message_bytes
        ).tolist()
    )


def get_message_sha256(message):
    """
    Mesajin SHA-256 ozetini dondurur.
    Ayni mesaj -> ayni hash.
    """

    return hashlib.sha256(
        message.encode("utf-8")
    ).hexdigest()


def get_message_preview(
    message,
    length=80
):
    """
    Terminalde gostermek icin
    mesajin ilk kismini dondurur.
    """

    if len(message) <= length:
        return message

    return message[:length] + "..."