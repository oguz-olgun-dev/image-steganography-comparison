from src.utils.paths import (
    BOSSBASE_DIR,
)


def get_bossbase_images(
    limit=None
):
    """
    BOSSbase klasorundeki PGM goruntulerini
    sayisal sirayla dondurur.

    Ornek:
        1.pgm
        2.pgm
        3.pgm
        ...
        10.pgm

    limit:
        None -> tum goruntuler
        100  -> ilk 100 goruntu
    """

    if not BOSSBASE_DIR.exists():
        raise FileNotFoundError(
            f"BOSSbase klasoru bulunamadi: "
            f"{BOSSBASE_DIR}"
        )

    image_files = [
        path
        for path in BOSSBASE_DIR.glob("*.pgm")
        if path.stem.isdigit()
    ]

    image_files = sorted(
        image_files,
        key=lambda path: int(
            path.stem
        )
    )

    if not image_files:
        raise FileNotFoundError(
            f"BOSSbase PGM goruntuleri bulunamadi: "
            f"{BOSSBASE_DIR}"
        )

    if limit is not None:

        if limit <= 0:
            raise ValueError(
                "limit pozitif bir sayi olmalidir."
            )

        image_files = (
            image_files[:limit]
        )

    return image_files