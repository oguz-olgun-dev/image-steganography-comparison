from pathlib import Path


# ==========================================
# PROJE KOK DIZINI
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==========================================
# ANA KLASORLER
# ==========================================

DATA_DIR = (
    PROJECT_ROOT
    / "data"
)

ORIGINAL_DATA_DIR = (
    DATA_DIR
    / "original"
)

BOSSBASE_DIR = (
    ORIGINAL_DATA_DIR
    / "BOSSbase"
)

# Stego goruntulerinin ana klasoru
STEGO_DIR = (
    DATA_DIR
    / "stego"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

GRAPHS_DIR = (
    RESULTS_DIR
    / "graphs"
)

EXPERIMENTS_DIR = (
    PROJECT_ROOT
    / "experiments"
)

NOTEBOOKS_DIR = (
    PROJECT_ROOT
    / "notebooks"
)


# ==========================================
# SONUC KLASORU
# ==========================================

def get_results_dir(
    method,
    create=True
):
    """
    Verilen yontem icin results klasorunu dondurur.

    Ornek:
        get_results_dir("DWT")

    Sonuc:
        results/DWT
    """

    path = (
        RESULTS_DIR
        / method
    )

    if create:
        path.mkdir(
            parents=True,
            exist_ok=True
        )

    return path


# ==========================================
# STEGO KLASORU
# ==========================================

def get_stego_dir(
    method,
    bpp=None,
    variant=None,
    create=True
):
    """
    Stego goruntulerinin kaydedilecegi klasoru dondurur.

    Ornek:
        get_stego_dir(
            method="DCT",
            bpp=0.2
        )

    Sonuc:
        data/stego/DCT/0.2bpp

    LSB gibi varyantli kullanim:

        get_stego_dir(
            method="LSB",
            variant="normal",
            bpp=0.2
        )

    Sonuc:
        data/stego/LSB/normal/0.2bpp
    """

    path = (
        STEGO_DIR
        / method
    )

    if variant is not None:
        path = (
            path
            / variant
        )

    if bpp is not None:
        path = (
            path
            / f"{bpp:.1f}bpp"
        )

    if create:
        path.mkdir(
            parents=True,
            exist_ok=True
        )

    return path


# ==========================================
# GRAFIK KLASORU
# ==========================================

def get_graphs_dir(
    method,
    experiment_type=None,
    create=True
):
    """
    Grafiklerin kaydedilecegi klasoru dondurur.

    Ornek:
        get_graphs_dir(
            "DWT",
            "single_image"
        )

    Sonuc:
        results/graphs/DWT/single_image
    """

    path = (
        GRAPHS_DIR
        / method
    )

    if experiment_type is not None:
        path = (
            path
            / experiment_type
        )

    if create:
        path.mkdir(
            parents=True,
            exist_ok=True
        )

    return path


# ==========================================
# ANA DENEY STEGO DOSYA YOLU
# ==========================================

def get_stego_path(
    method,
    target_bpp,
    image_name
):
    """Ana deneylerde kullanilan stego goruntusunun dosya yolunu dondurur."""

    if method == "LSB":

        directory = get_stego_dir(
            method="LSB",
            variant="normal",
            bpp=target_bpp,
            create=False
        )

    elif method in ("DCT", "DWT"):

        directory = get_stego_dir(
            method=method,
            bpp=target_bpp,
            create=False
        )

    else:

        raise ValueError(
            f"Bilinmeyen yontem: {method}"
        )

    return directory / image_name
