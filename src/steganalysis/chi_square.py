import numpy as np

from scipy.stats import chi2


# ==========================================
# 1. DENEY SABITLERI
# ==========================================

MIN_EXPECTED_FREQUENCY = 5


# ==========================================
# 2. PIXEL HISTOGRAM
# ==========================================

def calculate_histogram(image):
    """
    Gri seviye goruntunun 256 elemanli
    piksel frekans histogramini hesaplar.
    """

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "Goruntu gri seviye ve 2D olmalidir."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Goruntu uint8 formatinda olmalidir."
        )

    if image.size == 0:
        raise ValueError(
            "Goruntu bos olamaz."
        )

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    )

    return histogram


# ==========================================
# 3. OBSERVED VE EXPECTED FREQUENCIES
# ==========================================

def calculate_pair_frequencies(histogram):
    """
    Piksel histogramindan cift-tek deger
    ciftlerinin frekanslarini hesaplar.

    Observed:
        h(0), h(2), h(4), ..., h(254)

    Expected:
        Her ciftin frekans ortalamasi.
    """

    histogram = np.asarray(
        histogram,
        dtype=np.float64
    )

    if histogram.shape != (256,):
        raise ValueError(
            "Histogram 256 elemanli olmalidir."
        )

    if (
        not np.isfinite(histogram).all()
        or np.any(histogram < 0)
    ):
        raise ValueError(
            "Histogram frekanslari gecerli olmalidir."
        )

    even_frequencies = histogram[0::2]

    odd_frequencies = histogram[1::2]

    observed = even_frequencies

    expected = (
        even_frequencies
        + odd_frequencies
    ) / 2.0

    return observed, expected


# ==========================================
# 4. CHI-SQUARE STATISTIC
# ==========================================

def calculate_chi_square(
    observed,
    expected,
    min_expected=MIN_EXPECTED_FREQUENCY
):
    """
    Klasik PoV Chi-Square istatistigini
    hesaplar.

    Beklenen frekansi min_expected degerinden
    kucuk olan ciftler analiz disinda birakilir.
    """

    observed = np.asarray(
        observed,
        dtype=np.float64
    )

    expected = np.asarray(
        expected,
        dtype=np.float64
    )

    if (
        observed.shape != expected.shape
        or observed.ndim != 1
    ):
        raise ValueError(
            "Observed ve expected ayni boyutta "
            "tek boyutlu diziler olmalidir."
        )

    if (
        not np.isfinite(observed).all()
        or not np.isfinite(expected).all()
        or np.any(observed < 0)
        or np.any(expected < 0)
    ):
        raise ValueError(
            "Frekanslar gecerli olmalidir."
        )

    if (
        not np.isfinite(min_expected)
        or min_expected <= 0
    ):
        raise ValueError(
            "Minimum expected pozitif olmalidir."
        )

    # Dusuk frekansli ciftleri ele.
    valid_mask = expected >= min_expected

    valid_observed = observed[valid_mask]

    valid_expected = expected[valid_mask]

    valid_pairs = len(valid_expected)

    if valid_pairs < 2:
        raise ValueError(
            "Chi-Square icin yeterli "
            "gecerli piksel cifti yok."
        )

    chi_square_value = np.sum(
        (
            valid_observed
            - valid_expected
        ) ** 2
        / valid_expected
    )

    degrees_of_freedom = valid_pairs - 1

    return (
        float(chi_square_value),
        degrees_of_freedom,
        valid_pairs
    )


# ==========================================
# 5. P-VALUE
# ==========================================

def calculate_p_value(
    chi_square_value,
    degrees_of_freedom
):
    """
    Chi-Square dagiliminin ust kuyruk
    olasiligini hesaplar.
    """

    if (
        not np.isfinite(chi_square_value)
        or chi_square_value < 0
    ):
        raise ValueError(
            "Chi-Square degeri gecerli olmalidir."
        )

    if degrees_of_freedom <= 0:
        raise ValueError(
            "Serbestlik derecesi pozitif olmalidir."
        )

    p_value = chi2.sf(
        chi_square_value,
        degrees_of_freedom
    )

    return float(p_value)


# ==========================================
# 6. CHI-SQUARE STEGANALYSIS
# ==========================================

def analyze_chi_square(
    image,
    min_expected=MIN_EXPECTED_FREQUENCY,
    pixel_limit=None
):
    """
    Gri seviye goruntu uzerinde PoV tabanli
    Chi-Square steganaliz uygular.

    pixel_limit:
        None ise tum goruntu analiz edilir.

        Bir tam sayi verilirse goruntunun
        sirali ilk N pikseli analiz edilir.

    Returns
    -------
    dict
        Chi-Square istatistigi, p-value,
        serbestlik derecesi ve gecerli cift
        sayisini icerir.
    """

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "Goruntu gri seviye ve 2D olmalidir."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Goruntu uint8 formatinda olmalidir."
        )

    if image.size == 0:
        raise ValueError(
            "Goruntu bos olamaz."
        )

    if pixel_limit is not None:

        if (
            not isinstance(
                pixel_limit,
                (int, np.integer)
            )
            or pixel_limit <= 0
            or pixel_limit > image.size
        ):
            raise ValueError(
                "Gecersiz pixel_limit."
            )

        image = image.ravel()[
            :pixel_limit
        ].reshape(1, -1)

    histogram = calculate_histogram(
        image
    )

    observed, expected = (
        calculate_pair_frequencies(
            histogram
        )
    )

    (
        chi_square_value,
        degrees_of_freedom,
        valid_pairs
    ) = calculate_chi_square(
        observed,
        expected,
        min_expected=min_expected
    )

    p_value = calculate_p_value(
        chi_square_value,
        degrees_of_freedom
    )

    return {
        "chi_square": chi_square_value,
        "p_value": p_value,
        "degrees_of_freedom": degrees_of_freedom,
        "valid_pairs": valid_pairs,
        "analyzed_pixels": image.size,
    }