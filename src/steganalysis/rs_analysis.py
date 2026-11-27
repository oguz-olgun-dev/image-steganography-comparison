import numpy as np


# ==========================================
# 1. DENEY SABITLERI
# ==========================================

DEFAULT_MASK = (0, 1, 1, 0)

GROUP_SIZE = 4


# ==========================================
# 2. PIXEL GROUPS
# ==========================================

def create_pixel_groups(
    image,
    group_size=GROUP_SIZE
):
    """
    Gri seviye goruntuyu yatay ve
    ortusmeyen piksel gruplarina ayirir.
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

    if (
        not isinstance(
            group_size,
            (int, np.integer)
        )
        or group_size < 2
    ):
        raise ValueError(
            "Gecersiz grup boyutu."
        )

    height, width = image.shape

    usable_width = (
        width // group_size
    ) * group_size

    if usable_width == 0:
        raise ValueError(
            "Goruntu genisligi grup boyutundan kucuk."
        )

    cropped_image = image[
        :, :usable_width
    ]

    groups = cropped_image.reshape(
        -1,
        group_size
    ).astype(np.int32)

    return groups


# ==========================================
# 3. DISCRIMINATION FUNCTION
# ==========================================

def discrimination_function(groups):
    """
    Her piksel grubundaki komsu piksellerin
    mutlak farklarinin toplamini hesaplar.
    """

    groups = np.asarray(
        groups,
        dtype=np.int32
    )

    if (
        groups.ndim != 2
        or groups.shape[1] < 2
        or groups.shape[0] == 0
    ):
        raise ValueError(
            "Gecersiz piksel gruplari."
        )

    differences = np.diff(
        groups,
        axis=1
    )

    return np.sum(
        np.abs(differences),
        axis=1
    )


# ==========================================
# 4. FLIPPING FUNCTIONS
# ==========================================

def positive_flip(values):
    """
    F1 flipping:

    Cift -> +1
    Tek  -> -1
    """

    values = np.asarray(
        values,
        dtype=np.int32
    )

    return values ^ 1


def negative_flip(values):
    """
    F-1 flipping:

    Cift -> -1
    Tek  -> +1

    -1 ve 256 degerleri matematiksel
    analiz icin gecerlidir.
    """

    values = np.asarray(
        values,
        dtype=np.int32
    )

    return (
        (values + 1) ^ 1
    ) - 1


# ==========================================
# 5. MASK APPLICATION
# ==========================================

def apply_mask(groups, mask):
    """
    Piksel gruplarina verilen maskeyi uygular.

     0 -> Degisiklik yok
     1 -> Positive flipping
    -1 -> Negative flipping
    """

    groups = np.asarray(
        groups,
        dtype=np.int32
    )

    mask = np.asarray(mask)

    if groups.ndim != 2:
        raise ValueError(
            "Piksel gruplari 2D olmalidir."
        )

    if (
        mask.ndim != 1
        or len(mask) != groups.shape[1]
    ):
        raise ValueError(
            "Maske boyutu grup boyutuyla uyumsuz."
        )

    if not np.isin(
        mask,
        [-1, 0, 1]
    ).all():
        raise ValueError(
            "Maske sadece -1, 0 ve 1 icerebilir."
        )

    flipped_groups = groups.copy()

    positive_mask = mask == 1

    negative_mask = mask == -1

    flipped_groups[:, positive_mask] = (
        positive_flip(
            groups[:, positive_mask]
        )
    )

    flipped_groups[:, negative_mask] = (
        negative_flip(
            groups[:, negative_mask]
        )
    )

    return flipped_groups


# ==========================================
# 6. REGULAR / SINGULAR / UNUSABLE
# ==========================================

def classify_groups(groups, mask):
    """
    Flipping oncesi ve sonrasi discrimination
    degerlerini karsilastirir.

    Regular:
        flipped_f > original_f

    Singular:
        flipped_f < original_f

    Unusable:
        flipped_f == original_f
    """

    original_f = discrimination_function(
        groups
    )

    flipped_groups = apply_mask(
        groups,
        mask
    )

    flipped_f = discrimination_function(
        flipped_groups
    )

    regular_count = int(
        np.count_nonzero(
            flipped_f > original_f
        )
    )

    singular_count = int(
        np.count_nonzero(
            flipped_f < original_f
        )
    )

    unusable_count = int(
        np.count_nonzero(
            flipped_f == original_f
        )
    )

    total_groups = len(groups)

    return {
        "regular_count": regular_count,
        "singular_count": singular_count,
        "unusable_count": unusable_count,

        "total_groups": total_groups,

        "regular_ratio": (
            regular_count / total_groups
        ),

        "singular_ratio": (
            singular_count / total_groups
        ),

        "unusable_ratio": (
            unusable_count / total_groups
        ),
    }


# ==========================================
# 7. RS DETECTION SCORE
# ==========================================

def calculate_rs_score(
    positive_result,
    negative_result
):
    """
    Pozitif ve negatif maskeler arasindaki
    simetri farkini hesaplar.

    Score = (
        |R_M - R_-M|
        + |S_M - S_-M|
    ) / 2

    Sonuc 0 ile 1 arasindadir.
    """

    regular_difference = abs(
        positive_result["regular_ratio"]
        - negative_result["regular_ratio"]
    )

    singular_difference = abs(
        positive_result["singular_ratio"]
        - negative_result["singular_ratio"]
    )

    detection_score = (
        regular_difference
        + singular_difference
    ) / 2.0

    return float(detection_score)


# ==========================================
# 8. ESTIMATED PAYLOAD
# ==========================================

def estimate_payload(
    d0,
    d1,
    d_minus0,
    d_minus1
):
    """
    Klasik RS ikinci dereceden denklemi
    kullanilarak LSB payload tahmini yapilir.

    Gecerli reel sonuc bulunamazsa None
    dondurulur.

    Sonuc kirpilmaz. Model varsayimlarinin
    disinda kalan tahminler korunur.
    """

    values = np.asarray(
        [d0, d1, d_minus0, d_minus1],
        dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "RS denklem degerleri gecerli olmalidir."
        )

    a = 2 * (d1 + d0)

    b = (
        d_minus0
        - d_minus1
        - d1
        - 3 * d0
    )

    c = d0 - d_minus0

    epsilon = 1e-12

    # Ikinci dereceden denklem dogrusal
    # hale gelirse ayri olarak coz.
    if abs(a) < epsilon:

        if abs(b) < epsilon:
            return None

        roots = [-c / b]

    else:

        discriminant = b**2 - 4*a*c

        if discriminant < -epsilon:
            return None

        discriminant = max(
            discriminant,
            0.0
        )

        sqrt_discriminant = np.sqrt(
            discriminant
        )

        roots = [
            (-b + sqrt_discriminant) / (2*a),
            (-b - sqrt_discriminant) / (2*a),
        ]

    # Mutlak degeri en kucuk olan kok.
    x = min(
        roots,
        key=abs
    )

    denominator = x - 0.5

    if abs(denominator) < epsilon:
        return None

    payload = x / denominator

    if not np.isfinite(payload):
        return None

    return float(payload)


# ==========================================
# 9. RS ANALYSIS
# ==========================================

def analyze_rs(
    image,
    mask=DEFAULT_MASK
):
    """
    Gri seviye goruntu uzerinde RS
    steganaliz uygular.
    """

    mask = np.asarray(mask)

    if (
        mask.ndim != 1
        or len(mask) < 2
        or not np.isin(
            mask,
            [-1, 0, 1]
        ).all()
        or not np.any(mask != 0)
    ):
        raise ValueError(
            "Gecersiz RS maskesi."
        )

    mask = mask.astype(np.int32)

    groups = create_pixel_groups(
        image,
        group_size=len(mask)
    )

    # ======================================
    # ORIGINAL GROUPS
    # ======================================

    positive_result = classify_groups(
        groups,
        mask
    )

    negative_result = classify_groups(
        groups,
        -mask
    )

    r_m = positive_result[
        "regular_ratio"
    ]

    s_m = positive_result[
        "singular_ratio"
    ]

    u_m = positive_result[
        "unusable_ratio"
    ]

    r_minus_m = negative_result[
        "regular_ratio"
    ]

    s_minus_m = negative_result[
        "singular_ratio"
    ]

    u_minus_m = negative_result[
        "unusable_ratio"
    ]

    # ======================================
    # FULL LSB FLIPPING
    # ======================================

    fully_flipped_groups = positive_flip(
        groups
    )

    flipped_positive_result = (
        classify_groups(
            fully_flipped_groups,
            mask
        )
    )

    flipped_negative_result = (
        classify_groups(
            fully_flipped_groups,
            -mask
        )
    )

    # ======================================
    # RS EQUATION VARIABLES
    # ======================================

    d0 = r_m - s_m

    d_minus0 = (
        r_minus_m - s_minus_m
    )

    d1 = (
        flipped_positive_result[
            "regular_ratio"
        ]
        - flipped_positive_result[
            "singular_ratio"
        ]
    )

    d_minus1 = (
        flipped_negative_result[
            "regular_ratio"
        ]
        - flipped_negative_result[
            "singular_ratio"
        ]
    )

    # ======================================
    # PAYLOAD ESTIMATION
    # ======================================

    estimated_payload = estimate_payload(
        d0,
        d1,
        d_minus0,
        d_minus1
    )

    # ======================================
    # DETECTION SCORE
    # ======================================

    detection_score = calculate_rs_score(
        positive_result,
        negative_result
    )

    return {
        "total_groups": len(groups),

        "analyzed_pixels": int(groups.size),

        "r_m": r_m,
        "s_m": s_m,
        "u_m": u_m,

        "r_minus_m": r_minus_m,
        "s_minus_m": s_minus_m,
        "u_minus_m": u_minus_m,

        "regular_difference": abs(
            r_m - r_minus_m
        ),

        "singular_difference": abs(
            s_m - s_minus_m
        ),

        "d0": d0,
        "d1": d1,
        "d_minus0": d_minus0,
        "d_minus1": d_minus1,

        "estimated_payload": estimated_payload,

        "detection_score": detection_score,
    }