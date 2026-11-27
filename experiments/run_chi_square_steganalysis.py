import numpy as np

from src.steganalysis.classifier import (
    determine_threshold,
    classify_image,
    calculate_classification_metrics,
)

from src.steganalysis.chi_square import (
    analyze_chi_square,
)

from src.utils.paths import (
    get_results_dir,
    get_stego_path,
)

from src.utils.dataset import (
    get_bossbase_images,
)

from src.utils.image_io import (
    load_grayscale_image,
)

from src.utils.experiment_helpers import (
    DEFAULT_BPP_VALUES,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100

CALIBRATION_COUNT = 20

SPLIT_SEED = 42

MIN_EXPECTED = 5

BPP_VALUES = DEFAULT_BPP_VALUES

METHODS = [
    "LSB",
    "DCT",
    "DWT",
]

ANALYSIS_RATIOS = [
    0.1,
    0.2,
    0.4,
    1.0,
]

CALIBRATION_METHOD = "LSB"


# ==========================================
# 2. DOSYA YOLLARI
# ==========================================

RESULTS_PATH = (
    get_results_dir("STEGANALYSIS")
    / "CHI_SQUARE"
)

RESULTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

METRICS_CSV = (
    RESULTS_PATH
    / "chi_square_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "chi_square_summary.csv"
)

CALIBRATION_CSV = (
    RESULTS_PATH
    / "chi_square_calibration.csv"
)

THRESHOLD_CSV = (
    RESULTS_PATH
    / "chi_square_threshold.csv"
)

SPLIT_CSV = (
    RESULTS_PATH
    / "dataset_split.csv"
)


# ==========================================
# 3. DATASET SPLIT
# ==========================================

def split_dataset(image_files):
    """
    Cover goruntulerini kalibrasyon ve
    test kumelerine ayirir.
    """

    if not 0 < CALIBRATION_COUNT < len(image_files):

        raise ValueError(
            "Gecersiz kalibrasyon sayisi."
        )

    rng = np.random.default_rng(
        SPLIT_SEED
    )

    indices = rng.permutation(
        len(image_files)
    )

    calibration_indices = indices[
        :CALIBRATION_COUNT
    ]

    test_indices = indices[
        CALIBRATION_COUNT:
    ]

    calibration_images = [
        image_files[i]
        for i in calibration_indices
    ]

    test_images = [
        image_files[i]
        for i in test_indices
    ]

    return (
        calibration_images,
        test_images
    )


# ==========================================
# 4. CHI-SQUARE SKORU
# ==========================================

def calculate_detection_score(image):
    """
    Onceden belirlenmis piksel araliklarinda
    Chi-Square steganaliz uygular.

    Maksimum p-value tespit skoru olarak
    kullanilir.

    Gercek mesaj uzunlugu veya BPP bilgisi
    analiz sirasinda kullanilmaz.
    """

    results = []

    output = {}

    total_pixels = image.size

    for ratio in ANALYSIS_RATIOS:

        pixel_limit = int(
            total_pixels * ratio
        )

        label = f"p_value_{int(ratio * 100)}"

        try:

            analysis = analyze_chi_square(
                image,
                min_expected=MIN_EXPECTED,
                pixel_limit=pixel_limit,
            )

            analysis["ratio"] = ratio

            results.append(analysis)

            output[label] = analysis[
                "p_value"
            ]

        except ValueError:

            output[label] = None

    if not results:

        raise ValueError(
            "Goruntu icin gecerli "
            "Chi-Square analizi yapilamadi."
        )

    best_result = max(
        results,
        key=lambda result: result["p_value"]
    )

    output.update({
        "detection_score": best_result["p_value"],
        "chi_square": best_result["chi_square"],
        "degrees_of_freedom": (
            best_result["degrees_of_freedom"]
        ),
        "valid_pairs": best_result["valid_pairs"],
        "analyzed_pixels": best_result["analyzed_pixels"],
        "best_analysis_ratio": best_result["ratio"],
        "valid_analysis_count": len(results),
    })

    return output


# ==========================================
# 5. ANALIZ SATIRI OLUSTUR
# ==========================================

def analyze_image(
    image_path,
    method,
    target_bpp,
    true_label,
    split
):

    image = load_grayscale_image(
        image_path
    )

    analysis = calculate_detection_score(
        image
    )

    row = {
        "image": image_path.name,
        "method": method,
        "target_bpp": target_bpp,
        "split": split,
        "true_label": true_label,
        "image_type": (
            "stego"
            if true_label == 1
            else "cover"
        ),
    }

    row.update(analysis)

    return row


# ==========================================
# 6. KALIBRASYON VERILERI
# ==========================================

def collect_calibration_results(
    calibration_images
):

    results = []

    for image_path in calibration_images:

        for target_bpp in BPP_VALUES:

            stego_path = get_stego_path(
                CALIBRATION_METHOD,
                target_bpp,
                image_path.name
            )

            if not stego_path.exists():

                raise FileNotFoundError(
                    f"Calibration stego missing: "
                    f"{stego_path}"
                )

            cover_row = analyze_image(
                image_path,
                CALIBRATION_METHOD,
                target_bpp,
                true_label=0,
                split="calibration"
            )

            stego_row = analyze_image(
                stego_path,
                CALIBRATION_METHOD,
                target_bpp,
                true_label=1,
                split="calibration"
            )

            results.extend([
                cover_row,
                stego_row,
            ])

    return results


# ==========================================
# 7. TEST VERILERI
# ==========================================

def collect_test_results(
    test_images,
    threshold
):

    results = []

    for method in METHODS:

        for target_bpp in BPP_VALUES:

            print(
                f"\nMethod: {method} | "
                f"BPP: {target_bpp}",
                flush=True
            )

            for image_path in test_images:

                stego_path = get_stego_path(
                    method,
                    target_bpp,
                    image_path.name
                )

                # Stego eksikse cover da
                # degerlendirme disinda kalir.
                if not stego_path.exists():

                    print(
                        f"  {image_path.name} | "
                        f"MISSING STEGO",
                        flush=True
                    )

                    continue

                cover_row = analyze_image(
                    image_path,
                    method,
                    target_bpp,
                    true_label=0,
                    split="test"
                )

                stego_row = analyze_image(
                    stego_path,
                    method,
                    target_bpp,
                    true_label=1,
                    split="test"
                )

                for row in (
                    cover_row,
                    stego_row
                ):

                    predicted_label = classify_image(
                        row["detection_score"],
                        threshold
                    )

                    row["threshold"] = threshold

                    row["predicted_label"] = (
                        predicted_label
                    )

                    row["correct_prediction"] = (
                        predicted_label
                        == row["true_label"]
                    )

                    results.append(row)

                print(
                    f"  {image_path.name} | "
                    f"Cover score: "
                    f"{cover_row['detection_score']:.6e} | "
                    f"Stego score: "
                    f"{stego_row['detection_score']:.6e} | "
                    f"Predicted: "
                    f"{cover_row['predicted_label']}/"
                    f"{stego_row['predicted_label']}",
                    flush=True
                )

    return results


# ==========================================
# 8. OZET SONUCLAR
# ==========================================

def create_summary(
    test_results,
    threshold,
    expected_pairs
):

    summary = []

    for method in METHODS:

        for target_bpp in BPP_VALUES:

            selected = [
                row
                for row in test_results
                if row["method"] == method
                and row["target_bpp"] == target_bpp
            ]

            if not selected:

                raise ValueError(
                    f"Test verisi yok: "
                    f"{method}, {target_bpp}"
                )

            metrics = (
                calculate_classification_metrics(
                    selected
                )
            )

            row = {
                "method": method,
                "target_bpp": target_bpp,
                "threshold": threshold,
                "expected_pairs": expected_pairs,
                "missing_pairs": (
                    expected_pairs
                    - metrics["stego_count"]
                ),
            }

            row.update(metrics)

            summary.append(row)

    return summary


# ==========================================
# 9. ANA DENEY
# ==========================================

def main():

    image_files = get_bossbase_images(
        limit=IMAGE_LIMIT
    )

    if len(image_files) < IMAGE_LIMIT:

        raise ValueError(
            "Yeterli cover goruntu bulunamadi."
        )

    (
        calibration_images,
        test_images
    ) = split_dataset(
        image_files
    )

    print("=" * 70)
    print("CHI-SQUARE STEGANALYSIS")
    print("=" * 70)

    print("Total images:", len(image_files))

    print(
        "Calibration images:",
        len(calibration_images)
    )

    print(
        "Test images:",
        len(test_images)
    )

    print("Methods:", METHODS)
    print("BPP values:", BPP_VALUES)
    print("Analysis ratios:", ANALYSIS_RATIOS)
    print("Split seed:", SPLIT_SEED)

    # ======================================
    # DATASET SPLIT KAYDET
    # ======================================

    split_rows = []

    for image_path in calibration_images:

        split_rows.append({
            "image": image_path.name,
            "split": "calibration",
            "split_seed": SPLIT_SEED,
        })

    for image_path in test_images:

        split_rows.append({
            "image": image_path.name,
            "split": "test",
            "split_seed": SPLIT_SEED,
        })

    save_results(
        split_rows,
        SPLIT_CSV
    )

    # ======================================
    # KALIBRASYON
    # ======================================

    print("\nCalibration started...")

    calibration_results = (
        collect_calibration_results(
            calibration_images
        )
    )

    save_results(
        calibration_results,
        CALIBRATION_CSV
    )

    threshold_result = determine_threshold(
        calibration_results
    )

    threshold = threshold_result[
        "threshold"
    ]

    threshold_result.update({
        "split_seed": SPLIT_SEED,
        "calibration_method": CALIBRATION_METHOD,
        "calibration_images": len(
            calibration_images
        ),
        "threshold_method": "Youden J",
        "analysis_ratios": "0.1,0.2,0.4,1.0",
    })

    save_results(
        [threshold_result],
        THRESHOLD_CSV
    )

    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETED")
    print("=" * 70)

    print(
        "Selected threshold:",
        f"{threshold:.10e}"
    )

    print(
        "Youden J:",
        threshold_result["youden_j"]
    )

    print(
        "Calibration TPR:",
        threshold_result["calibration_tpr"]
    )

    print(
        "Calibration FPR:",
        threshold_result["calibration_fpr"]
    )

    print(
        "Calibration AUC:",
        threshold_result["calibration_auc"]
    )

    # ======================================
    # TEST
    # ======================================

    test_results = collect_test_results(
        test_images,
        threshold
    )

    save_results(
        test_results,
        METRICS_CSV
    )

    # ======================================
    # OZET
    # ======================================

    summary = create_summary(
        test_results,
        threshold,
        expected_pairs=len(test_images)
    )

    save_results(
        summary,
        SUMMARY_CSV
    )

    print("\n" + "=" * 70)
    print("CHI-SQUARE EXPERIMENT COMPLETED")
    print("=" * 70)

    for row in summary:

        print(
            f"\nMethod: {row['method']}"
            f"\nBPP: {row['target_bpp']}"
            f"\nThreshold: {row['threshold']:.10e}"
            f"\nCover count: {row['cover_count']}"
            f"\nStego count: {row['stego_count']}"
            f"\nTN: {row['tn']}"
            f"\nFP: {row['fp']}"
            f"\nFN: {row['fn']}"
            f"\nTP: {row['tp']}"
            f"\nAccuracy: {row['accuracy']:.2%}"
            f"\nPrecision: {row['precision']:.2%}"
            f"\nDetection rate: "
            f"{row['detection_rate']:.2%}"
            f"\nFalse positive rate: "
            f"{row['false_positive_rate']:.2%}"
            f"\nF1-Score: {row['f1_score']:.6f}"
            f"\nROC-AUC: {row['roc_auc']:.6f}"
        )

    print("\nDetailed CSV:", METRICS_CSV)

    print("Summary CSV:", SUMMARY_CSV)

    print(
        "Calibration CSV:",
        CALIBRATION_CSV
    )

    print(
        "Threshold CSV:",
        THRESHOLD_CSV
    )

    print(
        "Dataset split:",
        SPLIT_CSV
    )


if __name__ == "__main__":
    main()
