import numpy as np

from src.robustness.noise_attack import (
    apply_gaussian_noise,
)

from src.extraction.extractor import (
    DCT_QUANTIZATION_STEP,
    decode_message,
    extract_payload_bits,
)

from src.metrics.image_metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)

from src.metrics.bit_metrics import (
    calculate_bit_ber,
    message_to_bits,
)

from src.utils.paths import (
    DATA_DIR,
    get_results_dir,
    get_stego_path,
)

from src.utils.dataset import (
    get_bossbase_images,
)

from src.utils.image_io import (
    load_grayscale_image,
    save_grayscale_image,
)

from src.utils.message_generator import (
    generate_message,
)

from src.utils.experiment_helpers import (
    DEFAULT_BPP_VALUES,
    generate_experiment_seed,
    calculate_message_bytes,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100

BPP_VALUES = DEFAULT_BPP_VALUES

NOISE_SIGMAS = [0.5, 1, 5]

NOISE_BASE_SEED = 10000

METHODS = [
    "LSB",
    "DCT",
    "DWT",
]


# ==========================================
# 2. KLASORLER
# ==========================================

RESULTS_PATH = get_results_dir(
    "NOISE_ROBUSTNESS"
)

METRICS_CSV = (
    RESULTS_PATH
    / "noise_robustness_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "noise_robustness_summary.csv"
)

ATTACKED_ROOT = (
    DATA_DIR
    / "attacked"
    / "NOISE"
)

ATTACKED_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 3. ATTACKED IMAGE PATH
# ==========================================

def get_attacked_path(
    method,
    target_bpp,
    sigma,
    image_name
):

    directory = (
        ATTACKED_ROOT
        / method
        / f"{target_bpp:.1f}bpp"
        / f"sigma_{sigma}"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return directory / image_name


# ==========================================
# 4. NOISE SEED
# ==========================================

def generate_noise_seed(image_index):
    """
    Her goruntu icin deterministik bir noise
    seed degeri olusturur.

    Ayni goruntunun tum yontemlerinde,
    BPP degerlerinde ve sigma seviyelerinde
    ayni standart normal gurultu ornekleri
    kullanilir.
    """

    return (
        NOISE_BASE_SEED
        + image_index
    )


# ==========================================
# 5. SONUC SATIRI
# ==========================================

def create_result_row(
    image_name,
    method,
    target_bpp,
    sigma,
    message_bytes,
    message_seed,
    noise_seed,
):

    return {
        "image": image_name,
        "method": method,
        "target_bpp": target_bpp,
        "noise_sigma": sigma,
        "message_bytes": message_bytes,
        "seed": message_seed,
        "noise_seed": noise_seed,
        "baseline_raw_ber": None,
        "exact_decode_success": False,
        "raw_ber": None,
        "noise_mse": None,
        "noise_psnr": None,
        "noise_ssim": None,
        "status": "pending",
        "decode_error": "",
        "error": "",
    }


# ==========================================
# 6. ANA DENEY
# ==========================================

def main():

    image_files = get_bossbase_images(
        limit=IMAGE_LIMIT
    )

    if len(image_files) < IMAGE_LIMIT:

        raise ValueError(
            f"Yeterli goruntu yok: "
            f"{len(image_files)}"
        )

    print("=" * 70)
    print("GAUSSIAN NOISE ROBUSTNESS EXPERIMENT")
    print("=" * 70)

    print("Image count:", len(image_files))
    print("Methods:", METHODS)
    print("BPP values:", BPP_VALUES)
    print("Noise sigmas:", NOISE_SIGMAS)
    print("Noise mean: 0.0")
    print("DCT QIM step:", DCT_QUANTIZATION_STEP)

    print(
        "Total experiments:",
        len(image_files)
        * len(METHODS)
        * len(BPP_VALUES)
        * len(NOISE_SIGMAS)
    )

    results = []

    for image_index, image_path in enumerate(
        image_files
    ):

        print(
            f"\n[{image_index + 1}/{len(image_files)}] "
            f"Image: {image_path.name}",
            flush=True
        )

        cover = load_grayscale_image(
            image_path
        )

        total_pixels = cover.size

        noise_seed = generate_noise_seed(
            image_index
        )

        for bpp_index, target_bpp in enumerate(
            BPP_VALUES
        ):

            # ==================================
            # ORIJINAL MESAJ
            # ==================================

            message_bytes = calculate_message_bytes(
                total_pixels,
                target_bpp
            )

            message_seed = generate_experiment_seed(
                image_index=image_index,
                bpp_index=bpp_index,
            )

            original_message = generate_message(
                message_bytes,
                message_seed
            )

            original_bits = message_to_bits(
                original_message
            )

            for method in METHODS:

                stego_path = get_stego_path(
                    method,
                    target_bpp,
                    image_path.name
                )

                # ==================================
                # EKSIK STEGO KONTROLU
                # ==================================

                if not stego_path.exists():

                    for sigma in NOISE_SIGMAS:

                        row = create_result_row(
                            image_path.name,
                            method,
                            target_bpp,
                            sigma,
                            message_bytes,
                            message_seed,
                            noise_seed
                        )

                        row["status"] = "missing_stego"

                        row["error"] = (
                            "Stego image not found"
                        )

                        results.append(row)

                    print(
                        f"  {method} | "
                        f"{target_bpp:.1f} bpp | "
                        f"STEGO MISSING",
                        flush=True
                    )

                    continue

                stego = load_grayscale_image(
                    stego_path
                )

                # ==================================
                # SALDIRISIZ RAW BER KONTROLU
                # ==================================

                try:

                    baseline_bits = extract_payload_bits(
                        method,
                        stego,
                        message_bytes,
                        quantization_step=DCT_QUANTIZATION_STEP
                    )

                    baseline_ber = calculate_bit_ber(
                        original_bits,
                        baseline_bits
                    )

                    if baseline_ber != 0.0:

                        raise ValueError(
                            f"Baseline BER is not zero: "
                            f"{baseline_ber}"
                        )

                    baseline_message = decode_message(
                        method,
                        stego,
                        quantization_step=DCT_QUANTIZATION_STEP
                    )

                    if baseline_message != original_message:

                        raise ValueError(
                            "Baseline exact decode failed."
                        )

                except (ValueError, UnicodeError) as exc:

                    for sigma in NOISE_SIGMAS:

                        row = create_result_row(
                            image_path.name,
                            method,
                            target_bpp,
                            sigma,
                            message_bytes,
                            message_seed,
                            noise_seed
                        )

                        row["status"] = "baseline_failed"

                        row["error"] = str(exc)

                        results.append(row)

                    print(
                        f"  {method} | "
                        f"{target_bpp:.1f} bpp | "
                        f"BASELINE FAILED: {exc}",
                        flush=True
                    )

                    continue

                # ==================================
                # GURULTU DENEYLERI
                # ==================================

                for sigma in NOISE_SIGMAS:

                    row = create_result_row(
                        image_path.name,
                        method,
                        target_bpp,
                        sigma,
                        message_bytes,
                        message_seed,
                        noise_seed
                    )

                    row["baseline_raw_ber"] = (
                        baseline_ber
                    )

                    try:

                        # ==========================
                        # GAUSSIAN NOISE
                        # ==========================

                        attacked = apply_gaussian_noise(
                            stego,
                            sigma=sigma,
                            seed=noise_seed
                        )

                        # ==========================
                        # GORSEL BOZULMA METRIKLERI
                        # ==========================

                        row["noise_mse"] = calculate_mse(
                            stego,
                            attacked
                        )

                        row["noise_psnr"] = calculate_psnr(
                            stego,
                            attacked
                        )

                        row["noise_ssim"] = calculate_ssim(
                            stego,
                            attacked
                        )

                        # ==========================
                        # ATTACKED IMAGE KAYDET
                        # ==========================

                        attacked_path = get_attacked_path(
                            method,
                            target_bpp,
                            sigma,
                            image_path.name
                        )

                        save_grayscale_image(
                            attacked,
                            attacked_path
                        )

                        # ==========================
                        # RAW BER
                        # ==========================

                        extracted_bits = extract_payload_bits(
                            method,
                            attacked,
                            message_bytes,
                            quantization_step=DCT_QUANTIZATION_STEP
                        )

                        row["raw_ber"] = calculate_bit_ber(
                            original_bits,
                            extracted_bits
                        )

                        # ==========================
                        # EXACT MESSAGE DECODE
                        # ==========================

                        try:

                            extracted_message = decode_message(
                                method,
                                attacked,
                                quantization_step=DCT_QUANTIZATION_STEP
                            )

                            row["exact_decode_success"] = (
                                extracted_message
                                == original_message
                            )

                        except (ValueError, UnicodeError) as exc:

                            row["exact_decode_success"] = False

                            row["decode_error"] = str(exc)

                        # ==========================
                        # STATUS
                        # ==========================

                        if row["exact_decode_success"]:

                            row["status"] = "exact_success"

                        else:

                            row["status"] = "exact_failed"

                        print(
                            f"  {method} | "
                            f"{target_bpp:.1f} bpp | "
                            f"Sigma: {sigma} | "
                            f"Exact: {row['exact_decode_success']} | "
                            f"Raw BER: {row['raw_ber']:.6f}",
                            flush=True
                        )

                    except Exception as exc:

                        row["status"] = "experiment_failed"

                        row["error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )

                        print(
                            f"  {method} | "
                            f"{target_bpp:.1f} bpp | "
                            f"Sigma: {sigma} | "
                            f"FAILED: {exc}",
                            flush=True
                        )

                    results.append(row)

        # ======================================
        # ARA CSV KAYDI
        # ======================================

        save_results(
            results,
            METRICS_CSV
        )

    # ==========================================
    # 10. OZET SONUCLAR
    # ==========================================

    summary = []

    for method in METHODS:

        for target_bpp in BPP_VALUES:

            for sigma in NOISE_SIGMAS:

                selected = [
                    row
                    for row in results
                    if row["method"] == method
                    and row["target_bpp"] == target_bpp
                    and row["noise_sigma"] == sigma
                ]

                valid = [
                    row
                    for row in selected
                    if row["status"] in (
                        "exact_success",
                        "exact_failed"
                    )
                ]

                successful = [
                    row
                    for row in valid
                    if row["exact_decode_success"]
                ]

                missing_count = sum(
                    row["status"] == "missing_stego"
                    for row in selected
                )

                baseline_failed_count = sum(
                    row["status"] == "baseline_failed"
                    for row in selected
                )

                experiment_failed_count = sum(
                    row["status"] == "experiment_failed"
                    for row in selected
                )

                exact_success_rate = (
                    len(successful) / len(valid)
                    if valid
                    else None
                )

                def mean_metric(metric):

                    values = [
                        row[metric]
                        for row in valid
                        if row[metric] is not None
                    ]

                    return (
                        float(np.mean(values))
                        if values
                        else None
                    )

                summary.append(
                    {
                        "method": method,
                        "target_bpp": target_bpp,
                        "noise_sigma": sigma,
                        "expected_images": len(selected),

                        "available_stego_images": (
                            len(selected) - missing_count
                        ),

                        "missing_stego_images": missing_count,

                        "baseline_failed_images": (
                            baseline_failed_count
                        ),

                        "experiment_failed_images": (
                            experiment_failed_count
                        ),

                        "completed_experiments": len(valid),

                        "exact_successful_extractions": (
                            len(successful)
                        ),

                        "exact_success_rate": exact_success_rate,

                        "mean_raw_ber": mean_metric(
                            "raw_ber"
                        ),

                        "mean_noise_mse": mean_metric(
                            "noise_mse"
                        ),

                        "mean_noise_psnr": mean_metric(
                            "noise_psnr"
                        ),

                        "mean_noise_ssim": mean_metric(
                            "noise_ssim"
                        ),
                    }
                )

    # ==========================================
    # 11. OZET CSV
    # ==========================================

    save_results(
        summary,
        SUMMARY_CSV
    )

    # ==========================================
    # 12. TERMINAL OZETI
    # ==========================================

    print("\n" + "=" * 70)
    print("GAUSSIAN NOISE EXPERIMENT COMPLETED")
    print("=" * 70)

    for row in summary:

        rate = row["exact_success_rate"]

        rate_text = (
            f"{rate:.2%}"
            if rate is not None
            else "N/A"
        )

        print(
            f"\nMethod: {row['method']}"
            f"\nBPP: {row['target_bpp']}"
            f"\nNoise sigma: {row['noise_sigma']}"
            f"\nAvailable stego: "
            f"{row['available_stego_images']}"
            f"/{row['expected_images']}"
            f"\nCompleted: {row['completed_experiments']}"
            f"\nBaseline failures: "
            f"{row['baseline_failed_images']}"
            f"\nExperiment failures: "
            f"{row['experiment_failed_images']}"
            f"\nExact success: "
            f"{row['exact_successful_extractions']}"
            f"/{row['completed_experiments']}"
            f"\nExact success rate: {rate_text}"
            f"\nMean raw BER: {row['mean_raw_ber']}"
            f"\nMean Noise MSE: {row['mean_noise_mse']}"
            f"\nMean Noise PSNR: {row['mean_noise_psnr']}"
            f"\nMean Noise SSIM: {row['mean_noise_ssim']}"
        )

    print("\nDetailed CSV:", METRICS_CSV)
    print("Summary CSV:", SUMMARY_CSV)
    print("Attacked images:", ATTACKED_ROOT)


if __name__ == "__main__":
    main()