import numpy as np

from src.robustness.jpeg_attack import (
    apply_jpeg_attack,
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
    validate_baseline,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100

BPP_VALUES = DEFAULT_BPP_VALUES

JPEG_QUALITIES = [
    99,
    90,
    70,
]

METHODS = [
    "LSB",
    "DCT",
    "DWT",
]


# ==========================================
# 2. KLASORLER
# ==========================================

RESULTS_PATH = get_results_dir(
    "JPEG_ROBUSTNESS"
)

METRICS_CSV = (
    RESULTS_PATH
    / "jpeg_robustness_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "jpeg_robustness_summary.csv"
)

ATTACKED_ROOT = (
    DATA_DIR
    / "attacked"
    / "JPEG"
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
    jpeg_quality,
    image_name
):

    directory = (
        ATTACKED_ROOT
        / method
        / f"{target_bpp:.1f}bpp"
        / f"Q{jpeg_quality}"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        directory
        / image_name
    )


# ==========================================
# 4. ANA DENEY
# ==========================================

def main():

    # ==========================================
    # 3. DATASET
    # ==========================================

    image_files = get_bossbase_images(
        limit=IMAGE_LIMIT
    )

    if len(image_files) < IMAGE_LIMIT:
        raise ValueError(
            f"Yeterli goruntu yok. "
            f"Bulunan: {len(image_files)}"
        )


    # ==========================================
    # 8. DENEY BILGILERI
    # ==========================================

    print("=" * 70)
    print("JPEG ROBUSTNESS EXPERIMENT")
    print("=" * 70)

    print(
        "Image count:",
        len(image_files)
    )

    print(
        "Methods:",
        METHODS
    )

    print(
        "BPP values:",
        BPP_VALUES
    )

    print(
        "JPEG qualities:",
        JPEG_QUALITIES
    )

    print(
        "DCT quantization step:",
        DCT_QUANTIZATION_STEP
    )

    print(
        "Total experiments:",
        len(image_files)
        * len(METHODS)
        * len(BPP_VALUES)
        * len(JPEG_QUALITIES)
    )


    # ==========================================
    # 9. DENEYLER
    # ==========================================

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

        total_pixels = (
            cover.size
        )


        for bpp_index, target_bpp in enumerate(
            BPP_VALUES
        ):

            # ==================================
            # MESAJ
            # ==================================

            message_bytes = (
                calculate_message_bytes(
                    total_pixels,
                    target_bpp
                )
            )

            seed = (
                generate_experiment_seed(
                    image_index=image_index,
                    bpp_index=bpp_index,
                )
            )

            original_message = (
                generate_message(
                    message_bytes,
                    seed
                )
            )

            original_bits = (
                message_to_bits(
                    original_message
                )
            )


            for method in METHODS:

                # ==============================
                # STEGO
                # ==============================

                stego_path = get_stego_path(
                    method=method,
                    target_bpp=target_bpp,
                    image_name=image_path.name
                )


                if not stego_path.exists():

                    for quality in JPEG_QUALITIES:

                        results.append(
                            {
                                "image": (
                                    image_path.name
                                ),
                                "method": method,
                                "target_bpp": (
                                    target_bpp
                                ),
                                "jpeg_quality": (
                                    quality
                                ),
                                "message_bytes": (
                                    message_bytes
                                ),
                                "seed": seed,
                                "exact_decode_success": (
                                    False
                                ),
                                "baseline_raw_ber": None,
                                "raw_ber": None,
                                "jpeg_mse": None,
                                "jpeg_psnr": None,
                                "jpeg_ssim": None,
                                "status": (
                                    "missing_stego"
                                ),
                                "error": (
                                    "Stego image not found"
                                ),
                            }
                        )

                    print(
                        f"  {method} | "
                        f"{target_bpp:.1f} bpp "
                        f"-> STEGO MISSING",
                        flush=True
                    )

                    continue


                try:
                    stego = load_grayscale_image(stego_path)
                    baseline_ber = validate_baseline(
                        method, stego, original_message, DCT_QUANTIZATION_STEP,
                        expected_shape=cover.shape
                    )
                except (ValueError, UnicodeError, OSError) as exc:
                    for quality in JPEG_QUALITIES:
                        results.append({
                            "image": image_path.name, "method": method,
                            "target_bpp": target_bpp, "jpeg_quality": quality,
                            "message_bytes": message_bytes, "seed": seed,
                            "exact_decode_success": False, "baseline_raw_ber": None,
                            "raw_ber": None, "jpeg_mse": None, "jpeg_psnr": None,
                            "jpeg_ssim": None, "status": "baseline_failed",
                            "error": str(exc),
                        })
                    print(f"  {method} | {target_bpp:.1f} bpp | BASELINE FAILED: {exc}",
                          flush=True)
                    continue

                for quality in JPEG_QUALITIES:

                    row = {
                        "image": (
                            image_path.name
                        ),
                        "method": method,
                        "target_bpp": (
                            target_bpp
                        ),
                        "jpeg_quality": (
                            quality
                        ),
                        "message_bytes": (
                            message_bytes
                        ),
                        "seed": seed,
                        "exact_decode_success": False,
                        "baseline_raw_ber": baseline_ber,
                        "raw_ber": None,
                        "jpeg_mse": None,
                        "jpeg_psnr": None,
                        "jpeg_ssim": None,
                        "status": "pending",
                        "error": "",
                    }


                    try:

                        # ==========================
                        # JPEG ATTACK
                        # ==========================

                        attacked = apply_jpeg_attack(
                            stego,
                            quality=quality
                        )


                        # ==========================
                        # JPEG BOZULMA METRIKLERI
                        # ==========================

                        row["jpeg_mse"] = (
                            calculate_mse(
                                stego,
                                attacked
                            )
                        )

                        row["jpeg_psnr"] = (
                            calculate_psnr(
                                stego,
                                attacked
                            )
                        )

                        row["jpeg_ssim"] = (
                            calculate_ssim(
                                stego,
                                attacked
                            )
                        )


                        # ==========================
                        # ATTACKED IMAGE KAYDET
                        # ==========================

                        attacked_path = (
                            get_attacked_path(
                                method=method,
                                target_bpp=target_bpp,
                                jpeg_quality=quality,
                                image_name=(
                                    image_path.name
                                )
                            )
                        )

                        save_grayscale_image(
                            attacked,
                            attacked_path
                        )


                        # ==========================
                        # RAW BER
                        # ==========================

                        extracted_bits = (
                            extract_payload_bits(
                                method=method,
                                image=attacked,
                                message_bytes=(
                                    message_bytes
                                ),
                                quantization_step=DCT_QUANTIZATION_STEP
                            )
                        )

                        raw_ber = (
                            calculate_bit_ber(
                                original_bits,
                                extracted_bits
                            )
                        )

                        row["raw_ber"] = (
                            raw_ber
                        )


                        # ==========================
                        # EXACT MESSAGE DECODE
                        # ==========================

                        try:

                            extracted_message = (
                                decode_message(
                                    method,
                                    attacked,
                                    quantization_step=DCT_QUANTIZATION_STEP
                                )
                            )

                            exact_success = (
                                extracted_message
                                == original_message
                            )

                            row[
                                "exact_decode_success"
                            ] = exact_success

                        except Exception:

                            row[
                                "exact_decode_success"
                            ] = False


                        # ==========================
                        # STATUS
                        # ==========================

                        if (
                            row[
                                "exact_decode_success"
                            ]
                        ):

                            row["status"] = (
                                "exact_success"
                            )

                        else:

                            row["status"] = (
                                "exact_failed"
                            )


                        print(
                            f"  {method} | "
                            f"{target_bpp:.1f} bpp | "
                            f"Q{quality} | "
                            f"Exact: "
                            f"{row['exact_decode_success']} | "
                            f"Raw BER: "
                            f"{row['raw_ber']:.6f}",
                            flush=True
                        )


                    except Exception as exc:

                        row["status"] = (
                            "experiment_failed"
                        )

                        row["error"] = (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        )

                        print(
                            f"  {method} | "
                            f"{target_bpp:.1f} bpp | "
                            f"Q{quality} | "
                            f"FAILED: {exc}",
                            flush=True
                        )


                    results.append(
                        row
                    )


        # ======================================
        # ARA CSV
        # ======================================

        save_results(
            results,
            METRICS_CSV
        )


    # ==========================================
    # 10. OZET
    # ==========================================

    summary = []


    for method in METHODS:

        for target_bpp in BPP_VALUES:

            for quality in JPEG_QUALITIES:

                selected = [
                    row
                    for row in results
                    if row["method"] == method
                    and row["target_bpp"]
                    == target_bpp
                    and row["jpeg_quality"]
                    == quality
                ]

                available = [
                    row
                    for row in selected
                    if row["status"]
                    != "missing_stego"
                ]

                valid = [
                    row for row in available
                    if row["status"] in ("exact_success", "exact_failed")
                ]
                baseline_failed_count = sum(
                    row["status"] == "baseline_failed" for row in selected
                )
                experiment_failed_count = sum(
                    row["status"] == "experiment_failed" for row in selected
                )

                exact_successful = [
                    row
                    for row in valid
                    if row[
                        "exact_decode_success"
                    ]
                ]

                total_count = (
                    len(selected)
                )

                available_count = (
                    len(available)
                )

                exact_success_count = (
                    len(
                        exact_successful
                    )
                )

                exact_success_rate = (
                    exact_success_count
                    / len(valid)
                    if valid
                    else None
                )


                # ==============================
                # RAW BER
                # ==============================

                raw_ber_values = [
                    row["raw_ber"]
                    for row in valid
                    if row["raw_ber"]
                    is not None
                ]

                mean_raw_ber = (
                    float(
                        np.mean(
                            raw_ber_values
                        )
                    )
                    if raw_ber_values
                    else None
                )


                # ==============================
                # DIGER METRIKLER
                # ==============================

                def mean_metric(
                    metric
                ):

                    values = [
                        row[metric]
                        for row in valid
                        if row[metric]
                        is not None
                    ]

                    if not values:
                        return None

                    return float(
                        np.mean(
                            values
                        )
                    )


                summary.append(
                    {
                        "method": method,
                        "target_bpp": (
                            target_bpp
                        ),
                        "jpeg_quality": (
                            quality
                        ),
                        "expected_images": (
                            total_count
                        ),
                        "available_stego_images": (
                            available_count
                        ),
                        "missing_stego_images": (
                            total_count
                            - available_count
                        ),
                        "baseline_failed_images": baseline_failed_count,
                        "experiment_failed_images": experiment_failed_count,
                        "completed_experiments": len(valid),
                        "exact_successful_extractions": (
                            exact_success_count
                        ),
                        "exact_success_rate": (
                            exact_success_rate
                        ),
                        "mean_raw_ber": (
                            mean_raw_ber
                        ),
                        "mean_jpeg_mse": (
                            mean_metric(
                                "jpeg_mse"
                            )
                        ),
                        "mean_jpeg_psnr": (
                            mean_metric(
                                "jpeg_psnr"
                            )
                        ),
                        "mean_jpeg_ssim": (
                            mean_metric(
                                "jpeg_ssim"
                            )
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
    # 12. TERMINAL SONUCU
    # ==========================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "JPEG ROBUSTNESS EXPERIMENT COMPLETED"
    )

    print(
        "=" * 70
    )


    for row in summary:
        rate = row["exact_success_rate"]
        rate_text = f"{rate:.2%}" if rate is not None else "N/A"

        print(
            f"\nMethod: {row['method']}"
            f"\nBPP: {row['target_bpp']}"
            f"\nJPEG quality: "
            f"{row['jpeg_quality']}"
            f"\nAvailable stego: "
            f"{row['available_stego_images']}"
            f"/{row['expected_images']}"
            f"\nExact success: "
            f"{row['exact_successful_extractions']}"
            f"/{row['completed_experiments']}"
            f"\nBaseline failures: {row['baseline_failed_images']}"
            f"\nExperiment failures: {row['experiment_failed_images']}"
            f"\nExact success rate: {rate_text}"
            f"\nMean raw BER: "
            f"{row['mean_raw_ber']}"
            f"\nMean JPEG PSNR: "
            f"{row['mean_jpeg_psnr']}"
            f"\nMean JPEG SSIM: "
            f"{row['mean_jpeg_ssim']}"
        )


    print(
        "\nDetailed CSV:",
        METRICS_CSV
    )

    print(
        "Summary CSV:",
        SUMMARY_CSV
    )

    print(
        "Attacked images:",
        ATTACKED_ROOT
    )


if __name__ == "__main__":
    main()
