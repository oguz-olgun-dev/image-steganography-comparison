from src.steganography.lsb import (
    encode_lsb,
    encode_lsb_keyed,
)

from src.extraction.lsb_extractor import (
    decode_lsb,
    decode_lsb_keyed,
)

from src.metrics.image_metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)

from src.metrics.bit_metrics import (
    calculate_ber,
)

from src.utils.paths import (
    get_results_dir,
    get_stego_dir,
)

from src.utils.dataset import (
    get_bossbase_images,
)

from src.utils.image_io import (
    load_grayscale_image,
    save_grayscale_image,
)

from src.utils.experiment_helpers import (
    DEFAULT_BPP_VALUES,
    calculate_message_bytes,
)

from src.utils.dataset_experiment import (
    prepare_message,
    mean_metric,
    prepare_stego_outputs,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100

BPP_VALUES = DEFAULT_BPP_VALUES

KEY = "Proje2026SecretKey"

METHODS = [
    "Normal LSB",
    "Keyed LSB",
]


# ==========================================
# 2. SONUC KLASORLERI
# ==========================================

RESULTS_PATH = get_results_dir(
    "LSB_DATASET"
)

NORMAL_STEGO_ROOT = get_stego_dir(
    method="LSB",
    variant="normal"
)

KEYED_STEGO_ROOT = get_stego_dir(
    method="LSB",
    variant="keyed"
)

METRICS_CSV = (
    RESULTS_PATH
    / "lsb_dataset_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "summary.csv"
)


# ==========================================
# ANA DENEY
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
            f"Dataset icinde yeterli goruntu yok. "
            f"Bulunan: {len(image_files)}"
        )


    prepare_stego_outputs(image_files, BPP_VALUES, "LSB", variant="normal")
    prepare_stego_outputs(image_files, BPP_VALUES, "LSB", variant="keyed")

    # ==========================================
    # 4. DENEY BILGILERI
    # ==========================================

    print("=" * 60)
    print("LSB DATASET EXPERIMENT")
    print("=" * 60)

    print(
        "Image count:",
        len(image_files)
    )

    print(
        "BPP values:",
        BPP_VALUES
    )

    print(
        "Methods:",
        METHODS
    )

    print(
        "Total experiments:",
        len(image_files)
        * len(BPP_VALUES)
        * len(METHODS)
    )


    # ==========================================
    # 5. DENEYLER
    # ==========================================

    results = []


    for image_index, image_path in enumerate(
        image_files
    ):

        print(
            f"\n[{image_index + 1}/{len(image_files)}] "
            f"Isleniyor: {image_path.name}"
        )

        original = load_grayscale_image(
            image_path
        )

        total_pixels = original.size


        for bpp_index, target_bpp in enumerate(
            BPP_VALUES
        ):

            # ==================================
            # MESAJ BOYUTU
            # ==================================

            message_bytes = (
                calculate_message_bytes(
                    total_pixels,
                    target_bpp
                )
            )


            # ==================================
            # KAPASITE KONTROLU
            # ==================================

            total_required_bits = (
                32
                + message_bytes * 8
            )

            if total_required_bits > total_pixels:

                raise ValueError(
                    f"{image_path.name} icin "
                    f"{target_bpp} BPP kapasiteyi asiyor."
                )


            # ==================================
            # ORTAK MESAJ VE BPP HESAPLARI
            # ==================================

            (
                seed,
                message,
                payload_bpp,
                actual_embedding_bpp
            ) = prepare_message(
                message_bytes=message_bytes,
                total_pixels=total_pixels,
                image_index=image_index,
                bpp_index=bpp_index
            )


            # ==================================
            # NORMAL LSB
            # ==================================

            normal_row = {
                "image": image_path.name,
                "method": "Normal LSB",
                "target_bpp": target_bpp,
                "payload_bpp": payload_bpp,
                "actual_embedding_bpp": (
                    actual_embedding_bpp
                ),
                "message_bytes": (
                    message_bytes
                ),
                "seed": seed,
                "decode_success": False,
                "mse": None,
                "psnr": None,
                "ssim": None,
                "ber": None,
                "status": "pending",
                "error": "",
            }


            try:

                normal_stego = encode_lsb(
                    original,
                    message
                )

                normal_decoded = decode_lsb(
                    normal_stego
                )

                normal_success = (
                    normal_decoded == message
                )

                normal_mse = calculate_mse(
                    original,
                    normal_stego
                )

                normal_psnr = calculate_psnr(
                    original,
                    normal_stego
                )

                normal_ssim = calculate_ssim(
                    original,
                    normal_stego
                )


                if normal_success:

                    normal_ber = (
                        calculate_ber(
                            message,
                            normal_decoded
                        )
                    )

                    normal_status = (
                        "success"
                    )

                else:

                    normal_ber = 1.0

                    normal_status = (
                        "decode_mismatch"
                    )


                normal_row.update(
                    {
                        "decode_success": (
                            normal_success
                        ),
                        "mse": normal_mse,
                        "psnr": normal_psnr,
                        "ssim": normal_ssim,
                        "ber": normal_ber,
                        "status": (
                            normal_status
                        ),
                    }
                )


                # ==============================
                # NORMAL STEGO KAYDET
                # ==============================

                normal_dir = get_stego_dir(
                    method="LSB",
                    variant="normal",
                    bpp=target_bpp
                )

                normal_path = (
                    normal_dir
                    / image_path.name
                )

                if normal_row["decode_success"]:
                    save_grayscale_image(normal_stego, normal_path)


            except (
                ValueError,
                UnicodeError
            ) as exc:

                normal_row["status"] = (
                    "failed"
                )

                normal_row["ber"] = 1.0

                normal_row["error"] = str(
                    exc
                )


            results.append(
                normal_row
            )


            # ==================================
            # KEYED LSB
            # ==================================

            keyed_row = {
                "image": image_path.name,
                "method": "Keyed LSB",
                "target_bpp": target_bpp,
                "payload_bpp": payload_bpp,
                "actual_embedding_bpp": (
                    actual_embedding_bpp
                ),
                "message_bytes": (
                    message_bytes
                ),
                "seed": seed,
                "decode_success": False,
                "mse": None,
                "psnr": None,
                "ssim": None,
                "ber": None,
                "status": "pending",
                "error": "",
            }


            try:

                keyed_stego = (
                    encode_lsb_keyed(
                        original,
                        message,
                        KEY
                    )
                )

                keyed_decoded = (
                    decode_lsb_keyed(
                        keyed_stego,
                        KEY
                    )
                )

                keyed_success = (
                    keyed_decoded == message
                )

                keyed_mse = (
                    calculate_mse(
                        original,
                        keyed_stego
                    )
                )

                keyed_psnr = (
                    calculate_psnr(
                        original,
                        keyed_stego
                    )
                )

                keyed_ssim = (
                    calculate_ssim(
                        original,
                        keyed_stego
                    )
                )


                if keyed_success:

                    keyed_ber = (
                        calculate_ber(
                            message,
                            keyed_decoded
                        )
                    )

                    keyed_status = (
                        "success"
                    )

                else:

                    keyed_ber = 1.0

                    keyed_status = (
                        "decode_mismatch"
                    )


                keyed_row.update(
                    {
                        "decode_success": (
                            keyed_success
                        ),
                        "mse": keyed_mse,
                        "psnr": keyed_psnr,
                        "ssim": keyed_ssim,
                        "ber": keyed_ber,
                        "status": (
                            keyed_status
                        ),
                    }
                )


                # ==============================
                # KEYED STEGO KAYDET
                # ==============================

                keyed_dir = get_stego_dir(
                    method="LSB",
                    variant="keyed",
                    bpp=target_bpp
                )

                keyed_path = (
                    keyed_dir
                    / image_path.name
                )

                if keyed_row["decode_success"]:
                    save_grayscale_image(keyed_stego, keyed_path)


            except (
                ValueError,
                UnicodeError
            ) as exc:

                keyed_row["status"] = (
                    "failed"
                )

                keyed_row["ber"] = 1.0

                keyed_row["error"] = str(
                    exc
                )


            results.append(
                keyed_row
            )


            # ==================================
            # TERMINAL CIKTISI
            # ==================================

            print(
                f"  {target_bpp:.1f} bpp | "
                f"Normal: {normal_row['status']} | "
                f"Keyed: {keyed_row['status']}"
            )


        # ======================================
        # ARA CSV KAYDI
        # ======================================

        # Her goruntuden sonra kaydet.
        # Uzun deneylerde veri kaybini azaltir.

        save_results(
            results,
            METRICS_CSV
        )

        print(
            "Goruntu tamamlandi."
        )


    # ==========================================
    # 6. OZET SONUCLARI HESAPLA
    # ==========================================

    summary = []


    for method in METHODS:

        for target_bpp in BPP_VALUES:

            selected = [
                row
                for row in results
                if row["method"] == method
                and row["target_bpp"]
                == target_bpp
            ]

            successful = [
                row
                for row in selected
                if row["decode_success"]
            ]


            total = len(
                selected
            )

            success_count = len(
                successful
            )

            failed_count = (
                total
                - success_count
            )

            success_rate = (
                success_count
                / total
                if total
                else 0.0
            )


            # ==================================
            # VALID IMAGE METRICS
            # ==================================

            valid_metrics = [
                row
                for row in selected
                if row["mse"] is not None
            ]



            mean_ber = mean_metric(
                selected,
                "ber"
            )


            summary.append(
                {
                    "method": method,
                    "target_bpp": (
                        target_bpp
                    ),
                    "image_count": (
                        total
                    ),
                    "successful_extractions": (
                        success_count
                    ),
                    "failed_extractions": (
                        failed_count
                    ),
                    "success_rate": (
                        success_rate
                    ),
                    "mean_mse": (
                        mean_metric(
                            valid_metrics,
                            "mse"
                        )
                    ),
                    "mean_psnr": (
                        mean_metric(
                            valid_metrics,
                            "psnr"
                        )
                    ),
                    "mean_ssim": (
                        mean_metric(
                            valid_metrics,
                            "ssim"
                        )
                    ),
                    "mean_ber": (
                        mean_ber
                    ),
                }
            )


    # ==========================================
    # 7. OZET CSV
    # ==========================================

    save_results(
        summary,
        SUMMARY_CSV
    )


    # ==========================================
    # 8. SONUCLARI YAZDIR
    # ==========================================

    print("\n" + "=" * 60)
    print("LSB DATASET EXPERIMENT COMPLETED")
    print("=" * 60)


    for row in summary:

        print(
            f"\nMethod: {row['method']}"
            f"\nBPP: {row['target_bpp']}"
            f"\nSuccessful extractions: "
            f"{row['successful_extractions']}"
            f"/{row['image_count']}"
            f"\nSuccess rate: "
            f"{row['success_rate']:.2%}"
            f"\nMean MSE: "
            f"{row['mean_mse']:.6f}"
            f"\nMean PSNR: "
            f"{row['mean_psnr']:.4f} dB"
            f"\nMean SSIM: "
            f"{row['mean_ssim']:.6f}"
            f"\nMean BER: "
            f"{row['mean_ber']:.6f}"
        )


    print(
        "\nCSV dosyalari kaydedildi:"
    )

    print(
        METRICS_CSV
    )

    print(
        SUMMARY_CSV
    )

    print(
        "Normal LSB stego images:",
        NORMAL_STEGO_ROOT
    )

    print(
        "Keyed LSB stego images:",
        KEYED_STEGO_ROOT
    )


if __name__ == "__main__":
    main()
