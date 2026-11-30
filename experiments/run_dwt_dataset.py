import numpy as np

from src.steganography.dwt import (
    encode_dwt,
    calculate_dwt_capacity,
)

from src.extraction.dwt_extractor import (
    decode_dwt,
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


# ==========================================
# 2. SONUC KLASORLERI
# ==========================================

RESULTS_PATH = get_results_dir(
    "DWT_DATASET"
)

STEGO_ROOT = get_stego_dir(
    "DWT"
)

METRICS_CSV = (
    RESULTS_PATH
    / "dwt_dataset_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "dwt_dataset_summary.csv"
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
            f"Yeterli goruntu yok. "
            f"Bulunan: {len(image_files)}"
        )


    prepare_stego_outputs(image_files, BPP_VALUES, "DWT")

    # ==========================================
    # 4. DENEY BILGILERI
    # ==========================================

    print("=" * 70)
    print("DWT DATASET EXPERIMENT")
    print("=" * 70)

    print(
        "Image count:",
        len(image_files)
    )

    print(
        "BPP values:",
        BPP_VALUES
    )

    print(
        "Total experiments:",
        len(image_files)
        * len(BPP_VALUES)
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
            f"{image_path.name}"
        )

        cover = load_grayscale_image(
            image_path
        )

        total_pixels = cover.size

        capacity_bytes = (
            calculate_dwt_capacity(
                cover
            )
        )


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
            # SONUC SATIRI
            # ==================================

            row = {
                "image": image_path.name,
                "method": "DWT",
                "target_bpp": target_bpp,
                "payload_bpp": payload_bpp,
                "actual_embedding_bpp": (
                    actual_embedding_bpp
                ),
                "message_bytes": (
                    message_bytes
                ),
                "capacity_bytes": (
                    capacity_bytes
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


            # ==================================
            # KAPASITE KONTROLU
            # ==================================

            if message_bytes > capacity_bytes:

                row["status"] = (
                    "capacity_exceeded"
                )

                row["ber"] = 1.0

                row["error"] = (
                    "Theoretical capacity exceeded"
                )

                results.append(
                    row
                )

                print(
                    f"  {target_bpp:.1f} bpp "
                    f"-> CAPACITY EXCEEDED"
                )

                continue


            try:

                # ==============================
                # ENCODE
                # ==============================

                stego = encode_dwt(
                    cover,
                    message
                )


                # ==============================
                # IMAGE METRICS
                # ==============================

                mse = calculate_mse(
                    cover,
                    stego
                )

                psnr = calculate_psnr(
                    cover,
                    stego
                )

                ssim = calculate_ssim(
                    cover,
                    stego
                )

                row["mse"] = mse
                row["psnr"] = psnr
                row["ssim"] = ssim


                # ==============================
                # DECODE
                # ==============================

                try:

                    extracted = decode_dwt(
                        stego
                    )

                    decode_success = (
                        extracted == message
                    )

                    row["decode_success"] = (
                        decode_success
                    )


                    if decode_success:

                        row["ber"] = (
                            calculate_ber(
                                message,
                                extracted
                            )
                        )

                        row["status"] = (
                            "success"
                        )

                    else:

                        row["ber"] = 1.0

                        row["status"] = (
                            "decode_mismatch"
                        )


                except (
                    ValueError,
                    UnicodeError
                ) as exc:

                    row["status"] = (
                        "decode_failed"
                    )

                    row["ber"] = 1.0

                    row["error"] = str(
                        exc
                    )


                # ==============================
                # STEGO GORUNTUYU KAYDET
                # ==============================

                stego_dir = get_stego_dir(
                    method="DWT",
                    bpp=target_bpp
                )

                output_path = (
                    stego_dir
                    / image_path.name
                )

                if row["decode_success"]:
                    save_grayscale_image(stego, output_path)


            except ValueError as exc:

                row["status"] = (
                    "embedding_failed"
                )

                row["ber"] = 1.0

                row["error"] = str(
                    exc
                )


            results.append(
                row
            )


            print(
                f"  {target_bpp:.1f} bpp "
                f"-> {row['status']} "
                f"| BER={row['ber']}"
            )


        # ======================================
        # ARA CSV KAYDI
        # ======================================

        save_results(
            results,
            METRICS_CSV
        )


    # ==========================================
    # 6. OZET SONUCLARI HESAPLA
    # ==========================================

    summary = []


    for target_bpp in BPP_VALUES:

        selected = [
            row
            for row in results
            if row["target_bpp"]
            == target_bpp
        ]

        successful = [
            row
            for row in selected
            if row["decode_success"]
        ]

        valid_metrics = [
            row
            for row in selected
            if row["mse"] is not None
        ]


        total_count = len(
            selected
        )

        success_count = len(
            successful
        )

        failed_count = (
            total_count
            - success_count
        )

        success_rate = (
            success_count
            / total_count
            if total_count > 0
            else 0.0
        )



        mean_ber = mean_metric(
            selected,
            "ber"
        )


        payload_values = [
            row["payload_bpp"]
            for row in selected
        ]

        actual_values = [
            row["actual_embedding_bpp"]
            for row in selected
        ]


        summary.append(
            {
                "method": "DWT",
                "target_bpp": (
                    target_bpp
                ),
                "image_count": (
                    total_count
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
                "mean_payload_bpp": (
                    float(
                        np.mean(
                            payload_values
                        )
                    )
                ),
                "mean_actual_embedding_bpp": (
                    float(
                        np.mean(
                            actual_values
                        )
                    )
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
    # 8. TERMINAL SONUCU
    # ==========================================

    print("\n" + "=" * 70)
    print("DWT DATASET EXPERIMENT COMPLETED")
    print("=" * 70)


    for row in summary:

        print(
            f"\nBPP: {row['target_bpp']}"
            f"\nSuccess: "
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
        "\nDetailed CSV:",
        METRICS_CSV
    )

    print(
        "Summary CSV:",
        SUMMARY_CSV
    )

    print(
        "Stego images:",
        STEGO_ROOT
    )


if __name__ == "__main__":
    main()
