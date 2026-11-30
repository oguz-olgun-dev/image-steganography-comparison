from src.steganography.dct import (
    encode_dct,
    calculate_dct_capacity,
)

from src.extraction.dct_extractor import (
    decode_dct,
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

QUANTIZATION_STEP = 10.0


# ==========================================
# 2. SONUC KLASORLERI
# ==========================================

RESULTS_PATH = get_results_dir(
    "DCT_DATASET"
)

STEGO_ROOT = get_stego_dir(
    "DCT"
)

METRICS_CSV = (
    RESULTS_PATH
    / "dct_dataset_metrics.csv"
)

SUMMARY_CSV = (
    RESULTS_PATH
    / "dct_dataset_summary.csv"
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


    prepare_stego_outputs(image_files, BPP_VALUES, "DCT")

    # ==========================================
    # 4. DENEY BILGILERI
    # ==========================================

    print("=" * 60)
    print("DCT DATASET EXPERIMENT")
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
        "Quantization step:",
        QUANTIZATION_STEP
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
            f"Image: {image_path.name}",
            flush=True
        )

        original = load_grayscale_image(
            image_path
        )

        total_pixels = original.size

        capacity_bytes = (
            calculate_dct_capacity(
                original
            )
        )


        for bpp_index, target_bpp in enumerate(
            BPP_VALUES
        ):

            print(
                f"  BPP: {target_bpp}",
                end=" | ",
                flush=True
            )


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
                "method": "DCT",
                "target_bpp": target_bpp,
                "payload_bpp": payload_bpp,
                "actual_embedding_bpp": (
                    actual_embedding_bpp
                ),
                "message_bytes": (
                    message_bytes
                ),
                "seed": seed,
                "quantization_step": (
                    QUANTIZATION_STEP
                ),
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

                row["error"] = (
                    "Theoretical capacity exceeded"
                )

                row["ber"] = 1.0

                results.append(
                    row
                )

                print(
                    "CAPACITY EXCEEDED",
                    flush=True
                )

                continue


            try:

                # ==============================
                # MESAJI GOM
                # ==============================

                stego = encode_dct(
                    original,
                    message,
                    quantization_step=(
                        QUANTIZATION_STEP
                    )
                )


                # ==============================
                # GORUNTU METRIKLERI
                # ==============================

                mse = calculate_mse(
                    original,
                    stego
                )

                psnr = calculate_psnr(
                    original,
                    stego
                )

                ssim = calculate_ssim(
                    original,
                    stego
                )

                row["mse"] = mse
                row["psnr"] = psnr
                row["ssim"] = ssim


                # ==============================
                # MESAJI CIKAR
                # ==============================

                try:

                    extracted = decode_dct(
                        stego,
                        quantization_step=(
                            QUANTIZATION_STEP
                        )
                    )

                    success = (
                        extracted == message
                    )

                    row["decode_success"] = (
                        success
                    )

                    if success:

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

                    row["error"] = str(
                        exc
                    )

                    row["ber"] = 1.0


                # ==============================
                # STEGO GORUNTUYU KAYDET
                # ==============================

                stego_dir = get_stego_dir(
                    method="DCT",
                    bpp=target_bpp
                )

                output_path = (
                    stego_dir
                    / image_path.name
                )

                if row["decode_success"]:
                    save_grayscale_image(stego, output_path)


                # ==============================
                # TERMINAL CIKTISI
                # ==============================

                print(
                    f"{row['status'].upper()} | "
                    f"PSNR: {psnr:.4f} | "
                    f"SSIM: {ssim:.6f} | "
                    f"BER: {row['ber']}",
                    flush=True
                )


            except ValueError as exc:

                row["status"] = (
                    "embedding_failed"
                )

                row["error"] = str(
                    exc
                )

                row["ber"] = 1.0

                print(
                    f"EMBEDDING FAILED: {exc}",
                    flush=True
                )


            results.append(
                row
            )


        # ======================================
        # ARA CSV KAYDI
        # ======================================

        # Her goruntuden sonra kaydediyoruz.
        # Uzun deneylerde veri kaybini azaltir.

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
            if row["status"]
            == "success"
        ]


        # Gorsel metrikler: basarili kayitlar.
        # BER: tum kayitlar.

        total = len(
            selected
        )

        success_count = len(
            successful
        )


        summary.append(
            {
                "method": "DCT",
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
                    total
                    - success_count
                ),
                "success_rate": (
                    success_count
                    / total
                    if total
                    else 0.0
                ),
                "mean_mse": (
                    mean_metric(
                        successful,
                        "mse"
                    )
                ),
                "mean_psnr": (
                    mean_metric(
                        successful,
                        "psnr"
                    )
                ),
                "mean_ssim": (
                    mean_metric(
                        successful,
                        "ssim"
                    )
                ),
                "mean_ber": (
                    mean_metric(
                        selected,
                        "ber"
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
    # 8. SONUCLARI YAZDIR
    # ==========================================

    print("\n" + "=" * 60)
    print("DCT DATASET EXPERIMENT COMPLETED")
    print("=" * 60)


    for row in summary:

        print(
            f"BPP: {row['target_bpp']} | "
            f"Success: "
            f"{row['successful_extractions']}"
            f"/{row['image_count']} | "
            f"Mean MSE: "
            f"{row['mean_mse']} | "
            f"Mean PSNR: "
            f"{row['mean_psnr']} | "
            f"Mean SSIM: "
            f"{row['mean_ssim']} | "
            f"Mean BER: "
            f"{row['mean_ber']}"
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
