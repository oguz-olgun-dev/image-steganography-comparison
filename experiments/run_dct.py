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
    get_message_sha256,
    get_message_preview,
)

from src.utils.experiment_helpers import (
    DEFAULT_BPP_VALUES,
    generate_experiment_seed,
    calculate_message_bytes,
    calculate_payload_bpp,
    calculate_actual_embedding_bpp,
)

from src.utils.file_handler import (
    save_results,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

BPP_VALUES = DEFAULT_BPP_VALUES

QUANTIZATION_STEP = 10.0


# ==========================================
# 2. PATH AYARLARI
# ==========================================

RESULTS_PATH = get_results_dir(
    "DCT"
)


# ==========================================
# 3. GORUNTUYU YUKLE
# ==========================================

image_files = get_bossbase_images()

image_path = image_files[0]

cover = load_grayscale_image(
    image_path
)

total_pixels = cover.size

capacity_bytes = calculate_dct_capacity(
    cover
)


# ==========================================
# 4. DENEY BILGILERI
# ==========================================

print("=" * 60)
print("DCT BPP COMPARISON")
print("=" * 60)

print(
    "Image:",
    image_path.name
)

print(
    "Size:",
    cover.shape
)

print(
    "Maximum theoretical payload:",
    capacity_bytes,
    "bytes"
)


# ==========================================
# 5. DENEYLER
# ==========================================

results = []


for bpp_index, target_bpp in enumerate(
    BPP_VALUES
):

    print("\n" + "-" * 60)

    print(
        "Target BPP:",
        target_bpp
    )


    # ======================================
    # MESAJ BOYUTU
    # ======================================

    message_bytes = calculate_message_bytes(
        total_pixels,
        target_bpp
    )


    # ======================================
    # ORTAK SEED
    # ======================================

    seed = generate_experiment_seed(
        image_index=0,
        bpp_index=bpp_index,
    )


    # ======================================
    # ORTAK MESAJ
    # ======================================

    message = generate_message(
        message_bytes,
        seed
    )

    message_sha256 = get_message_sha256(
        message
    )

    message_preview = get_message_preview(
        message
    )


    # ======================================
    # BPP HESAPLARI
    # ======================================

    payload_bpp = calculate_payload_bpp(
        message,
        total_pixels
    )

    actual_embedding_bpp = (
        calculate_actual_embedding_bpp(
            message,
            total_pixels,
            header_bits=32
        )
    )


    # ======================================
    # SONUC SATIRI
    # ======================================

    row = {
        "image": image_path.name,
        "method": "DCT",
        "target_bpp": target_bpp,
        "payload_bpp": payload_bpp,
        "actual_embedding_bpp": (
            actual_embedding_bpp
        ),
        "message_bytes": message_bytes,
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


    # ======================================
    # KAPASITE KONTROLU
    # ======================================

    if message_bytes > capacity_bytes:

        row["status"] = (
            "capacity_exceeded"
        )

        row["error"] = (
            "Theoretical capacity exceeded"
        )

        row["ber"] = 1.0

        results.append(row)

        print(
            "FAILED: Capacity exceeded"
        )

        continue


    try:

        # ==================================
        # MESAJI GOM
        # ==================================

        stego = encode_dct(
            cover,
            message,
            quantization_step=(
                QUANTIZATION_STEP
            )
        )


        # ==================================
        # MESAJI CIKAR
        # ==================================

        extracted = decode_dct(
            stego,
            quantization_step=(
                QUANTIZATION_STEP
            )
        )

        success = (
            extracted == message
        )


        # ==================================
        # GORUNTU METRIKLERI
        # ==================================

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


        # ==================================
        # BER
        # ==================================

        if success:

            ber = calculate_ber(
                message,
                extracted
            )

        else:

            ber = 1.0


        # ==================================
        # SONUCLARI GUNCELLE
        # ==================================

        row.update(
            {
                "decode_success": (
                    success
                ),
                "mse": mse,
                "psnr": psnr,
                "ssim": ssim,
                "ber": ber,
                "status": (
                    "success"
                    if success
                    else "decode_mismatch"
                ),
            }
        )


        # ==================================
        # STEGO GORUNTUYU KAYDET
        # ==================================

        output_path = (
            RESULTS_PATH
            / f"dct_{target_bpp:.1f}bpp.pgm"
        )

        save_grayscale_image(
            stego,
            output_path
        )


        # ==================================
        # TERMINAL CIKTISI
        # ==================================

        print(
            "Decode success:",
            success
        )

        print(
            f"MSE: {mse:.6f}"
        )

        print(
            f"PSNR: {psnr:.4f} dB"
        )

        print(
            f"SSIM: {ssim:.6f}"
        )

        print(
            f"BER: {ber:.6f}"
        )

        print(
            "Seed:",
            seed
        )

        print(
            "Message bytes:",
            message_bytes
        )

        print(
            "Message preview:",
            message_preview
        )

        print(
            "Message SHA-256:",
            message_sha256
        )

        print(
            "Saved:",
            output_path
        )


    except (
        ValueError,
        UnicodeError
    ) as exc:

        row["status"] = (
            "failed"
        )

        row["error"] = str(
            exc
        )

        row["ber"] = 1.0

        print(
            "FAILED:",
            exc
        )


    results.append(row)


# ==========================================
# 6. CSV KAYDET
# ==========================================

csv_path = (
    RESULTS_PATH
    / "dct_comparison_metrics.csv"
)

save_results(
    results,
    csv_path
)


# ==========================================
# 7. TAMAMLANDI
# ==========================================

print("\n" + "=" * 60)
print("DCT EXPERIMENT COMPLETED")
print("=" * 60)

print(
    "CSV:",
    csv_path
)