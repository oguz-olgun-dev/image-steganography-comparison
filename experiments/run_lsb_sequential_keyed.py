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

KEY = "Proje2026SecretKey"


# ==========================================
# 2. SONUC KLASORU
# ==========================================

RESULTS_PATH = get_results_dir(
    "LSB_COMPARISON"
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


# ==========================================
# 4. DENEY BILGILERI
# ==========================================

print("=" * 60)
print("NORMAL LSB - KEYED LSB COMPARISON")
print("=" * 60)

print(
    "Cover image:",
    image_path.name
)

print(
    "Image size:",
    cover.shape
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
        f"TARGET BPP: {target_bpp}"
    )

    print("-" * 60)


    # ======================================
    # MESAJ BOYUTU
    # ======================================

    message_bytes = calculate_message_bytes(
        total_pixels,
        target_bpp
    )


    # ======================================
    # KAPASITE KONTROLU
    # ======================================

    total_required_bits = (
        32
        + message_bytes * 8
    )

    if total_required_bits > total_pixels:

        raise ValueError(
            "Mesaj goruntu kapasitesini asiyor!"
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
    # NORMAL LSB
    # ======================================

    try:

        stego_normal = encode_lsb(
            cover,
            message
        )

        decoded_normal = decode_lsb(
            stego_normal
        )

        normal_success = (
            decoded_normal == message
        )


        normal_mse = calculate_mse(
            cover,
            stego_normal
        )

        normal_psnr = calculate_psnr(
            cover,
            stego_normal
        )

        normal_ssim = calculate_ssim(
            cover,
            stego_normal
        )


        if normal_success:

            normal_ber = calculate_ber(
                message,
                decoded_normal
            )

            normal_status = "success"

        else:

            normal_ber = 1.0
            normal_status = "decode_mismatch"


        normal_path = (
            RESULTS_PATH
            / f"normal_lsb_{target_bpp:.1f}bpp.pgm"
        )

        save_grayscale_image(
            stego_normal,
            normal_path
        )


        results.append(
            {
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
                "decode_success": (
                    normal_success
                ),
                "mse": normal_mse,
                "psnr": normal_psnr,
                "ssim": normal_ssim,
                "ber": normal_ber,
                "status": normal_status,
                "error": "",
            }
        )


    except (
        ValueError,
        UnicodeError
    ) as exc:

        normal_success = False
        normal_mse = None
        normal_psnr = None
        normal_ssim = None
        normal_ber = 1.0
        normal_status = "failed"

        results.append(
            {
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
                "ber": 1.0,
                "status": "failed",
                "error": str(exc),
            }
        )


    # ======================================
    # KEYED LSB
    # ======================================

    try:

        stego_keyed = encode_lsb_keyed(
            cover,
            message,
            KEY
        )

        decoded_keyed = decode_lsb_keyed(
            stego_keyed,
            KEY
        )

        keyed_success = (
            decoded_keyed == message
        )


        keyed_mse = calculate_mse(
            cover,
            stego_keyed
        )

        keyed_psnr = calculate_psnr(
            cover,
            stego_keyed
        )

        keyed_ssim = calculate_ssim(
            cover,
            stego_keyed
        )


        if keyed_success:

            keyed_ber = calculate_ber(
                message,
                decoded_keyed
            )

            keyed_status = "success"

        else:

            keyed_ber = 1.0
            keyed_status = "decode_mismatch"


        keyed_path = (
            RESULTS_PATH
            / f"keyed_lsb_{target_bpp:.1f}bpp.pgm"
        )

        save_grayscale_image(
            stego_keyed,
            keyed_path
        )


        results.append(
            {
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
                "decode_success": (
                    keyed_success
                ),
                "mse": keyed_mse,
                "psnr": keyed_psnr,
                "ssim": keyed_ssim,
                "ber": keyed_ber,
                "status": keyed_status,
                "error": "",
            }
        )


    except (
        ValueError,
        UnicodeError
    ) as exc:

        keyed_success = False
        keyed_mse = None
        keyed_psnr = None
        keyed_ssim = None
        keyed_ber = 1.0
        keyed_status = "failed"

        results.append(
            {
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
                "ber": 1.0,
                "status": "failed",
                "error": str(exc),
            }
        )


    # ======================================
    # TERMINAL CIKTISI
    # ======================================

    print("\nNORMAL LSB")

    print(
        "Decode success:",
        normal_success
    )

    print(
        "Status:",
        normal_status
    )

    if normal_mse is not None:

        print(
            f"MSE: {normal_mse:.6f}"
        )

        print(
            f"PSNR: {normal_psnr:.4f} dB"
        )

        print(
            f"SSIM: {normal_ssim:.6f}"
        )

    print(
        f"BER: {normal_ber:.6f}"
    )


    print("\nKEYED LSB")

    print(
        "Decode success:",
        keyed_success
    )

    print(
        "Status:",
        keyed_status
    )

    if keyed_mse is not None:

        print(
            f"MSE: {keyed_mse:.6f}"
        )

        print(
            f"PSNR: {keyed_psnr:.4f} dB"
        )

        print(
            f"SSIM: {keyed_ssim:.6f}"
        )

    print(
        f"BER: {keyed_ber:.6f}"
    )


    print(
        "\nSeed:",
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
        "Payload BPP:",
        f"{payload_bpp:.6f}"
    )

    print(
        "Actual embedding BPP:",
        f"{actual_embedding_bpp:.6f}"
    )


# ==========================================
# 6. CSV SONUCLARINI KAYDET
# ==========================================

csv_path = (
    RESULTS_PATH
    / "lsb_comparison_metrics.csv"
)

save_results(
    results,
    csv_path
)


# ==========================================
# 7. DENEY TAMAMLANDI
# ==========================================

print("\n" + "=" * 60)

print(
    "LSB COMPARISON EXPERIMENT COMPLETED"
)

print("=" * 60)

print(
    "CSV results:",
    csv_path
)

print(
    "Stego images:",
    RESULTS_PATH
)