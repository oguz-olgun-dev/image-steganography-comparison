from pathlib import Path
from PIL import Image
import numpy as np

from src.steganography.dwt import encode_dwt
from src.extraction.dwt_extractor import decode_dwt


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "original" / "BOSSbase"


def test_dwt_first_10_bossbase_images():

    message = "Merhaba DWT"

    passed = []
    failed = []

    for image_number in range(1, 11):

        image_path = DATASET_PATH / f"{image_number}.pgm"

        image = np.array(
            Image.open(image_path).convert("L"),
            dtype=np.uint8
        )

        try:
            stego = encode_dwt(image, message)
            extracted = decode_dwt(stego)

            if extracted == message:
                passed.append(image_number)
                print(f"{image_number}.pgm -> PASSED")
            else:
                failed.append(image_number)
                print(
                    f"{image_number}.pgm -> FAILED "
                    f"| Extracted: {repr(extracted)}"
                )

        except Exception as exc:
            failed.append(image_number)

            print(
                f"{image_number}.pgm -> ERROR "
                f"| {type(exc).__name__}: {exc}"
            )

    print("\n========== SONUC ==========")
    print(f"Basarili: {len(passed)}/10 -> {passed}")
    print(f"Basarisiz: {len(failed)}/10 -> {failed}")

    assert not failed, (
        f"DWT decode basarisiz olan goruntuler: {failed}"
    )