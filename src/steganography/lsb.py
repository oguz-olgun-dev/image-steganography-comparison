
import hashlib
import numpy as np


# ==========================================
# 1. NORMAL LSB ENCODING
# ==========================================

def encode_lsb(image: np.ndarray, message: str) -> np.ndarray:
    """
    Mesajı görüntünün LSB bitlerine sıralı olarak yerleştirir.
    """

    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Image must be grayscale uint8.")

    message_bytes = message.encode("utf-8")

    length_header = len(message_bytes).to_bytes(4, byteorder="big")

    payload = length_header + message_bytes

    bits = np.unpackbits(
        np.frombuffer(payload, dtype=np.uint8)
    )

    flat_image = image.flatten().copy()

    if len(bits) > len(flat_image):
        raise ValueError("Message exceeds image capacity.")

    flat_image[:len(bits)] = (
        (flat_image[:len(bits)] & 254) | bits
    )

    return flat_image.reshape(image.shape)


# ==========================================
# 2. KEYED LSB POSITION GENERATION
# ==========================================

def generate_positions(total_pixels: int, key: str) -> np.ndarray:
    """
    Gizli anahtardan deterministik piksel sıralaması üretir.
    """

    if not key:
        raise ValueError("Key cannot be empty.")

    seed_bytes = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    seed = int.from_bytes(seed_bytes[:8], byteorder="big")

    rng = np.random.default_rng(seed)

    return rng.permutation(total_pixels)


# ==========================================
# 3. KEYED LSB ENCODING
# ==========================================

def encode_lsb_keyed(
    image: np.ndarray,
    message: str,
    key: str
) -> np.ndarray:
    """
    Mesajı anahtarla belirlenen rastgele piksel
    konumlarının LSB bitlerine yerleştirir.
    """

    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Image must be grayscale uint8.")

    if not key:
        raise ValueError("Key cannot be empty.")

    message_bytes = message.encode("utf-8")

    length_header = len(message_bytes).to_bytes(
        4,
        byteorder="big"
    )

    payload = length_header + message_bytes

    bits = np.unpackbits(
        np.frombuffer(payload, dtype=np.uint8)
    )

    flat_image = image.flatten().copy()

    if len(bits) > len(flat_image):
        raise ValueError("Message exceeds image capacity.")

    positions = generate_positions(
        len(flat_image),
        key
    )

    selected_positions = positions[:len(bits)]

    flat_image[selected_positions] = (
        (flat_image[selected_positions] & 254) | bits
    )

    return flat_image.reshape(image.shape)


# ==========================================
# 4. CAPACITY CALCULATION
# ==========================================

def calculate_capacity(image: np.ndarray) -> dict:
    """
    LSB yöntemi için kullanılabilir mesaj kapasitesini hesaplar.
    """

    total_pixels = image.size

    available_bits = max(0, total_pixels - 32)

    available_bytes = available_bits // 8

    return {
        "total_pixels": total_pixels,
        "available_bits": available_bits,
        "available_bytes": available_bytes
    }
