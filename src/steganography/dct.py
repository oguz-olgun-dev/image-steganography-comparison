
import numpy as np
from scipy.fft import dctn, idctn


# ==========================================
# 1. DCT AYARLARI
# ==========================================

BLOCK_SIZE = 8
QUANTIZATION_STEP = 10.0

# Zigzag sıralamasında orta frekans katsayıları.
# DC katsayısı (0, 0) kullanılmaz.
ZIGZAG_POSITIONS = [
    (0, 0),
    (0, 1), (1, 0),
    (2, 0), (1, 1), (0, 2),
    (0, 3), (1, 2), (2, 1), (3, 0),
    (4, 0), (3, 1), (2, 2), (1, 3), (0, 4),
    (0, 5), (1, 4), (2, 3), (3, 2), (4, 1), (5, 0),
    (6, 0), (5, 1), (4, 2), (3, 3), (2, 4),
    (1, 5), (0, 6), (0, 7), (1, 6), (2, 5),
    (3, 4), (4, 3), (5, 2), (6, 1), (7, 0)
]

# İlk 10 katsayıyı atlayıp sonraki 26 katsayıyı kullanıyoruz.
DCT_POSITIONS = ZIGZAG_POSITIONS[10:36]


# ==========================================
# 2. YARDIMCI FONKSİYONLAR
# ==========================================

def _message_to_bits(message):
    """Metni 32 bit uzunluk başlığı ve mesaj bitlerine dönüştürür."""

    message_bytes = message.encode("utf-8")

    header = len(message_bytes).to_bytes(4, byteorder="big")
    data = header + message_bytes

    return [
        (byte >> bit) & 1
        for byte in data
        for bit in range(7, -1, -1)
    ]


def _qim_embed(coefficient, bit, step):
    """Bir biti DCT katsayısına QIM yöntemiyle gömer."""

    if bit == 0:
        return round(coefficient / step) * step

    return round((coefficient - step / 2) / step) * step + step / 2


def _validate_cover(image):
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("DCT yalnızca gri tonlamalı 2D görüntü kabul eder.")
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("DCT görüntüsü boş olmamalı ve uint8 olmalıdır.")
    height, width = image.shape
    if height % BLOCK_SIZE != 0 or width % BLOCK_SIZE != 0:
        raise ValueError("Görüntü boyutları 8'in katı olmalıdır.")
    return image


def calculate_dct_capacity(image):
    """Görüntünün taşıyabileceği maksimum mesaj boyutunu byte olarak hesaplar."""

    image = _validate_cover(image)
    height, width = image.shape

    block_count = (height // BLOCK_SIZE) * (width // BLOCK_SIZE)
    total_bits = block_count * len(DCT_POSITIONS)

    # İlk 32 bit mesaj uzunluğu için kullanılır.
    return max(0, (total_bits - 32) // 8)


# ==========================================
# 3. DCT ENCODE
# ==========================================

def encode_dct(image, message, quantization_step=QUANTIZATION_STEP):
    """
    Mesajı 8x8 DCT bloklarının orta frekans katsayılarına gömer.

    Parameters
    ----------
    image : numpy.ndarray
        Gri tonlamalı giriş görüntüsü.
    message : str
        Gizlenecek metin.
    quantization_step : float
        QIM nicemleme aralığı.

    Returns
    -------
    numpy.ndarray
        Stego görüntü.
    """

    image = _validate_cover(image)
    if not np.isfinite(quantization_step) or quantization_step <= 0:
        raise ValueError("Quantization step sonlu ve sıfırdan büyük olmalıdır.")
    height, width = image.shape

    bits = _message_to_bits(message)

    capacity = calculate_dct_capacity(image)

    if len(bits) > (height // BLOCK_SIZE) * (width // BLOCK_SIZE) * len(DCT_POSITIONS):
        raise ValueError(
            f"Mesaj kapasiteyi aşıyor. Maksimum kapasite: {capacity} byte"
        )

    stego_image = image.copy()
    bit_index = 0

    for row in range(0, height, BLOCK_SIZE):
        for col in range(0, width, BLOCK_SIZE):
            if bit_index >= len(bits):
                return stego_image

            original = image[row:row + BLOCK_SIZE, col:col + BLOCK_SIZE].astype(np.float64)
            count = min(len(DCT_POSITIONS), len(bits) - bit_index)
            wanted = bits[bit_index:bit_index + count]
            candidate = None

            # Aşırı parlak/karanlık bloklarda QIM değişiklikleri kırpılabilir.
            # Küçük bir parlaklık kaydırmasıyla yeniden dene; her denemeyi
            # nihai uint8 piksel değerlerinden tekrar DCT alarak doğrula.
            for offset in (0, -8, 8, -16, 16, -24, 24, -32, 32):
                shifted = original + offset
                if shifted.min() < 0 or shifted.max() > 255:
                    continue
                coeff = dctn(shifted, type=2, norm="ortho")
                for j in range(count):
                    pos = DCT_POSITIONS[j]
                    coeff[pos] = _qim_embed(coeff[pos], wanted[j], quantization_step)

                reconstructed = idctn(coeff, type=2, norm="ortho")
                candidate_pixels = np.clip(np.rint(reconstructed), 0, 255).astype(np.uint8)
                check = dctn(candidate_pixels.astype(np.float64), type=2, norm="ortho")
                decoded = [
                    _qim_decode_local(check[DCT_POSITIONS[j]], quantization_step)
                    for j in range(count)
                ]
                if decoded == wanted:
                    candidate = candidate_pixels
                    break

            if candidate is None:
                raise ValueError(
                    f"DCT bitleri blokta korunamadı: satır={row}, sütun={col}. "
                    "Daha düşük kapasite, farklı katsayılar veya farklı QIM adımı deneyin."
                )
            stego_image[row:row + BLOCK_SIZE, col:col + BLOCK_SIZE] = candidate
            bit_index += count

    return stego_image


def _qim_decode_local(coefficient, step):
    zero = round(coefficient / step) * step
    one = round((coefficient - step / 2) / step) * step + step / 2
    return int(abs(coefficient - one) < abs(coefficient - zero))
