from unittest.mock import Mock

import numpy as np
import pytest

from src.extraction import extractor


# ==========================================
# NORMAL MESAJ CIKARMA TESTLERI
# ==========================================

@pytest.mark.parametrize(
    'method',
    ['LSB', 'DCT', 'DWT']
)
def test_decode_message_dispatch(monkeypatch, method):

    image = np.zeros((8, 8), dtype=np.uint8)
    decoder = Mock(return_value='Hello')

    monkeypatch.setattr(
        extractor,
        f'decode_{method.lower()}',
        decoder
    )

    result = extractor.decode_message(method, image)

    assert result == 'Hello'

    if method == 'DCT':
        decoder.assert_called_once_with(
            image,
            quantization_step=10.0
        )
    else:
        decoder.assert_called_once_with(image)


# ==========================================
# HAM PAYLOAD TESTLERI
# ==========================================

@pytest.mark.parametrize(
    'method',
    ['LSB', 'DCT', 'DWT']
)
def test_extract_payload_bits_dispatch(monkeypatch, method):

    image = np.zeros((8, 8), dtype=np.uint8)
    payload = [0, 1, 0, 0, 0, 0, 0, 1]
    reader = Mock(return_value=payload)

    monkeypatch.setattr(
        extractor,
        f'extract_{method.lower()}_payload_bits',
        reader
    )

    result = extractor.extract_payload_bits(
        method,
        image,
        message_bytes=1
    )

    assert result == payload

    if method == 'DCT':
        reader.assert_called_once_with(
            image,
            1,
            quantization_step=10.0
        )
    else:
        reader.assert_called_once_with(image, 1)


# ==========================================
# DCT AYAR VE HATA KONTROLLERI
# ==========================================

def test_custom_dct_step(monkeypatch):

    image = np.zeros((8, 8), dtype=np.uint8)
    decoder = Mock(return_value='A')
    reader = Mock(return_value=[0] * 8)

    monkeypatch.setattr(extractor, 'decode_dct', decoder)
    monkeypatch.setattr(extractor, 'extract_dct_payload_bits', reader)

    extractor.decode_message('DCT', image, quantization_step=12.0)
    extractor.extract_payload_bits('DCT', image, 1, quantization_step=12.0)

    decoder.assert_called_once_with(image, quantization_step=12.0)
    reader.assert_called_once_with(image, 1, quantization_step=12.0)


def test_decode_unknown_method():

    with pytest.raises(ValueError, match='Bilinmeyen yontem'):
        extractor.decode_message('UNKNOWN', None)


def test_extract_unknown_method():

    with pytest.raises(ValueError, match='Bilinmeyen yontem'):
        extractor.extract_payload_bits('UNKNOWN', None, 1)


def test_decode_error_propagation(monkeypatch):

    decoder = Mock(side_effect=ValueError('Decode failed'))
    monkeypatch.setattr(extractor, 'decode_lsb', decoder)

    with pytest.raises(ValueError, match='Decode failed'):
        extractor.decode_message('LSB', None)
