"""
Ana deneyleri temiz bir klasörde yeniden çalıştırır.

Yeni CSV sonuçlarını önceki sonuçlarla karşılaştırır.
Ana projenin görüntülerini ve sonuçlarını değiştirmez.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

IMAGE_LIMIT = 100

# Deneyler bu sırayla çalıştırılır.
MODULES = [
    "run_lsb_sequential_keyed_dataset",
    "run_dct_dataset",
    "run_dwt_dataset",
    "run_jpeg_robustness",
    "run_noise_robustness",
    "run_chi_square_steganalysis",
    "run_rs_steganalysis",
    "run_dwt_preprocessing_audit",
]

# Eski sonuçlarla karşılaştırılacak CSV dosyaları.
FILES = {
    "LSB_DATASET": [
        "lsb_dataset_metrics.csv",
        "summary.csv",
    ],
    "DCT_DATASET": [
        "dct_dataset_metrics.csv",
        "dct_dataset_summary.csv",
    ],
    "DWT_DATASET": [
        "dwt_dataset_metrics.csv",
        "dwt_dataset_summary.csv",
    ],
    "JPEG_ROBUSTNESS": [
        "jpeg_robustness_metrics.csv",
        "jpeg_robustness_summary.csv",
    ],
    "NOISE_ROBUSTNESS": [
        "noise_robustness_metrics.csv",
        "noise_robustness_summary.csv",
    ],
    "STEGANALYSIS/CHI_SQUARE": [
        "chi_square_calibration.csv",
        "chi_square_metrics.csv",
        "chi_square_summary.csv",
        "chi_square_threshold.csv",
        "dataset_split.csv",
    ],
    "STEGANALYSIS/RS": [
        "rs_calibration.csv",
        "rs_metrics.csv",
        "rs_summary.csv",
        "rs_threshold.csv",
        "dataset_split.csv",
    ],
}

# JPEG deneyine bilerek eklenen yeni sütunlar.
JPEG_NEW_COLUMNS = {
    "baseline_raw_ber",
    "baseline_failed_images",
    "experiment_failed_images",
    "completed_experiments",
}


# ==========================================
# 2. ÇALIŞMA KLASÖRÜNÜ BELİRLE
# ==========================================

def get_work_directory():
    """Terminalden çıktı klasörünü alır ve kontrol eder."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path
    )

    args = parser.parse_args()
    work = args.output.resolve()

    # Eski bir klasörün üzerine yazılmasını engelle.
    # Yeni klasör ana projenin içinde de olmamalıdır.
    if work.exists() or work.is_relative_to(ROOT):
        parser.error(
            "Choose a new directory outside the project."
        )

    return work, parser


# ==========================================
# 3. TEMİZ DENEY ORTAMINI HAZIRLA
# ==========================================

def prepare_workspace(work, parser):
    """Kodları ve ilk 100 kaynak görüntüyü kopyalar."""

    source = ROOT / "data" / "original" / "BOSSbase"

    # Klasörü oluşturmadan önce görüntüleri kontrol et.
    missing = []

    for i in range(1, IMAGE_LIMIT + 1):

        image_path = source / f"{i}.pgm"

        if not image_path.is_file():
            missing.append(str(i))

    if missing:
        parser.error(
            "Missing BOSSbase images: " + ", ".join(missing)
        )

    work.mkdir(parents=True)

    # Yalnızca deney için gerekli kaynak kodları kopyala.
    # Python önbellek dosyalarını dahil etme.
    for folder in ("src", "experiments", "tests"):

        source_folder = ROOT / folder
        target_folder = work / folder

        shutil.copytree(
            source_folder,
            target_folder,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc"
            )
        )

    # Eski stego görüntüleri ve sonuçlar kopyalanmaz.
    # Yeni deney bunları sıfırdan üretecektir.
    target = work / "data" / "original" / "BOSSbase"

    target.mkdir(parents=True)

    for i in range(1, IMAGE_LIMIT + 1):

        source_image = source / f"{i}.pgm"
        target_image = target / f"{i}.pgm"

        shutil.copy2(
            source_image,
            target_image
        )


# ==========================================
# 4. ÇALIŞTIRILACAK KOMUTLARI HAZIRLA
# ==========================================

def build_commands():
    """Önce testleri, ardından deneyleri sıraya koyar."""

    # sys.executable mevcut sanal ortamın Python yoludur.
    test_command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/",
        "-q",
    ]

    commands = [
        ("pytest", test_command)
    ]

    for module in MODULES:

        command = [
            sys.executable,
            "-m",
            f"experiments.{module}",
        ]

        commands.append(
            (module, command)
        )

    return commands


# ==========================================
# 5. TESTLERİ VE DENEYLERİ ÇALIŞTIR
# ==========================================

def run_experiments(work):
    """Hazırlanan komutları yeni klasörde sırayla çalıştırır."""

    logs = work / "logs"
    logs.mkdir()

    commands = build_commands()

    # Windows'ta Türkçe hata mesajları log dosyasına
    # yazılırken kodlama hatası oluşmasını önle.
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"

    for name, command in commands:

        log_path = logs / f"{name}.log"

        print(
            f"Running {name}; log: {log_path}",
            flush=True
        )

        with log_path.open(
            "w",
            encoding="utf-8"
        ) as log:

            # Normal çıktı ve hata mesajları aynı loga yazılır.
            # Bir komut hata koduyla biterse sonraki deneye geçilmez.
            subprocess.run(
                command,
                cwd=work,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env,
                check=True
            )


# ==========================================
# 6. CSV DOSYASININ KONUMUNU BUL
# ==========================================

def locate_csv(root, directory, name):
    """İstenen sonuç dosyasının yolunu döndürür."""

    path = root / "results" / directory / name

    # Eski steganaliz klasörlerinde küçük harf kullanılmış
    # olabilir. İlk yol bulunamazsa alternatif yolu dene.
    if not path.is_file() and directory.startswith("STEGANALYSIS/"):

        alternative = directory.replace(
            "STEGANALYSIS/",
            "steganalysis/",
            1
        )

        path = root / "results" / alternative / name

    return path


# ==========================================
# 7. İKİ CSV DOSYASINI KARŞILAŞTIR
# ==========================================

def compare_csv(reference, actual):
    """Eski sütunların ve değerlerin korunduğunu doğrular."""

    old = pd.read_csv(reference)
    new = pd.read_csv(actual)

    # Eski sonuçlarda olup yeni sonuçlarda olmayan sütunlar.
    missing = set(old.columns) - set(new.columns)

    # Yeni sonuçlara eklenen sütunlar.
    extra = set(new.columns) - set(old.columns)

    # Yalnızca JPEG için belirlenen yeni sütunlara izin ver.
    allowed = set()

    if "jpeg_robustness" in reference.name:
        allowed = JPEG_NEW_COLUMNS

    unexpected = extra - allowed

    if missing or unexpected:
        raise AssertionError(
            f"Missing columns: {missing}; "
            f"unexpected new columns: {unexpected}"
        )

    # Yeni JPEG sütunları önceki CSV'de bulunmadığından,
    # karşılaştırmayı eski CSV'nin sütunlarıyla yap.
    comparable = new.loc[:, old.columns]

    # Çok küçük kayan nokta farklarına izin verilir.
    # rtol: göreli tolerans, atol: mutlak tolerans.
    pd.testing.assert_frame_equal(
        old,
        comparable,
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12
    )

    return sorted(extra)


# ==========================================
# 8. TEK BİR SONUÇ DOSYASINI DENETLE
# ==========================================

def check_result_file(work, directory, name):
    """Bir CSV karşılaştırmasının sonucunu kaydeder."""

    row = {
        "file": f"{directory}/{name}"
    }

    try:

        reference = locate_csv(
            ROOT,
            directory,
            name
        )

        actual = locate_csv(
            work,
            directory,
            name
        )

        added_columns = compare_csv(
            reference,
            actual
        )

        row["added_columns"] = added_columns
        row["status"] = "match"

    except Exception as exc:

        # Uyuşmazlık veya dosya okuma hatası varsa,
        # diğer CSV kontrollerine devam edilir.
        row["status"] = "difference"
        row["reason"] = str(exc)

    return row


# ==========================================
# 9. REGRESYON RAPORUNU OLUŞTUR
# ==========================================

def create_regression_report(work):
    """Listedeki bütün CSV dosyalarını kontrol eder."""

    report = []

    for directory, names in FILES.items():

        for name in names:

            row = check_result_file(
                work,
                directory,
                name
            )

            report.append(row)

    return report


def save_regression_report(work, report):
    """Karşılaştırma sonuçlarını JSON dosyasına kaydeder."""

    report_path = work / "regression_report.json"

    report_text = json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    )

    report_path.write_text(
        report_text,
        encoding="utf-8"
    )


# ==========================================
# 10. ANA PROGRAM
# ==========================================

def main():

    # 1. Terminalden yeni çalışma klasörünü al.
    work, parser = get_work_directory()

    # 2. Kaynak kodları ve görüntüleri kopyala.
    prepare_workspace(
        work,
        parser
    )

    # 3. Testleri ve deneyleri sırasıyla çalıştır.
    run_experiments(work)

    # 4. Eski ve yeni sonuçları karşılaştır.
    report = create_regression_report(work)

    # 5. Karşılaştırma raporunu kaydet.
    save_regression_report(
        work,
        report
    )

    # 6. Eşleşen ve farklı sonuçların sayısını hesapla.
    total = len(report)
    failed = 0

    for row in report:

        if row["status"] != "match":
            failed += 1

    matched = total - failed

    print(
        f"CSV comparison: {matched}/{total} match. "
        "See regression_report.json."
    )

    # Fark varsa program başarısız çıkış kodu döndürür.
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
