from pathlib import Path

import pandas as pd


def save_dataframe(
    dataframe,
    output_path
):
    """
    Pandas DataFrame'i UTF-8 BOM ile CSV olarak kaydeder.
    Excel'de Turkce karakter sorunlarini azaltir.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    return output_path


def save_results(
    results,
    output_path
):
    """
    Liste halinde tutulan experiment sonucunu
    DataFrame'e cevirip CSV olarak kaydeder.

    Ornek:
        results = [
            {"image": "1.pgm", "mse": 1.2},
            {"image": "2.pgm", "mse": 1.3},
        ]
    """

    dataframe = pd.DataFrame(
        results
    )

    save_dataframe(
        dataframe,
        output_path
    )

    return dataframe


def load_dataframe(
    csv_path
):
    """
    CSV dosyasini Pandas DataFrame olarak yukler.
    """

    csv_path = Path(
        csv_path
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV bulunamadi: "
            f"{csv_path}"
        )

    return pd.read_csv(
        csv_path
    )