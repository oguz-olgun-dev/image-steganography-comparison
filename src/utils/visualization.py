from pathlib import Path

import matplotlib.pyplot as plt

from IPython.display import display


# ==========================================
# TEK METRIK GRAFIGI
# ==========================================

def plot_metric(
    dataframe,
    x_column,
    y_column,
    xlabel,
    ylabel,
    title,
    output_path=None,
    ylim=None,
    marker="o"
):
    """
    Tek bir metrik icin line plot olusturur.
    """

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        dataframe[x_column],
        dataframe[y_column],
        marker=marker,
        linewidth=2
    )

    plt.xlabel(
        xlabel
    )

    plt.ylabel(
        ylabel
    )

    plt.title(
        title
    )

    plt.xticks(
        dataframe[x_column]
    )

    if ylim is not None:

        plt.ylim(
            ylim
        )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    if output_path is not None:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()
    plt.close()


# ==========================================
# YONTEM KARSILASTIRMA GRAFIGI
# ==========================================

def plot_method_comparison(
    dataframes,
    labels,
    x_column,
    y_column,
    xlabel,
    ylabel,
    title,
    output_path=None,
    ylim=None
):
    """
    Birden fazla yontemin ayni grafikte
    karsilastirilmasini saglar.

    Ornek:
        dataframes = [
            lsb_df,
            dct_df,
            dwt_df
        ]

        labels = [
            "LSB",
            "DCT",
            "DWT"
        ]
    """

    if len(dataframes) != len(labels):

        raise ValueError(
            "dataframes ve labels "
            "ayni uzunlukta olmalidir."
        )

    plt.figure(
        figsize=(8, 5)
    )

    for dataframe, label in zip(
        dataframes,
        labels
    ):

        plt.plot(
            dataframe[x_column],
            dataframe[y_column],
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel(
        xlabel
    )

    plt.ylabel(
        ylabel
    )

    plt.title(
        title
    )

    if ylim is not None:

        plt.ylim(
            ylim
        )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    if output_path is not None:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()
    plt.close()


# ==========================================
# NOTEBOOK TABLO GOSTERIMI
# ==========================================

def display_table(
    table,
    title,
    decimals=6
):
    """
    Pandas DataFrame tablosunu baslikli ve
    bicimlendirilmis olarak notebook'ta gosterir.

    Parameters
    ----------
    table : pd.DataFrame
        Gosterilecek tablo.

    title : str
        Tablo basligi.

    decimals : int
        Ondalik basamak sayisi.
    """

    styled_table = (
        table.style
        .set_caption(title)
        .format(precision=decimals)
        .set_table_styles([
            {
                "selector": "caption",
                "props": [
                    ("font-size", "16px"),
                    ("font-weight", "bold"),
                    ("text-align", "center"),
                    ("caption-side", "top"),
                    ("padding", "12px"),
                ]
            }
        ])
    )

    display(styled_table)