import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def find_csv_file() -> Path:
    """Find the first CSV file in the current folder."""
    csv_files = list(Path(".").glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found in this folder. Put this script in the same folder as ddi_metadata.csv."
        )
    return csv_files[0]


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Detect the skin tone and malignancy columns."""
    possible_skin_cols = ["skin_tone", "fitzpatrick", "FST", "fst"]
    possible_malig_cols = ["malignant", "malignancy(malig=1)", "malignancy", "label"]

    skin_col = next((col for col in possible_skin_cols if col in df.columns), None)
    malig_col = next((col for col in possible_malig_cols if col in df.columns), None)

    if skin_col is None:
        raise ValueError(
            "Could not find the skin tone column. Check the printed column names."
        )

    if malig_col is None:
        raise ValueError(
            "Could not find the malignancy column. Check the printed column names."
        )

    return skin_col, malig_col


def map_skin_tone_groups(df: pd.DataFrame, skin_col: str) -> pd.DataFrame:
    """Map raw skin tone values into grouped Fitzpatrick categories."""
    skin_map = {
        "12": "Fitzpatrick I-II",
        "34": "Fitzpatrick III-IV",
        "56": "Fitzpatrick V-VI",
        "1-2": "Fitzpatrick I-II",
        "3-4": "Fitzpatrick III-IV",
        "5-6": "Fitzpatrick V-VI",
        "I-II": "Fitzpatrick I-II",
        "III-IV": "Fitzpatrick III-IV",
        "V-VI": "Fitzpatrick V-VI",
    }

    df = df.copy()
    df[skin_col] = df[skin_col].astype(str).str.strip()
    df["Skin Tone Group"] = df[skin_col].map(skin_map)
    df["Skin Tone Group"] = df["Skin Tone Group"].fillna(df[skin_col])

    return df


def convert_malignancy(value) -> str:
    """Convert malignancy values into Benign/Malignant labels."""
    value_str = str(value).strip().lower()
    if value_str in ["1", "malignant", "true", "yes"]:
        return "Malignant"
    if value_str in ["0", "benign", "false", "no"]:
        return "Benign"
    return str(value)


def build_summary(df: pd.DataFrame, malig_col: str) -> tuple[pd.Series, pd.DataFrame]:
    """Create total counts, crosstab, and summary table."""
    group_order = ["Fitzpatrick I-II", "Fitzpatrick III-IV", "Fitzpatrick V-VI"]

    df = df.copy()
    df["Diagnosis Group"] = df[malig_col].apply(convert_malignancy)

    total_counts = (
        df["Skin Tone Group"]
        .value_counts()
        .reindex(group_order)
        .fillna(0)
        .astype(int)
    )

    cross_tab = (
        pd.crosstab(df["Skin Tone Group"], df["Diagnosis Group"])
        .reindex(group_order)
        .fillna(0)
        .astype(int)
    )

    for col in ["Benign", "Malignant"]:
        if col not in cross_tab.columns:
            cross_tab[col] = 0

    cross_tab = cross_tab[["Benign", "Malignant"]]

    summary = cross_tab.copy()
    summary["Total Images"] = summary.sum(axis=1)

    grand_total = summary["Total Images"].sum()
    summary["Percent of Dataset"] = (summary["Total Images"] / grand_total * 100).round(1)
    summary["Malignant Rate (%)"] = (
        summary["Malignant"] / summary["Total Images"] * 100
    ).round(1)

    return total_counts, summary


def save_summary_table(summary: pd.DataFrame, filename: str = "ddi_summary_table.csv") -> None:
    """Save summary table as CSV."""
    summary.to_csv(filename)


def plot_total_images(total_counts: pd.Series, filename: str = "ddi_skin_tone_distribution.png") -> None:
    """Create and save bar chart for total images by skin tone group."""
    plt.figure(figsize=(8, 5))
    total_counts.plot(kind="bar")
    plt.title("DDI Dataset Distribution by Skin Tone Group")
    plt.xlabel("Skin Tone Group")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()


def plot_benign_malignant(summary: pd.DataFrame, filename: str = "ddi_benign_malignant_by_group.png") -> None:
    """Create and save stacked bar chart for benign vs malignant counts."""
    plot_data = summary[["Benign", "Malignant"]]
    ax = plot_data.plot(kind="bar", stacked=True, figsize=(8, 5))
    ax.set_title("Benign vs Malignant Cases by Skin Tone Group in DDI")
    ax.set_xlabel("Skin Tone Group")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()


def plot_malignant_rate(summary: pd.DataFrame, filename: str = "ddi_malignant_rate_by_group.png") -> None:
    """Create and save bar chart for malignant rate by skin tone group."""
    rate_data = summary["Malignant Rate (%)"]

    ax = rate_data.plot(kind="bar", figsize=(8, 5))
    ax.set_title("Malignant Case Rate by Skin Tone Group in DDI")
    ax.set_xlabel("Skin Tone Group")
    ax.set_ylabel("Malignant Rate (%)")
    ax.tick_params(axis="x", rotation=0)

    # Add value labels on top of bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()


def main() -> None:
    csv_path = find_csv_file()
    print(f"Using CSV file: {csv_path}")

    df = pd.read_csv(csv_path)

    print("\nColumns in the dataset:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    skin_col, malig_col = detect_columns(df)

    print(f"\nUsing skin tone column: {skin_col}")
    print(f"Using malignancy column: {malig_col}")

    df = map_skin_tone_groups(df, skin_col)
    total_counts, summary = build_summary(df, malig_col)

    print("\nSummary Table:")
    print(summary)

    save_summary_table(summary)
    plot_total_images(total_counts)
    plot_benign_malignant(summary)
    plot_malignant_rate(summary)

    print("\nFiles saved:")
    print("1. ddi_summary_table.csv")
    print("2. ddi_skin_tone_distribution.png")
    print("3. ddi_benign_malignant_by_group.png")
    print("4. ddi_malignant_rate_by_group.png")


if __name__ == "__main__":
    main()