# Skin tone representation in dermatology images

How evenly does the Diverse Dermatology Images (DDI) dataset represent skin tone groups, and how does the mix of diagnosis labels vary across them?

I used Python, pandas and Matplotlib to compare **656 image records** across three Fitzpatrick groups. The groups each account for roughly a third of the images, but the share labeled malignant varies by **7.5 percentage points** between the highest and lowest groups.

## Results

| Fitzpatrick group | Images | Share of dataset | Benign | Malignant | Malignant share within group |
|---|---:|---:|---:|---:|---:|
| I–II | 208 | 31.7% | 159 | 49 | 23.6% |
| III–IV | 241 | 36.7% | 167 | 74 | 30.7% |
| V–VI | 207 | 31.6% | 159 | 48 | 23.2% |
| **All groups** | **656** | **100%** | **485** | **171** | **26.1%** |

[Summary data](ddi_summary_table.csv) · [Image counts](ddi_skin_tone_distribution.png) · [Counts by diagnosis](ddi_benign_malignant_by_group.png)

![Share of images labeled malignant in each Fitzpatrick group](ddi_malignant_rate_by_group.png)

### Why this matters for model evaluation

A classifier that always predicted benign would score 76.8% accuracy in group V–VI and 69.3% in group III–IV while missing every malignant example. That difference comes entirely from the label mix. For a model evaluation, I would compare sensitivity and specificity within each group alongside overall accuracy.

These figures describe the images in this dataset. They cannot establish population disease prevalence or demonstrate bias in a trained model. The unit of analysis is an image, and multiple images could come from the same person.

## Reproduce the analysis

The [analysis script](data%20analysis.py) reads metadata only. It normalizes skin tone and diagnosis labels, builds a cross-tabulation and saves a CSV and three charts. Use Python 3.10+ and a local copy of the DDI metadata you have permission to use.

From the repository root, run the following in macOS or Linux. Use a fresh output directory because the script reads the first CSV it finds, and this repository already contains a summary CSV.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas matplotlib
workdir=$(mktemp -d)
cp "/path/to/ddi_metadata.csv" "$workdir/"
script="$PWD/data analysis.py"
(cd "$workdir" && MPLBACKEND=Agg python "$script")
echo "$workdir"
```

To test the workflow without downloading data, replace the `cp` line with this synthetic example.

```bash
printf 'skin_tone,malignant\n12,0\n12,1\n34,0\n56,1\n' > "$workdir/ddi_metadata.csv"
```

The example should produce group counts of 2, 1 and 1. For the published results, check that the three group totals add up to 656. Inspect any missing or unrecognized labels before interpreting a new dataset, as the summary retains only the three mapped groups and two diagnosis classes.
