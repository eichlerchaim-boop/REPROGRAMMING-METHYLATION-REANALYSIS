# NO_REJUV

Reanalysis code accompanying a Matters Arising submission (draft: `MATTERS_ARISING_DRAFT.md`) responding to:

> Sarkar, T. J. et al. Transient non-integrative expression of nuclear reprogramming factors promotes multifaceted amelioration of aging in human cells. *Nat. Commun.* **11**, 1545 (2020). https://doi.org/10.1038/s41467-020-15174-3

This repository tests whether the DNA-methylation changes reported after transient partial reprogramming (GEO [GSE142439](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE142439)) are preferentially aligned with the biological structure that defines the epigenetic clocks used to measure "rejuvenation" (Horvath skin-and-blood / pan-tissue clocks), or are statistically indistinguishable from an undirected change of the same magnitude. Three independent permutation tests are implemented; all three find no significant alignment (see `MATTERS_ARISING_DRAFT.md` and `SUMMARY_NO_REJUV.md` for full results and discussion).

## Repository contents

| File | Role |
|---|---|
| `MAIN.py` | Downloads the raw GSE142439 series matrix from NCBI GEO; writes `GSE142439_metadata_clean.csv` and `GSE142439_beta_values.csv` |
| `GLICHER.py` | Cleans the raw GEO metadata into `GSE142439_full_metadata_clean.csv` |
| `CLIKER.py` | Runs the official Horvath v2 (skin & blood) clock on the local data via `biolearn`, as a sanity check |
| `NOIU.py` | **Test 1** — clock-weight axis-alignment permutation test (391 skin & blood clock CpGs), plus per-donor exact sign-flip test and cosine-similarity effect size |
| `MISHPAT.py` | **Test 2** — age-associated PCA-direction permutation test using GSE40279 as an external (blood) reference cohort, with R² and tissue-mismatch caveat |
| `SFF.py` | **Test 3** — positive/negative clock-coefficient asymmetry permutation test |
| `REPRO.py` | Reproduces the originally reported Horvath clock-score reduction directly from deposited metadata (paired before/after per donor) — run and read this first |
| `ROBUSTNESS_SECOND_CLOCK.py` | Repeats tests 1 and 3 with a second, independent clock (Horvath pan-tissue, 353 CpGs) to check whether results are clock-specific |
| `MATTERS_ARISING_DRAFT.md` | Draft manuscript text, table, and figure legend (incorporates two rounds of methodological review) |
| `MATTERS_ARISING_DRAFT_2.md`, `Scientific_Critique_GSE142439_HE.docx` | The two methodological critiques this draft was revised in response to |
| `SUMMARY_NO_REJUV.md` | Longer-form background, methodology, and results writeup (Hebrew) |
| `Figure1_Matters_Arising.png` | Composite 4-panel figure: (a) original-effect reproduction, (b–d) the three permutation-test histograms |
| `Reproduction_Original_Clock_Effect.png`, `Robustness_Second_Clock.png`, `Permutation_Test_*.png`, `Vector_Dysregulation_Analysis.png`, `Aging_Trajectory_Projection.png`, `Demethylation_Hypothesis.png` | Individual output figures from each script |

Not part of the analysis (unrelated scratch files — exclude before any public release): `JLGH.py` (text-to-speech utility), `KOLZ.html` (Collatz-conjecture visualizer).

## Requirements

Python 3.12. Install into a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install biolearn numpy pandas matplotlib scikit-learn seaborn
pip install torch --index-url https://download.pytorch.org/whl/cpu   # biolearn dependency
```

(`requirements.txt` in this directory pins the versions used to produce the reported results.)

## Reproducing the results

```bash
source .venv/bin/activate

python MAIN.py          # downloads GSE142439 (~260MB) - only needed once
python GLICHER.py        # cleans metadata

python REPRO.py                     # Reproduce the original clock-score reduction (~seconds) - run this first
python NOIU.py                      # Test 1: clock-weight axis alignment + per-donor sign-flip (~seconds)
python MISHPAT.py                   # Test 2: PCA age-associated direction (downloads GSE40279, ~656 samples - several minutes)
python SFF.py                        # Test 3: positive/negative site asymmetry (~seconds)
python ROBUSTNESS_SECOND_CLOCK.py   # Robustness: repeat tests 1 & 3 with the pan-tissue clock (~seconds)
```

Each script prints its permutation-test statistics to stdout and saves PNG figure(s). `Figure1_Matters_Arising.png` is assembled afterward by combining `Reproduction_Original_Clock_Effect.png` and the three `Permutation_Test_*.png` files into a 4-panel composite with `matplotlib` (panel a spans the top row, b–d in the bottom row).

## Data availability

Raw data are not re-hosted in this repository beyond what `MAIN.py` downloads at run time. Source data are public:
- GSE142439 (Sarkar et al. 2020 methylation data): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE142439
- GSE40279 (Hannum et al. 2013 natural-aging reference cohort): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279

`GSE142439_beta_values.csv` (~260MB, produced locally by `MAIN.py`) is excluded from version control / any Zenodo-GitHub git history — regenerate it by running `MAIN.py`, or use the archived copy in the Zenodo record's data files if disk-based upload is preferred over a git repo.

## License

[TODO — choose a license before public release. MIT is a reasonable default for code-only repositories; CC-BY for the writeup files.]

## Citation

If this code is useful, please cite the eventual Matters Arising (details to be added once published) and the original data source (Sarkar et al. 2020, above).
