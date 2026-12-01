# Trial-count calibration for zero-shot EEG-to-image retrieval

Analysis and figure-generation code for *Trial count shapes confidence calibration in zero-shot EEG-to-image retrieval*.

In zero-shot EEG-to-image retrieval, a decoder ranks candidate images from an EEG recording. Averaging repeated EEG trials can change how reliable the top-ranked prediction's confidence is. This project measures what happens when a confidence calibrator is fitted at one trial count and used at another. It also compares rules for deciding when to stop collecting trials, taking both retrieval error and trial count into account.

**[Download the runnable v1.0.1 reproduction ZIP](https://github.com/l2602424848-bit/eeg-trial-count-calibration/releases/download/v1.0.1/eeg-trial-count-calibration-v1.0.1-reproduction.zip)** · [Release notes](https://github.com/l2602424848-bit/eeg-trial-count-calibration/releases/tag/v1.0.1)

## Quick start

1. Download the named reproduction ZIP above and extract it. GitHub's automatic **Source code** archives contain the repository files only. The named ZIP also includes the derived inputs (`data/`) and reference results (`reference/`).
2. Open a terminal in the extracted folder containing `reproduce.py`. Use Python 3.8 or later and run:

   ```sh
   python -m pip install -r requirements.txt
   python reproduce.py --plots
   ```

3. Check for `PASS` in the terminal or `"status": "PASS"` in `results/result_check.json`. This means the numerical checks matched the archived references. The `--plots` flag also writes both supplementary figures as PNG and PDF files.

## What the figures show

### Confidence when trial counts change

![Supplementary Figure S1 showing confidence calibration when temperatures are transferred across trial counts in THINGS-EEG2 and Alljoined-1.6M.](temperature-transfer.png)

**Supplementary Fig. S1.** Rows give the trial count used to fit the softmax temperature. Columns give the trial count at evaluation. Outlined cells use the same count for both. The confidence gap is mean top-1 confidence minus observed top-1 accuracy. Positive gaps indicate overconfidence and negative gaps indicate underconfidence. In THINGS-EEG2, transferring from 80 trials to 1 yielded a gap of +18.75 percentage points, and transferring from 1 to 80 yielded −26.94 points. The corresponding gaps in the Alljoined-1.6M cohort were +2.57 and −2.00 points for 79-to-1 and 1-to-79 transfers, respectively.

The figure uses the released derived inputs. Panel a uses THINGS-EEG2 data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Panel b uses Alljoined-1.6M statistics under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [DATA_TERMS.md](DATA_TERMS.md) for full attribution.

### Error and trial cost when stopping early

![Supplementary Figure S2 showing held-out error versus mean trial count and the paired joint-cost contrast for two stopping scores.](stopping-operating-curves.png)

**Supplementary Fig. S2.** Panel a plots final error against the mean number of trials for policies selected on development data and evaluated on held-out data. Panel b compares the two-anchor confidence score with the static temperature score using the same varying-threshold family. Positive differences indicate higher joint cost for the two-anchor score at the shown trial penalties.

## Reproduction outputs

| Analysis | Output |
| --- | --- |
| Table 1 configuration-level checks, Table 2b pooled Brier-score contrast and interval, and Table 5 held-out cost diagnostic | `results/result_check.json` |
| Temperature transfer across trial counts (Supplementary Fig. S1) | `results/transfer_matrix.csv` and `results/temperature_transfer.{png,pdf}` |
| Held-out stopping policies and paired cost contrasts (Supplementary Fig. S2) | `results/heldout_levels.csv`, `results/heldout_paired_contrasts.csv` and `results/stopping_operating_curves.{png,pdf}` |

- **Table 2b.** The script jointly resamples evaluation concept IDs across fixed evaluation cells and reports the mean and 2.5th–97.5th percentiles of 4,000 bootstrap contrasts.
- **Table 5.** The script recomputes the mean trial count and final error from archived outcomes after threshold matching. Supplementary Fig. S2 evaluates development-locked threshold families separately. Voluntary-stop precision is undefined when no path stops voluntarily.
- **Reproduction scope.** The public bundle starts from derived summaries after decoding and replay. EEG preprocessing, decoder training and threshold fitting from raw replay paths are upstream stages. Main-figure plotting requires separate `figure_data/` inputs from the study authors. With those inputs next to the scripts, run `python plot_main_figures.py` and `python plot_figures_1_3_4.py`. Input checksums are listed in [manifest.json](manifest.json).

## Data and licensing

The source datasets are [THINGS-EEG2](https://ww2.nemar.org/dataset/nm000232) and [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M). The repository's Python code and code documentation are covered by the [MIT License](LICENSE). See [DATA_TERMS.md](DATA_TERMS.md) for dataset attribution and the terms governing the derived inputs.
