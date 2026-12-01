# Trial-count calibration for zero-shot EEG-to-image retrieval

Analysis and figure-generation code for *Trial count shapes confidence calibration in zero-shot EEG-to-image retrieval*.

## Reproduce the core results

Download [eeg-trial-count-calibration-v1.0.1-reproduction.zip](https://github.com/l2602424848-bit/eeg-trial-count-calibration/releases/download/v1.0.1/eeg-trial-count-calibration-v1.0.1-reproduction.zip) from the [v1.0.1 release](https://github.com/l2602424848-bit/eeg-trial-count-calibration/releases/tag/v1.0.1). Use the named release asset. GitHub's automatically generated Source code (zip) and Source code (tar.gz) contain the repository files only.

Unzip the reproduction asset, open a terminal in the extracted folder, and use Python 3.8 or later.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py --plots
~~~

The script validates the archived inputs, checks Table 1, reproduces the pooled Table 2b Brier contrast and interval, verifies the Table 5 held-out cost diagnostic, and recomputes the temperature-transfer and stopping comparisons. Numerical outputs go to results/, including results/result_check.json. The plots flag renders Supplementary Figs. S1 and S2.

## Statistical scope

- Table 2b resamples evaluation concept IDs jointly across the fixed evaluation cells and reports the mean and 2.5th–97.5th percentiles of the 4,000 bootstrap contrasts.
- Table 5 uses archived stopping outcomes after threshold matching. The code recomputes the mean trial count and final error from their counts. Fig. S2 separately evaluates locked threshold families and joint error–trial costs. Voluntary-stop precision is undefined when no path stops voluntarily.
- The numeric bundle begins with derived summaries after decoding and replay. Training, EEG preprocessing and threshold fitting from raw replay paths are upstream stages.

## Optional main-figure scripts

If you have the full plotting inputs from the study authors, place the figure_data/ folder next to the plotting scripts, then run python plot_main_figures.py and python plot_figures_1_3_4.py. The public numeric bundle contains the inputs for the statistics and the supplementary figures. Main-figure input checksums are listed in the manifest.

## Sources and licenses

[THINGS-EEG2](https://ww2.nemar.org/dataset/nm000232) and [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M) are the source datasets. Code uses the MIT License. See [DATA_TERMS.md](DATA_TERMS.md) for attribution and terms specific to the derived inputs.
