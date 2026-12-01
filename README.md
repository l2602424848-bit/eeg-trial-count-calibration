# Trial-count calibration for zero-shot EEG-to-image retrieval

Analysis and figure-generation code accompanying the study *Trial count shapes confidence calibration in zero-shot EEG-to-image retrieval*. The scripts examine how temperature fitted at one repetition count transfers to another and compare stopping policies under matched threshold flexibility.

## Data and scope

The public repository contains the Python scripts and the input checksum manifest. The inputs are the archived, derived data from the study's companion reproduction package. If you have that package, copy its data, reference, and figure_data folders into this checkout. See the manifest for the expected input hashes.

The source datasets are [THINGS-EEG2](https://ww2.nemar.org/dataset/nm000232) and [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M). The source datasets alone do not supply the archived decoder scores and replay aggregates. This workflow begins after decoding and construction of the offline replay paths.

## Run

Use Python 3.8 or later with NumPy, pandas, Matplotlib and Pillow.

~~~sh
python -m pip install -r requirements.txt
python reproduce.py --plots
python plot_main_figures.py
python plot_figures_1_3_4.py
~~~

- reproduce.py checks Table 1, the pooled Table 2b Brier contrast and interval, the held-out cost diagnostic in Table 5, the cross-count transfer matrix, and the replay comparison under the same threshold families. It writes results/result_check.json and the accompanying CSV files. The plots option renders Supplementary Figs. S1 and S2.
- plot_main_figures.py draws main Figs. 2 and 6. plot_figures_1_3_4.py draws Figs. 1, 3 and 4. Both read figure_data and save PNG and PDF files to figures.
- For numeric verification alone, run python reproduce.py. The optional figure step requires the archived plotting inputs, including third-party stimulus images for the relevant panels.

## License

The repository code is provided under the MIT License. The upstream datasets, stimuli and companion inputs are governed by their respective terms.
