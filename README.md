# NDSP | Neural signal compression for intracortical motor decoding

The accuracy of a reconstructed neural recording is often measured by how closely it resembles the original voltage waveform. For motor decoding, a more direct measure is how well the reconstructed signal predicts movement. We compared these measures across 28 reaching sessions in one macaque and examined how much data could be saved by compressing features extracted from the recordings. At the same data rate, Haar wavelets generally produced larger voltage errors than the discrete cosine transform but preserved more threshold crossings and yielded more accurate velocity estimates. Retaining only threshold crossing counts and spiking-band power reduced the data rate from 37.5 Mb/s to 92.8 kb/s without changing the predictions of any of the three decoders tested. A single measure of activity per electrode, the mean absolute delayed voltage difference (MAND), required 8.33 kb/s at four bits per update. With a recurrent neural network, four-bit MAND improved velocity prediction in all 28 sessions relative to counts and power. The difference was small for ridge regression and reversed for the Kalman filter. These comparisons show how the choice of compression method depends on which features of the recording are needed and how the decoder uses them.

[Background](docs/Background.md) · [Methods](docs/Methods.md) · [Results](docs/Results.md) · [Discussion](docs/Discussion.md)

![Transmission rate and velocity decoding by representation](results/figures/highlights/link_budget.png)

**Data rate and velocity prediction across 28 sessions.** **a**, Median data rate for each representation. **b**, Median test R² for each decoder. Lines show 95% confidence intervals obtained by resampling recording dates. The broadband and lossless (DEFLATE) conditions both use threshold crossings (TC) and spiking-band power (SBP). The principal components (PCs) were encoded at eight bits each.

## Using NDSP

The [notebook](neural_compression.ipynb) reads the included results [tables](results/tables/) directly. The original recordings are only required for retraining.

From the repository root, create a Python 3.12 environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Install the [analysis package](src/ndsp/) and launch JupyterLab.

```sh
python -m pip install -e .
python -m ipykernel install --sys-prefix --name ndsp --display-name "NDSP"
python -m jupyterlab neural_compression.ipynb
```

Select the **NDSP** kernel and run all cells with `MODE = "view"`. Set `SAVE = True` in the aggregate figure section to regenerate the [figures](results/figures/highlights/) in PNG and PDF. For individual traces, set `SHOW_SESSION` under **Explore one recording** to a listed identifier such as `"indy_20160921_01"` and rerun the remaining cells.

**Reproducing the experiments.** The following steps require the original recordings.

1. Run `python scripts/download_data.py` to retrieve and verify the paired recordings. Allow approximately 49 GB plus working space. For manual downloads, place the `.mat` and `.nwb` files listed in the [manifest](configs/recordings.csv) in `data/`.
2. Set `MODE = "run"` and execute the notebook with the default [settings](configs/default.json). Training can take many hours. The notebook resumes interrupted work from `.work/`. CPU execution is supported. For CUDA acceleration, use a compatible [PyTorch installation](https://pytorch.org/get-started/locally/).
3. Run `python scripts/verify_results.py reproduced/results` to compare the new output with the reference and recalculate scores from predictions. Recurrent training and execution times can vary across systems. Omit the directory argument to check the reference alone. Run `python -m unittest discover -s tests` for software tests.

For a single session, run `python scripts/download_data.py --session indy_20160921_01`. Set `REQUIRE_REFERENCE = False`, `NAMES = ["indy_20160921_01"]` and `OUTPUT = ROOT / "reproduced/pilot"`. Use a separate output directory for each modified design.

## Licensing and data attribution

The original software and accompanying documentation are distributed under the [MIT License](LICENSE). The source recordings and adapted data excerpts retain the separate license and attribution below. Third-party packages retain their respective licenses.

Joseph E. O’Doherty, Mariana M. B. Cardoso, Joseph G. Makin and Philip N. Sabes released [Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology](https://doi.org/10.5281/zenodo.3854034) and the [individual broadband supplements](configs/recordings.csv) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project selects recordings and electrodes, excerpts and transforms voltages, pools events and derives velocities and model outputs. The source data and adapted excerpts retain that attribution and license. No endorsement is implied.
