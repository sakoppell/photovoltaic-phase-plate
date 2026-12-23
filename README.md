# Electron beam shaping with optically addressed photovoltaic membranes

Data and analysis code for

> S. A. Koppell, Y. Israel, A. J. Bowman and M. A. Kasevich, *Electron Beam Shaping with Optically Addressed Photovoltaic Membranes* (submitted to Physical Review Letters).

The scripts here reproduce every experimental number, table and figure panel of the Letter and its End Matter from the raw microscope images, along with the design model of the optically programmed spherical-aberration corrector (Fig. 3).

## Contents

```
data/                               raw images, Gatan DigitalMicrograph .dm3 (FEI Tecnai G2 F20, 200 kV, 2021-12-09)
  full_active_area.dm3              low-magnification image of the whole Pt/Ti patch (length calibration)
  HRTEMs/power_series/              patch-edge Fresnel fringes, laser power 0.05-2 mW
  HRTEMs/power_series_highpower/    patch-edge Fresnel fringes, laser power 1-9 mW
  Defocus_series_edge/SortedImages/ focal series at 10 mW
analysis/
  ppp_analysis.py                   analysis of the experiment (fringe shifts, device model fits, figures)
  dark_model_parameters.csv         stored laser-off model fits, read by default (see below)
  cs_corrector.py                   spherical-aberration corrector design (Fig. 3)
results/                            output of a clean run of both scripts: tables/*.csv, figures/*.png
```

**File names.** In the power series, the file name gives the laser power at the fiber input in mW (`0.4.dm3`, `2mW.dm3`). Laser-off reference frames are `0mW_initial`, `0mW`, `0mW_start` and `0mW_end`. Focal-series files are named `<pair><a|b>_<nominal defocus>mm_<power>mW.dm3`, where `a` and `b` give the acquisition order within a laser-off/laser-on pair. Acquisition times are read from the .dm3 metadata.

## Reproducing the results

Python 3.10 or later:

```
pip install -r requirements.txt
python analysis/ppp_analysis.py data --out results
python analysis/cs_corrector.py --out results
```

`ppp_analysis.py` runs in a few minutes. By default it reads the laser-off model fits, the slowest step, from `analysis/dark_model_parameters.csv`. Pass `--full` to redo those fits from scratch (about 10-25 min). `--stages` runs a subset of stages, and each script's docstring lists them. `cs_corrector.py` takes about 5 min, or seconds with `--quick`, which reuses the optimized defocus and roll-off and skips the sensitivity scans.

The `results/` folder was produced with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11 and ncempy 1.18.

## License

Code (`analysis/*.py`): MIT License, see `LICENSE`.
Data (`data/`) and results (`results/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `data/LICENSE`.

## Citation

If you use these data or code, please cite the paper above. Contact: M. A. Kasevich, kasevich@stanford.edu.
