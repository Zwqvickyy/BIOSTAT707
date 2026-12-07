I run pixi run --locked checkpoint1 from the BIOSTAT707 project folder. The checkpoint1.py file combines the Set A time-series data into set-a_long.csv. It then creates table1.csv for patient characteristics, such as their mean and sd, outcomes.csv for the outcome summary about patients percentage of death, and measurement_ranges.csv for checking the measurement ranges, and to check if there any ranges are rare or wrong. 
Next, it summarizes each patient’s measurements and saves the patient data in set-a_wide.csv. The missingness_map.png is a Proportion Missing per Variable plot showing the percentage of patients missing each measurement, and TroponinI miss the measurements most. The missingness_vs_death.csv compares the in-hospital death rate between patients with and without each measurement to check whether missingness may be related to the outcome.


## Checkpoint 2

Run from this project folder:

```powershell
pixi run --locked checkpoint2
```

This single command reads the original Set A files, runs nested cross-validation,
saves the final fitted pipeline and all out-of-fold predictions, and creates
`output/checkpoint2.pdf`. It uses a separate locked `cp2` environment and does not
run Checkpoint 1 or overwrite any of its files or outputs. First use may download
packages. See `CHECKPOINT2_README.md` for methods, output paths, and reproducibility.
Measured successful command wall time on this laptop: 11.04 minutes. The final forest uses 100 trees; tuning uses five outer and three inner folds. Runtime and package versions are recorded in `output/cp2/run_metadata.json`.

## Checkpoint 3

Run the following command from the project directory:
```
pixi run --locked checkpoint3
```

The runtime was 98.8 seconds on my laptop.

### Data

Download the datasets from [https://physionet.org/content/challenge-2012/1.0.0/](https://physionet.org/content/challenge-2012/1.0.0/)

Place the patient files in `data/set-a/`, `data/set-b/`, and `data/set-c/`. Place `Outcomes-a.txt`, `Outcomes-b.txt`, and `Outcomes-c.txt` in `data/`.

The original fitted model and supporting files are stored in `data/checkpoint3_artifacts/`.

### Output

The report is generated at `output/checkpoint3.pdf`. Supporting tables, figures, and predictions are saved in `output/cp3/`.
