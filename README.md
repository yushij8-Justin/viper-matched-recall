# Matched recall in dense breast mammography

This code compares two ways to add recalls after a first reading. One strategy adds all previously unselected examinations flagged by an independent second reader. The other uses the first reader’s suspicion scores to add the same number of examinations. At the score boundary, tied examinations share the remaining places equally in expectation.

The target is the difference in recall among cancer cases, averaged across ordered reader pairs. The denominator includes cancer cases already recalled at the first reading. The comparison uses historical laboratory readings. It does not localise a lesion or estimate the effect of implementing a screening policy.

## Inputs stay outside this repository

Obtain the two original files from the [DIDSR VIPER release at revision 53db5bf25fe2](https://github.com/DIDSR/viperData/tree/53db5bf25fe2c4636c5742620b16a0175b9db7c0).

- [inst/data-raw/viperObs.csv](https://github.com/DIDSR/viperData/blob/53db5bf25fe2c4636c5742620b16a0175b9db7c0/inst/data-raw/viperObs.csv) contains the readings.
- [data/viperObs455.rda](https://github.com/DIDSR/viperData/blob/53db5bf25fe2c4636c5742620b16a0175b9db7c0/data/viperObs455.rda) supplies the official assignment fields. The CSV lacks the relative reader position needed to reconstruct the panels.

Save the original bytes in a separate input directory. Do not open and resave the CSV in spreadsheet software. The program checks both file hashes and runs offline. Please follow the source repository’s citation guidance and cite the [original VIPER study by Gallas and colleagues](https://doi.org/10.1117/1.JMI.6.1.015501).

## Reproduce the analysis

Use Python 3.12 and base R with `Rscript` on the path. The reference run used Python 3.12.16 and R 4.6.1. The Python dependencies are pinned in `requirements.txt`. Run these commands from this directory in a POSIX shell with an active Python 3.12 environment. Set the two example paths to local directories outside the repository. Use fresh output directories for each run.

```sh
python -m pip install -r requirements.txt
INPUT=/path/to/local/inputs
WORK=/path/to/local/work
python -B run.py --observations "$INPUT/viperObs.csv" \
    --allocation "$INPUT/viperObs455.rda" --output "$WORK/results"
python -B tables.py --results "$WORK/results" --output "$WORK/tables"
python -B figures.py --results "$WORK/results" --output "$WORK/figures"
```

The analysis includes synthetic calibration and 20,000 bootstrap replicates. Set `--jobs 1` on the first command that runs `run.py` to limit concurrent calibration jobs. The runner uses a temporary directory beside the results directory for intermediate records. It removes the directory on normal completion or a handled error. After a forced termination, check the local work area for remaining temporary files.

## Verification and interpretation

- `prepare.py` checks the input schema, reconstructs panels and separates reference outcomes from reading decisions.
- `engine.py` constructs the matched lists before scoring them. A stratified bootstrap resamples cases jointly across all panels, reader pairs and roles. The primary interval holds readers fixed. The additional reader reweighting analysis describes sensitivity and is not a population confidence interval.
- `independent.R` recomputes ordered comparisons. `bootstrap_check.py` verifies the bootstrap using a separate algorithm. `aggregate_check.R` verifies arithmetic and interval construction from the output tables.
- `primary.csv` reports the primary estimate in percentage points. `diagnostics.csv` reports bootstrap diagnostics and the joint perturbation range. `sensitivity.csv` includes the main scenario and eight alternatives. The substudies overlap.
- `tables.py` generates the three formatted tables and the reader-pair supplement. `figures.py` draws the three analysis figures with portable fonts. Appearance may vary across rendering systems.

Run the synthetic checks without either data file. The final command below runs the calibration as a standalone step and requires a fresh external destination.

```sh
python -B controls.py
python -B test_design.py
python -B design.py --output "$WORK/design"
```

The code was developed with OpenAI Codex. Verification is computational. No clinical images were interpreted by the software. Keep all input records, intermediates, estimates, figures and manuscripts outside this code repository.
