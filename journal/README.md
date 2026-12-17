# Journal article: experiments and results

This directory contains what is needed to reproduce the numbers, tables and
figures of

> Ş. Yasun, *NPOR: a jet flavour tagger that explains its decision in graph
> spectral coordinates*, submitted to Computer Physics Communications.

The experiments use the NPOR code in `../DG-NPOR` without modifying it. They
read a trained model and the JetSet file and write tables. No experiment
retrains a model.

## Contents

| Path | Contents |
| --- | --- |
| `exp01_*.py` … `exp16_*.py` | The experiments. The docstring of each script states the question it answers. |
| `exp15_locked_test_AS_RUN.py` | The script that scored the locked test sample, unchanged. sha256 `b6c58d8d75208f4bf87e922a166eb8c1e9bea10f0008b68c56975825573ab715`, as recorded in `results/journal_results_v2/seed_42/exp15_locked_test/DECLARATION_AS_USED.json`. |
| `exp15_locked_test.py` | The same script after the run. Only one change was made: the check for an earlier scoring by the repository's own scorer now reads the `scored` field. Before, any existing status file was treated as a scoring. |
| `LOCKED_TEST_DECLARATION.json` | Settings fixed before the locked test sample was opened. sha256 `3fb313ebaa5126d93c81edef3fc096afe4dfaf0005a1190086e6655dbedb0d47`. |
| `npor_journal/` | Spectral readouts, working points and orbital input/output shared by the experiments. |
| `patches/apply_selection_fix.py` | The selection fix described below. It is already applied in this release. |
| `condor/` | HTCondor jobs used on CERN lxplus. |
| `aggregate_v2.py` | Combines the ten trained models into `results/aggregate/`. |
| `paper/collect_numbers.py` | Writes every number quoted in the paper to `numbers.json` and `NUMBERS.md`. |
| `paper/figures/` | Prepares the figure data and draws the four result figures. |
| `results/` | Outputs of all runs used in the paper: tables (CSV) and summaries (JSON). The only event-level file is the per-jet output of the locked test. |
| `tools/`, `run_dry_run.sh` | Builds a synthetic input file for testing the plumbing. Its numbers are not ATLAS results. |

## Code version

The ten models were trained with the code in `../DG-NPOR` with one change.
The final encoder is chosen on the operator-validation jets instead of the
development jets on which results are reported
(`patches/apply_selection_fix.py`). This change is applied in
`DG-NPOR/engines/dg_npor/run_self_configuring_nn_scan.py`.

For this release the repository's source hash (`workspace_source_sha256` in
`run_atlas_jetset_por.py`) is

    b238cb40c939d9dfdc693f529936c1e9ea89e31598653611b91bfaa890e8a40a

All ten trained models store this same value
(`results/runs_v2/seed_*/reproducibility_manifest.json`). The scorers of the
repository refuse a model whose stored hash differs from the code.

Two role names in the code differ from the names used in the paper. The first
development subset is called `derivative_gate`, and the second is called
`wp_validation`. The code also contains a derivative-based selection of
orbitals, written for a nonlinear readout. The paper does not use it.

## Data

The input is the ATLAS JetSet sample: CERN Open Data record 93940,
DOI [10.7483/OPENDATA.ATLAS.QG8W.TO8P](https://doi.org/10.7483/OPENDATA.ATLAS.QG8W.TO8P).

- File: `mc-flavtag-ttbar-small.h5`
- Size: 3 055 139 850 bytes
- Adler-32: `8d7e9098`
- Location on lxplus: `/eos/opendata/atlas/datascience/ATLAS-FTAG-2023-05/mc-flavtag-ttbar-small.h5`

The code checks the size and checksum of the file before it reads any jets.

## Environment

The runs were made on lxplus with the LCG_110 software view, which provides
Python 3.13:

    source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh

On another machine, install the packages listed in
`../DG-NPOR/requirements.txt`, `../DG-NPOR/requirements_training.txt` (for
training) and `requirements.txt`.

## Reproducing the paper

The batch scripts in `condor/` expect the following layout under a base
directory:

    export NPOR_BASE=/path/to/work
    ln -s /path/to/NPOR/DG-NPOR   $NPOR_BASE/DG-NPOR-fix
    ln -s /path/to/NPOR/journal   $NPOR_BASE/npor_journal

The models go to `$NPOR_BASE/runs_v2/seed_N` and the results to
`$NPOR_BASE/journal_results_v2/seed_N`. Copy the `.sh` and `.sub` files you
need to a directory of your own and submit them from there.

1. **Training and development measurements.** Submit `condor/seeds_v2.sub`.
   For the seeds 42 and 1–9, `run_seed_v2.sh` first trains a model:

       python engines/dg_npor/run_self_configuring_nn.py --preset quick \
           --sample 500000 --random-state SEED --h5-file FILE --output-dir MODEL

   It then runs exp03, exp05, exp06, exp08, exp09, exp10, exp11 and exp12
   on the development jets.

2. **Main setting, λπ = 0.** Submit `condor/exp16.sub`. This runs
   `exp16_lambda0_dev.py` for every seed.

3. **Synthetic test.** This step needs no ATLAS data:

       python exp13_synthetic_highauc.py --repo ../DG-NPOR --seeds 1 2 3 4 5 \
           --output results/exp13_synthetic_highauc

4. **Locked test sample.** Submit `condor/exp15.sub`. It runs
   `exp15_locked_test.py` with `LOCKED_TEST_DECLARATION.json` on the
   reference model (seed 42). The script records the hashes of the
   declaration and of itself before it reads any test jet. It refuses to run
   a second time on the same output.

5. **Numbers and figures.** This step reads only `results/`. It needs neither
   the data file nor the models:

       python aggregate_v2.py results results/aggregate
       python paper/collect_numbers.py results paper/out
       R=results/journal_results_v2/seed_42
       python paper/figures/prep_figure_data.py $R/exp16_lambda0_dev \
           $R/exp08_sensitivity $R/exp15_locked_test results/exp13_synthetic_highauc
       python paper/figures/make_figures.py

   Run on the archived `results/`, this step reproduces every number in
   `paper/out/numbers.json` and the data behind every figure of the paper
   exactly.

## Scripts not used in the paper

- `exp01`, `exp02`, `exp04` and `exp07` belong to earlier development stages.
  `exp05`, `exp09` and `exp13` replace them.
- `exp14` treats three classes (b, c and light jets). That study is left for
  a separate paper.
- `run_seed.sh`, `run_journal.sh`, `run_exp05.sh`, `run_exp06.sh` and
  `run_exp0809.sh` belong to a first round of runs, made before the selection
  fix. Their results are not used in the paper and are not included here.

Both kinds of script are kept so that the record is complete.

## Trained models

The reference model (seed 42), on which the locked test sample was scored,
is in `model/seed_42/`:

- `trained_self_configuring_dg_npor_v9.joblib`: the encoder, the landmark
  set, the eigensystem and the indices of all roles, including the jets of
  the locked test sample;
- `frozen_split_indices.npz`: the event split.

The metadata of all ten models are in `results/runs_v2/seed_*/`. The other
nine models are not archived; step 1 above trains them again. Check the
source hash of the code with

    python tools/source_hash.py ../DG-NPOR/engines/dg_npor

which must print the value given under *Code version*. The `.joblib` file is
a Python pickle: load it only from this archive, and with the package
versions of the LCG_110 view, since a pickle is tied to the library versions
that wrote it.
