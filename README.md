# MAGIC Net

**MAGIC Net** (Masked, Adaptive, Growing, Intelligent, and Continuous Network)
is a Temporal Streaming Continual Learning (TSCL) architecture designed for
Evolving Streaming Time Series (ESTS). Inspired by Jean Piaget's theory of
cognitive development, it combines **assimilation** and **accommodation** to
adapt to concept drift while modeling temporal dependencies and preserving
previously acquired knowledge.

Following a drift alarm, MAGIC Net evaluates a temporary ensemble of adaptation
strategies. It assimilates new concepts by applying learnable sigmoid masks
bounded in [0, 1] to frozen recurrent parameters and learning concept-specific
classification heads. When reusing existing representations is insufficient,
it can accommodate the new concept by adding recurrent units, retaining the
expanded architecture only when it provides a sufficient predictive advantage.
An Ignore candidate also allows the network to continue learning without
structural adaptation, improving robustness to false drift alarms.

This repository provides the implementation of MAGIC Net, its ablations,
including Random MAGIC Net, and the experimental framework for reproducible
comparisons with GRU and LSTM backbones. The benchmark supports simulated
drift detection, Sentinel, supervised drift boundaries and delayed labels.

## Installation

Use Python 3.12 and the pinned environment on macOS Intel or Linux:

```bash
conda env create -f environment.yml
conda activate magicnet
python -m pip check
```

[environment.yml](environment.yml) installs CPU PyTorch from conda-forge;
[requirements.txt](requirements.txt) pins the Python dependencies. Use the same
package versions across machines. If an older Conda reports macOS 10.16 instead
of the actual OS version, use `SYSTEM_VERSION_COMPAT=0 conda env create -f environment.yml`.

## Data and repository structure

Download [datasets.zip](https://drive.google.com/file/d/12MjLQhkL-EAS1dd0RlxP0bJ5rvmHG6j5/view?usp=sharing)
and extract it in the project root. The benchmark uses three datasets, each with
20 stream configurations:

| Dataset | File prefix |
| --- | --- |
| AirQuality | `air_quality` |
| PowerConsumption | `energy` |
| Weather | `weather` |

Files follow `datasets/<dataset>_<configuration>conf_<train_or_test>.csv`.
Training files provide the online stream; test files contain 2,000 points per
concept for Continual Learning (CL) evaluation. CSVs contain numeric features,
`task` (ground-truth concept ID) and `target` (class label). An optional `batch`
column is not treated as an input feature during prequential evaluation. CL test
files use features followed by `task` and `target`, with task IDs starting at 1.

| Path | Contents |
| --- | --- |
| `models/magic/` | MAGIC Net, Random MAGIC Net, masked recurrent/linear layers and CL inference. |
| `models/crnn/` | cGRU and cLSTM base learners. |
| `models/cpnn/` | cPNN, DYNcPNN and CL inference. |
| `models/mh_crnn/` | MultiHeadCRNN ablations and CL inference. |
| `models/sml/` | Temporal augmentation for stream learners. |
| `models/utils_scl/` | Shared recurrent training utilities. |
| `detectors/` | Sentinel, simulated drift detector and EWMA utility. |
| `preprocessing/` | Adaptive min-max and standard scalers. |
| `evaluation/` | Runner, learner factories, evaluation, input preparation, campaign launcher and plotting. |
| `evaluation/campaigns/` | Benchmark and custom campaign configurations. |
| `tests/` | Model and evaluation regression tests. |

## Learners

Select recurrent learners by their exact registered names in `RNN_LEARNERS`.
Each selected method is instantiated for every architecture in `BASE_RNN`.

| Name | Description |
| --- | --- |
| `MAGIC_Net` | Multi-head MAGIC Net with capped sigmoid masks, Ignore, Mask-Random, Mask-Last (when available) and Expand. |
| `Random_MAGIC_Net` | Fixed random recurrent backbone; learns masks and task heads from the first concept, without expansion. |
| `MAGIC_Net_sh` | MAGIC Net with sigmoid masks and a shared classifier. |
| `MAGIC_Net_binary` | Multi-head MAGIC Net with binary masks. |
| `MAGIC_Net_binary_sh` | Single-head MAGIC Net with binary recurrent and classifier masks. |
| `MAGIC_Net_no_ignore` | MAGIC Net without the Ignore candidate. |
| `MAGIC_Net_no_expand` | MAGIC Net without recurrent expansion. |
| `MultiHeadCRNN_frozen` | Mask-free, multi-head ablation; HeadOnly and Expand use rollback and freeze existing recurrent weights. |
| `MultiHeadCRNN_learnable` | Mask-free, multi-head ablation with continually trainable recurrent weights; HeadOnly and Expand start from the current network. |
| `cRNN` | Continuously trained recurrent baseline, without drift-triggered column additions. |
| `cPNN` | Progressive recurrent network that adds a column at each drift notification. |
| `DYNcPNN` | Dynamic progressive recurrent network, comparing continued training, new columns and previously learned columns. |

MultiHeadCRNN always offers HeadOnly (new head), and can compare it against
Ignore and Expand. The frozen variant leaves newly added connections trainable;
historical heads remain usable after expansions. Single-head MAGIC variants
mask the recurrent weights/biases and classifier weights; historical classifier
biases are stored separately.

Optional `STREAM_LEARNERS` are `ARF` (Adaptive Random Forest), `HAT` (Hoeffding
Adaptive Tree), `ARF_TA` and `HAT_TA` (with temporal augmentation of past labels).
They are instantiated once per job rather than once per backbone.

### Random MAGIC Net

`Random_MAGIC_Net` is the ablation implemented by `RandomMagicNet` in
[models/magic/random_magic_net.py](models/magic/random_magic_net.py). It supports
GRU and LSTM, freezes recurrent weights and biases from initialization, learns
capped sigmoid masks and independent task heads from concept one, and never
expands. Unlike standard MAGIC, Mask-Last is available at the first drift.
Mask-Random, Mask-Last and optional Ignore use MAGIC's common rollback,
selection, logging and retention machinery. Retained concepts share the fixed
backbone and store masks and heads. CL inference uses `InferenceMagicNet`.

For a fair comparison, use the same untrained base-learner weights and the same
detection timestamps as standard MAGIC. Both methods can run in a single job:

```python
from evaluation.test import PARAMETERS, main

main(dict(PARAMETERS,
    PATHS=["datasets/weather_3conf"],
    PATH_PERFORMANCE="random_magic",
    BASE_RNN=["gru", "lstm"],
    RNN_LEARNERS=["MAGIC_Net", "Random_MAGIC_Net"],
))
```

This example reuses prepared inputs as specified by the manual defaults. It
produces separate GRU and LSTM results for each method. To run Random MAGIC in
any campaign, select `Random_MAGIC_Net` in the corresponding row's
`RNN_LEARNERS`; no separate runner is required. The same applies to the other
ablations, including `MAGIC_Net_binary_sh`.

## Running experiments

Run commands from the project root. The manual runner is
[evaluation/test.py](evaluation/test.py):

```bash
python -m evaluation.test
python -m evaluation.test --config path/to/job.json
```

The first command uses `PARAMETERS`; the second reads a complete job JSON with
the same keys (`null` represents Python `None`). Unlike a campaign, a job JSON
is not automatically merged with defaults.

By default, the runner expects pre-generated initial weights and detection
files. Prepare them as shown in [Campaigns](#campaigns), or run a standalone
experiment without requiring either archive. For example, to evaluate one
configuration with supervised drift notifications and fresh shared weights:

```python
from evaluation.test import PARAMETERS, main

main(dict(PARAMETERS,
    PATHS=["datasets/weather_1conf"],
    PATH_PERFORMANCE="example",
    USE_DETECTOR=False,
    LOAD_DETECTIONS=False,
    UPLOAD_BASE_LEARNER=False,
    SAVE_BASE_LEARNER=False,
))
```

## Parameters

The following defaults are the **manual runner's** `PARAMETERS` in
`evaluation/test.py`, not the defaults of the individual model constructors.
Campaign settings may override them.

### Input, evaluation and output

| Parameter | Default | Description |
| --- | --- | --- |
| `MODE` | `"local"` | `"local"` displays progress in the terminal; `"aws"` prints progress on separate lines and redirects manual stdout to a text file. Campaign jobs capture stdout and stderr independently. |
| `PATHS` | `datasets/weather_1conf` through `datasets/weather_10conf` | List of stream paths without `.csv`, `_train` or `_test`; a campaign sets one path per job. |
| `PATH_PERFORMANCE` | `""` | Results directory, relative to `PATH_PERFORMANCE_ROOT` or absolute. Each stream/job gets a subdirectory. |
| `PATH_PERFORMANCE_ROOT` | `"performance"` | Root for relative `PATH_PERFORMANCE` values. |
| `PATH_OUTPUT` | `"outputs"` | Root for manual AWS output and campaign logs. |
| `DO_CL` | `True` | Run CL evaluation after each prequential iteration, using `<path>_train.csv` and `<path>_test.csv`. With `False`, read `<path>.csv` for prequential evaluation only. |
| `ITERATIONS` | `1` | Number of repetitions per stream, each with fresh learner instances. |
| `WRITE_CHECKPOINTS` | `True` | Write task-boundary and final CL checkpoints to disk; in-memory CL evaluation still works when disabled. |
| `PREPROCESS` | `None` | Optional Python preprocessor exposing `preprocess(x)` and `reset()`. Applied to numeric learners during prequential evaluation; the manual runner does not forward it to CL. Use `null` in job JSON. |
| `DELAY_PARAM` | `None` | Label delay in data points. `0` means immediate labels; `None` resolves to the dataset default. |
| `CALLBACK_FUNC` | `None` | Optional Python callback after each prequential iteration; `DO_CL=True` uses the CL evaluator instead. Use `null` in job JSON. |
| `OUTPUT_FILE` | `None` | Manual AWS log basename (without `.txt`); inferred from the first stream and simulated detector rates when unset. |
| `SUFFIX` | `""` | String appended to result filenames; use a leading underscore, e.g. `"_trial2"`, for consistent naming across evaluators. |
| `JOB_NAME` | `None` | Optional results subdirectory name; set by the campaign launcher. Leave unset for normal manual runs. |

### Drift detection

| Parameter | Default | Description |
| --- | --- | --- |
| `USE_DETECTOR` | `True` | Use simulated or Sentinel detections. `False` uses the supervised `task` boundaries in a manual run. |
| `DETECTOR_SIMULATOR_PRECISION` | `0.75` | Target fraction of simulated alarms corresponding to true drifts. Use fractions, not percentages. |
| `DETECTOR_SIMULATOR_RECALL` | `1` | Target fraction of true drifts triggering simulated alarms. Set both rates to `None` for Sentinel. |
| `DETECTOR_SIMULATOR_MIN_DELAY` | `0` | Inclusive lower bound on simulated true-alarm delay, in data points. |
| `DETECTOR_SIMULATOR_MAX_DELAY` | `1000` | Exclusive upper bound on simulated delay; also determines simulated rollback settings. |
| `LOAD_DETECTIONS` | `True` | Replay saved detection indices; a missing file is an error. When disabled, run the selected detector live or use supervised boundaries. |
| `PATH_LOAD_DETECTIONS` | `"detections"` | Root of saved alarm files; `None` uses the results root. |

The simulator rounds the number of alarms to integers. Even precision/recall
`[1, 1]` can have a detection delay of 0–999 points with the default delay
bounds; it is not equivalent to supervised drift detection. True task boundaries
create CL checkpoints even when the learners adapt to a different detection
signal. Simulated alarms and supervised boundaries are applied before
prediction; Sentinel and replayed Sentinel alarms are applied after prediction
and before training.

### Base learners and dimensions

| Parameter | Default | Description |
| --- | --- | --- |
| `SAVE_BASE_LEARNER` | `True` | Save initial weights and metadata when initializing new base learners; loaded archives are not overwritten. |
| `PATH_BASE_LEARNER` | `""` | Root of initialization archives, relative to `base_learner/` or absolute. |
| `UPLOAD_BASE_LEARNER` | `True` | Load saved initial weights into fresh learners. Missing or incompatible files raise an error. Set `False` to initialize new weights. |
| `BASE_RNN` | `["gru"]` | Recurrent architectures: `["gru"]`, `["lstm"]`, or `["gru", "lstm"]`. |
| `SEQ_LEN_PARAM` | `None` | Recurrent input sequence length (at least 2); `None` uses the dataset default. |
| `BATCH_SIZE_PARAM` | `None` | Number of labeled points per training minibatch; `None` uses the dataset default. |
| `HIDDEN_SIZE_PARAM` | `{"gru": None, "lstm": None}` | Initial hidden size per architecture; `None` uses the dataset/architecture default. |
| `MAX_OLD_LABELS` | `20` | Upper bound on temporal augmentation order; the runner uses `min(seq_len - 1, MAX_OLD_LABELS)`. |
| `NUM_CLASSES` | `None` | Number of class outputs; `None` uses the dataset default. |

The base-learner archives follow `<root>/<gru_or_lstm>/<dataset_file_stem>.pt`,
e.g. `base_learner/gru/weather_3conf_train.pt`. They contain only initial
recurrent and classifier weights and architecture/dimension metadata, not
optimizers, metrics or learned state. Recreate archives (preferably in a new
root) when changing dimensions. Each learner receives an independent copy.

#### Dataset-dependent defaults

Resolved by [evaluation/default_parameters.py](evaluation/default_parameters.py)
and the runner for the three benchmark datasets (ordinary, non-`future` streams):

| Setting | AirQuality | PowerConsumption | Weather |
| --- | ---: | ---: | ---: |
| Sequence length | 10 | 48 | 11 |
| Minibatch size | 128 | 128 | 128 |
| Initial GRU hidden size | 25 | 25 | 25 |
| Initial LSTM hidden size | 50 | 50 | 50 |
| GRU expansion width | 12 | 12 | 12 |
| LSTM expansion width | 25 | 25 | 25 |
| Input features (in the supplied CSVs) | 5 | 5 | 4 |
| Output classes | 2 | 2 | 2 |
| Label delay (points) | 0 | 0 | 0 |
| Temporal augmentation order | 9 | 20 | 10 |
| Sentinel rollback offset (points) | 1200 | 1200 | 2500 |
| Sentinel snapshot interval (points) | 500 | 500 | 750 |
| Sentinel ADWIN delta | 0.002 | 0.002 | 0.002 |

With simulation, the runner uses `int(max_delay + 0.15 * max_delay)` for the
rollback offset and half that offset (rounded down) for the snapshot interval:
1150 and 575 points with the default settings. With supervised notifications,
both rollback settings are `None`. Sentinel uses ADWIN with `clock=1`; for
AirQuality it continuously trains its ARF evaluator, while Weather and
PowerConsumption use a feature-augmented ARF trained for 6400 points per
concept before monitoring its errors without further training.

### Drift ensembles

Every architecture-specific dictionary must contain an entry for each enabled
architecture in `BASE_RNN`.

| Parameter | Default | Description |
| --- | --- | --- |
| `ENSEMBLE_BATCHES` | `{"gru": 50, "lstm": 50}` | Candidate comparison length in minibatches for MAGIC, MultiHeadCRNN and DYNcPNN. |
| `SELECTION_BATCHES` | `{"gru": 40, "lstm": 40}` | Rolling Cohen's Kappa window in minibatches for MAGIC and MultiHeadCRNN candidate selection. |
| `DYNCPNN_SELECTION_BATCHES` | `{"gru": 40, "lstm": 40}` | Rolling Cohen's Kappa selection window for DYNcPNN, in minibatches. |
| `HIDDEN_MULT` | `{"gru": None, "lstm": None}` | Additional recurrent units per expansion; `None` uses half the initial hidden size, rounded down. Random MAGIC never expands. |
| `ENSEMBLE_TH` | `{"gru": 1.05, "lstm": 1.05}` | Expansion Kappa must strictly exceed both the best non-expansion Kappa and that score multiplied by this value. |
| `SAVE_ENSEMBLE_MASKS` | `False` | For MAGIC variants, record the winner's effective masks on frozen recurrent weight connections at selection time in its choices log (excluding biases and the classifier). |

### Method selection

| Parameter | Default | Description |
| --- | --- | --- |
| `RNN_LEARNERS` | `["MAGIC_Net", "DYNcPNN", "cRNN"]` | Recurrent methods from the [learner registry](#learners). |
| `STREAM_LEARNERS` | `[]` | Optional stream-learning baselines from the same registry. |

## Campaigns

Six main benchmark configurations are provided in `evaluation/campaigns/`,
one per dataset/backbone pair (`air_quality_gru.json`, `energy_gru.json`,
`weather_gru.json` and their `_lstm.json` counterparts). They cover configurations
1–20 and several simulated detector conditions plus Sentinel. They override
manual settings to use AWS-style logging, saved weights and detections, and
architecture-specific result directories (`performance/gru/` or
`performance/lstm/`). The 100/100 condition includes a larger set of ablations.
For additional variants, use the same campaign format and learner registry.

A campaign JSON contains top-level runner overrides and these additional keys:

| Key | Meaning |
| --- | --- |
| `PATH_DATASET` | Dataset directory used to construct stream paths. |
| `CAMPAIGN` | List of experiment rows with the following fields. |
| `DATASET` | Dataset prefix, e.g. `weather`. |
| `CONFIGURATIONS` | Explicit list, e.g. `[1, 3, 5]`, or inclusive range `{"RANGE": [1, 20]}`. |
| `DETECTOR` | `[precision, recall]` for simulation, `"sentinel"`, or `"supervised"` / `false` for task boundaries. |
| `LOAD_DETECTIONS` | Whether to replay prepared detections for this row. |
| `RNN_LEARNERS` / `STREAM_LEARNERS` | Methods selected for this row, using the registered names. |

For example, save this as `evaluation/campaigns/random_magic_example.json` to
compare MAGIC and Random MAGIC on both backbones with a shared 100/100 signal:

```json
{
  "MODE": "aws",
  "PATH_DATASET": "datasets",
  "PATH_PERFORMANCE": "random_magic",
  "BASE_RNN": ["gru", "lstm"],
  "SAVE_BASE_LEARNER": false,
  "CAMPAIGN": [
    {
      "DATASET": "weather",
      "CONFIGURATIONS": {"RANGE": [1, 20]},
      "DETECTOR": [1.0, 1.0],
      "LOAD_DETECTIONS": true,
      "RNN_LEARNERS": ["MAGIC_Net", "Random_MAGIC_Net"],
      "STREAM_LEARNERS": []
    }
  ]
}
```

### Preparing and running campaigns

```bash
python -m evaluation.prepare_base_learner
python -m evaluation.prepare_detections
python -m evaluation.run_campaign --config evaluation/campaigns/weather_gru.json --workers 4
```

The preparation commands scan all single-campaign JSON files in
`evaluation/campaigns/` and skip existing archives. Initial weights are prepared
sequentially; detections use four workers and can be shared across backbones.
Use matching settings for preparation and evaluation, especially when changing
model dimensions, delay or detector parameters. Preparation uses the standard
`performance/` root for relative result paths, so keep
`PATH_PERFORMANCE_ROOT="performance"` or explicitly specify input/result paths.

Saved detections use `<PATH_LOAD_DETECTIONS>/<job>/drifts.pkl` (a list of detection
lists; the runner reuses the first list). If a campaign uses its result root for
prepared detections, the input filename is `prepared_drifts.pkl` to avoid
confusing it with the output `drifts.pkl`. Manual jobs use the stream name plus
simulated detector suffix (no automatic `_sentinel` suffix); use campaigns for
consistent prepared Sentinel filenames, or set `JOB_NAME` explicitly for a
single manual stream.

The launcher uses `--workers 4` by default. Within each campaign, jobs are queued
100/100 first, then Sentinel, then other detector conditions by descending
precision and recall, then supervised; configuration numbers are ordered
numerically within each priority. The launcher also accepts a JSON array of
campaigns in a single shared worker queue, with common `PATH_OUTPUT`. Use
separate result paths to avoid collisions between campaigns with the same job
names. The preparation scripts expect individual campaign objects, not arrays.

For `weather_gru.json`, job names follow `<dataset>_<conf>conf_<detector>` (e.g.
`weather_3conf_75prec_100rec`), and the logs/results have this layout:

```text
outputs/weather_gru/queue.log
outputs/weather_gru/status.txt
outputs/weather_gru/processes/weather_3conf_75prec_100rec.log
performance/gru/weather_3conf_75prec_100rec/
```

Status is refreshed at each transition. Detection preparation uses the same
log structure under `outputs/prepare_detections/`. Logs are appended on reruns;
result files with the same names can be overwritten, so use a separate results
path or suffix for independent experiments.

## Results and visualization

The prequential evaluator predicts before learning each point, reports balanced
accuracy (`accuracy`) and Cohen's Kappa (`kappa`), and logs cumulative,
per-concept and rolling metrics (10 and 50 minibatches by default). CL evaluates
the checkpoint from the end of each true concept on the test data of every
concept. Historical-candidate selection uses observed labels, not task IDs, without
retraining the recurrent weights.

| File (optional suffix omitted) | Contents |
| --- | --- |
| `performance.pkl` | Per-point metrics for each learner/iteration, true drift indices, serialized model size and learning durations (microseconds). |
| `predictions.pkl` | Prequential predictions by learner and iteration. |
| `drifts.pkl` | Detection timestamps by iteration. |
| `choices_<learner>.pkl` | Drift decisions, candidate selection scores, retention details and optional mask snapshots. |
| `ensemble_perf_<learner>.pkl` | Candidate Kappa histories (cumulative, rolling 10-minibatch and selection windows). |
| `checkpoints_it<iteration>.pkl` | Task-boundary and final CL checkpoints, when `WRITE_CHECKPOINTS=True`. |
| `metric_tables.pkl` | CL concept-by-concept accuracy/Kappa matrices and model sizes. |
| `cl_metrics.pkl` | CL `average`, `a_metric` and `bwt` summaries by learner, metric and iteration. |
| `cl_predictions.pkl` | CL predictions on each test concept for each training checkpoint. |
| `time.txt` | Iteration start/end timestamps. |

Recurrent names include the architecture (`MAGIC_Net_gru`,
`Random_MAGIC_Net_lstm`, etc.); prequential dictionaries append `_anytime`.
Choice and ensemble log filenames use lowercase names and contain the latest
written iteration only. CL has no learning-time metric. See
[evaluation/prequential_evaluation.py](evaluation/prequential_evaluation.py) and
[evaluation/cl_evaluation.py](evaluation/cl_evaluation.py) for the exact schemas.

Plot MAGIC's Kappa, detection/decision intervals and candidate histories from a
completed experiment:

```bash
python -m evaluation.plot_magic_ensemble performance/gru/weather_3conf_100prec_100rec \
  --model MAGIC_Net_gru --mode cumulative --save magic_performance.pdf
```

`--mode rolling` uses the 10-minibatch rolling window by default.
`--batch-size` (128), `--delay` (0), `--suffix` (empty) and `--iteration` (-1,
latest) must match the saved run. `--show-details` adds a concept-end frozen-mask
panel and boxes for hidden size, pooled heads and archived backbones; it requires
checkpoints but not `SAVE_ENSEMBLE_MASKS=True`. `--trim-between-events` compresses
long gaps, keeping `--context-batches` (default 5) minibatches at each end.
`--paper` applies SciencePlots, `--no-tex` avoids a LaTeX dependency, and
`--graphical-abstract` with `--paper` enables the compact layout. Use `--help`
for all options. The Python function `plot_magic_ensemble()` returns the figure
and axes and accepts explicit `ensemble_intervals` for pending/forced decisions
whose timestamps cannot be inferred from logs.

## Python API

`evaluation.parameter_config.Config` supplies factories with independent shared
base-learner copies. Set `base_rnn="gru"`, `"lstm"` or a list of both. If both are
configured, specify `rnn` when calling a single-model factory.

```python
from evaluation.parameter_config import Config

cfg = Config(base_rnn="gru")
cfg.set_params(num_features=4, hidden_size=25, seq_len=11, output_size=2)
model = cfg.create_magic_net()
random_model = cfg.create_random_magic_net()
```

Direct `Config()` defaults to LSTM, sequence length 10, hidden size 50, batch
size 128, two features/classes, ensemble length 50 and selection windows 25
(MAGIC/MultiHeadCRNN) and 50 (DYNcPNN). The manual runner replaces these with the
dataset and experiment defaults above.

Alternatively, instantiate `MagicNet`, `RandomMagicNet`, `MultiHeadCrnn` or
`DynamicCPNN` directly. Important constructor defaults not exposed as top-level
runner keys are:

| Option | Default / behavior |
| --- | --- |
| `model_class` | MAGIC/Random MAGIC infer the architecture from the supplied base learner, otherwise GRU (`PiggyBackGRU`); use `PiggyBackLSTM` for direct LSTM construction. |
| `base_learner_weights` | `None`; optionally provide a cPNN or recurrent column to copy its initial weights and dimensions. |
| `device` | CPU (`None` in the constructor). |
| `lr` | `0.01` (Adam). |
| `train_epochs` / `train_verbose` | `10` / `False`. |
| `input_size` / `output_size` | `4` / `2` for direct MAGIC construction. |
| `hidden_size` / `seq_len` / `batch_size` | `25` / `5` / `128` for direct MAGIC construction. |
| `threshold_fn` | `"sigmoid"` (capped); `"binarizer"` for binary masks. |
| `multi_head` | `True` in MAGIC; required in Random MAGIC. |
| `ignore_option` / `expand_option` | `True` / `True` in MAGIC and MultiHeadCRNN; expansion is always disabled in Random MAGIC. |
| `freeze_backbone` | `True` for direct MultiHeadCRNN. |
| `ensemble_batches` / `selection_batches` | `50` / `40` for direct MAGIC and MultiHeadCRNN; both `50` for direct DYNcPNN. |
| `hidden_mult` / `ensemble_th` | `None` (half the actual initial hidden size) / `1.05` for MAGIC and MultiHeadCRNN. |
| `checkpoint_freq` / `drift_delay` | `500` / `1500` labeled points for direct MAGIC; overridden by the experiment's detector settings. |
| `grace_period` | `5000` labeled points for MAGIC and DYNcPNN; suppresses new comparisons at startup and around adaptation. |
| `data_points_previous_concept` | `1000` labeled points for retention/forgetting checks in MAGIC and DYNcPNN. |
| `minimum_k_difference` | `0.04` additive Kappa advantage, with a strictly positive advantage for MAGIC retention after Ignore; also used by DYNcPNN for new-column acceptance/retention. |
| `reset_data_points` | `False`; keep temporal context when discarding a partial minibatch at an accepted drift. `True` clears the context. |
| `save_ensemble_masks` | `False`; optional MAGIC selection-time frozen-weight mask logging. |
| `store_models` / `max_models` | `True` / `4` for DYNcPNN's model pool, including the active model. |
| `name` | Model-specific diagnostic identifier; Config factories append the variant/architecture. |

For direct streaming, use the same timestamp for prediction and its label:

```python
prediction = model.predict_one(x_t, timestamp=t)
# When the label arrives:
model.learn_one(x_t, y_t, timestamp=t)
# When a drift is detected:
model.add_new_column()
```

The evaluator manages timestamps automatically. MAGIC task IDs start at 1,
independently of the dataset's initial task label. Training minibatches are
managed internally. Mask-Last initializes newly frozen sigmoid masks to `0.9`;
historical mask padding disables connections added by later expansions. The
low-level masked layers also accept `recurrent_mask_weights` and
`linear_mask_weights` (both default `None`) to supply initial mask values.

MAGIC and MultiHeadCRNN use `InferenceMagicNet` and
`InferenceMultiHeadCRNN`, respectively, to reconstruct historical candidates
and select among them online using label updates. Their default
`ensemble_data_points=500` retains the best candidate after 500 updates; `-1`
keeps the comparison throughout inference. `rolling_window=None` uses
cumulative Kappa; a positive window uses rolling Kappa in observations.
DYNcPNN defaults to `inference_ensemble_data_points=500`; direct
`InferenceCPNN` defaults to 256 label updates. CL resolves pending comparisons
on copies, resets temporal context, and treats recurrent warm-up predictions as
class zero.

For full MAGIC/Random MAGIC/MultiHeadCRNN training state, including pending
comparisons, optimizers and labels, use `pickle.dump(model, file)` and
`pickle.load(file)` with trusted files. `get_state_dict()` returns `None` during
an active comparison and is not a full training checkpoint. Model/evaluator
pickles should be loaded with compatible code and dependency versions.

## Regression tests

For example, run the model and shared-initialization regression tests with:

```bash
python -m pytest tests/test_random_magic_net.py tests/test_multi_rnn_config.py tests/test_base_learner_weights.py
```
