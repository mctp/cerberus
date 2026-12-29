# Experiment Components: Architecture Plan

The [workflow map](workflow_map.html) links components to their source files. Open
[Task structure](workflow_map.html#all/film) to compare task heads with FiLM,
or [model outputs](workflow_map.html#all/outputs) to check what each model returns.

This page is the architecture plan of cerberus. It says what an experiment is made of, in which
stage each part acts, how the stages connect, what each part can be swapped for, and which
options exist today. Every refactor and new feature follows it ([rules](#rules-for-changes)).

Status marks, used in the diagram and in every table:

| Mark | Meaning |
|---|---|
| ✓ | Implemented and selectable from the configuration as described |
| ◐ | Partly implemented: works with the limit stated next to it |
| ○ | Planned: not in the library |

## The design in five rules

1. **One experiment is one configuration.** It is a mapping, usually merged from a few YAML
   files, and it covers the whole experiment: how the signal tracks are made, what is trained,
   how the trained model is evaluated and interpreted. Its training part is the five blocks of
   the `hparams.yaml` every run already writes, so there is no second format.
2. **Four stages, any subset.** `preprocess` → `train` → `evaluate` → `interpret`. One command
   runs the stages the configuration describes; `run.stages` picks some of them. Stages pass
   each other files only: preprocessing writes tracks and peaks, training writes the run
   directory, and every later stage reads the model from the run directory. So a stage can run
   alone, later, or again, without the stages before it.
3. **Inside training, a part is chosen in the configuration.** A model, a loss and a metric
   collection are classes named by dotted path with their arguments (`model_cls` + `model_args`,
   `loss_cls` + `loss_args`); a wrapper takes its inner part the same way (`accessibility_cls` +
   `accessibility_args`, `trunk_cls` + `trunk_args`, `base_loss_cls` + `base_loss_args`). A sampler, a fold type, an
   optimizer and a scheduler are chosen by name. There is no registry of models: a new option is
   a class, and a preset is a configuration file.
4. **Outside training, a step is an existing tool.** A step names a script in `tools/` and gives
   its arguments, spelled as in the tool's `--help`. The entry knows no tool by name, so a new
   analysis is a new tool, and the entry does not change. Every tool keeps one
   [contract](#the-tool-contract), so the entry checks each step with the tool's own parser
   before anything runs.
5. **The output contract decides what composes.** A trunk, a bias wrapper, a loss, a metric
   collection and a readout fit together when they agree on the model's output type
   ([contracts](#output-contracts)).

`tools/run_experiment.py` is the one entry. The library side is `cerberus.experiment`, which only
merges and checks configurations. Training is `cerberus.train.train_single` (`train_multi` with
`run.multi`), which reads the held-out folds from `genome_config.fold_args`.

## Flow

```mermaid
flowchart TB
    CFG[/"<b>One configuration</b><br/>YAML files + --set overlays<br/>✓ five blocks (the hparams.yaml format) + seed<br/>✓ preprocess · evaluate · interpret: steps<br/>✓ run: directory, stages, hardware"/]:::done

    subgraph PRE["1 · PREPROCESS: steps of the preprocess block"]
        direction LR
        P1["<b>Signal tracks</b><br/>✓ scATAC pseudobulk:<br/>Tn5 insertions or fragment coverage<br/>✓ bulk ATAC: Tn5 insertions from BAMs<br/>◐ bulk read coverage: a shell step"]:::partial
        P2["<b>Peak set</b><br/>◐ MACS3 per group<br/>and merged consensus"]:::partial
        P3["<b>Track normalization</b><br/>✓ constitutive anchors,<br/>fitted on the training folds<br/>✓ data_config.yaml: tracks and<br/>target_scale, handed to training<br/>◐ one fit per split (run.multi)"]:::partial
        P1 --> P2 --> P3
    end

    subgraph TRAIN["2 · TRAIN: the five blocks and the seed"]
        direction LR
        subgraph PROTO["Protocol"]
            direction TB
            T1["<b>Genome and folds</b><br/>✓ human · mouse by species<br/>✓ any genome in the full form<br/>✓ chrom_partition · bed_partition<br/>✓ one fold or every fold"]:::done
            T2["<b>Regions</b><br/>✓ peak · negative_peak<br/>✓ interval · sliding_window · random<br/>◐ complexity_matched"]:::partial
            T3["<b>Targets and window</b><br/>✓ BigWig · BigBed · BED<br/>✓ lengths · bin · scale · log1p<br/>○ per-task scale"]:::partial
        end
        subgraph MODEL["Model"]
            direction TB
            M1["<b>Architecture</b><br/>✓ BPNet · Pomeranian · Cherimoya<br/>✓ AlphaGenome 1 fine-tune<br/>✓ DeepPBMC · Gopher · ASAP"]:::done
            M2["<b>Task structure</b><br/>✓ shared trunk, heads per task<br/>✓ FiLM: the task as an input<br/>✓ single task<br/>○ task stack"]:::partial
            M3["<b>Tn5 bias</b><br/>✓ none · frozen · profile_only<br/>✓ trainable · Dalmatian<br/>✓ count offset: off · fixed · adaptive<br/>○ other bias classes"]:::partial
            M4["<b>Pretraining</b><br/>✓ scratch · checkpoint<br/>✓ AlphaGenome weights<br/>○ safetensors · nested target"]:::partial
        end
        OBJ["<b>Objective</b><br/>✓ profile + count · Poisson<br/>✓ cross-task terms from the configuration:<br/>basis × space × distance, any number<br/>◐ a term reads log counts per task"]:::partial
        REC["<b>Recipe</b><br/>✓ optimizer · schedule · EMA<br/>✓ checkpoint rule · augmentation<br/>✓ stage = run from a checkpoint<br/>○ composite rule · strata"]:::partial
        SEED["<b>Seed</b><br/>✓ Python · NumPy · torch<br/>✓ samplers<br/>◐ set once for all folds of run.multi"]:::partial
        PROTO --> MODEL --> OBJ --> REC
        SEED --> REC
    end

    RUN[("<b>Run directory</b><br/>fold_k / model.pt<br/>fold_k / lightning_logs / version_N / hparams.yaml<br/>ensemble_metadata.yaml<br/>one &lt;stage&gt;.yaml per stage that ran")]:::done

    subgraph EVAL["3 · EVALUATE: steps of the evaluate block"]
        direction LR
        E1["<b>Predicted tracks</b><br/>✓ one BigWig per task<br/>◐ profile models only"]:::partial
        E2["<b>Held-out metrics</b><br/>✓ validation fold, every epoch<br/>✓ test fold: after training, or a step<br/>✓ contrast metrics: every row of a basis<br/>◐ per-peak table: single-task models<br/>◐ count-only models: not run"]:::partial
        E3["<b>Sequence edits</b><br/>✓ variant effects<br/>✓ motif insertion<br/>✓ edit panel as a step: occlusion · gradient · expected IG<br/>◐ loci specific to one task; no other region set"]:::partial
    end

    subgraph INT["4 · INTERPRET: steps of the interpret block"]
        direction LR
        I1["<b>Readout</b><br/>✓ Quantity × ContrastBasis<br/>by name in a step<br/>✓ lineage · PCA · custom basis: a saved file<br/>✓ nine target modes, tasks by position<br/>○ non-linear contrasts"]:::partial
        I2["<b>Attribution</b><br/>✓ IG · expected IG · saliency · input × gradient · ISM · first-order ISM<br/>✓ checks as a step: completeness · steps · references · sign<br/>◐ DeepLIFT-SHAP: BPNet only<br/>○ occlusion as a named estimator"]:::partial
        I3["<b>Motifs and tracks</b><br/>✓ TF-MoDISco and its report<br/>✓ attribution BigWig<br/>◐ TPCAV: single-task BPNet"]:::partial
        I1 --> I2 --> I3
    end

    RECORD["<b>RECORD AND COMPARE</b><br/>✓ &lt;stage&gt;.yaml: what was asked<br/>✓ hparams.yaml: what was built<br/>✓ components.describe · diff · label<br/>✓ comparison table: paired differences with block intervals<br/>◐ the noise floor of a seed is not in it"]:::partial

    CFG ==> PRE
    PRE ==>|"data_config.yaml:<br/>tracks, target_scale<br/>(run.handoff, or a file<br/>of the next invocation)"| TRAIN
    CFG ==> TRAIN ==> RUN
    RUN ==> EVAL ==> RECORD
    RUN ==> INT ==> RECORD

    subgraph LEGEND["Status of a part"]
        direction LR
        L1["every listed option<br/>is implemented"]:::done
        L2["some options are<br/>partial or planned"]:::partial
    end

    classDef done fill:#e6f4ea,stroke:#188038,color:#111111;
    classDef partial fill:#fef7e0,stroke:#b06000,color:#111111;
```

A box is green only when every option listed for it is implemented. A box is a summary; the
[tables](#swappable-parts) are complete. The configuration feeds every stage, and the arrows are
the files one stage leaves for the next. Preprocessing leaves `data_config.yaml`, which the
same invocation lays over the configuration (`run.handoff`) or the next one takes as one of its
configuration files.

## The configuration

| Block | Holds | Read by | Schema |
|---|---|---|---|
| `genome_config` | genome, excluded regions, folds | train | `GenomeConfig`, or the short form with `species` (chromosomes read from the FASTA index) |
| `data_config` | tracks, window, scale, augmentation | train | `DataConfig` |
| `sampler_config` | regions | train | `SamplerConfig` |
| `model_config` | architecture, task structure, Tn5 bias, pretraining, objective, training metrics | train | `ModelConfig` |
| `train_config` | recipe | train | `TrainConfig` |
| `seed` | the seed of the training run, default 42. A step takes it by reference: `seed: ${seed}` | train | integer |
| `preprocess`, `evaluate`, `interpret` | the steps of the stage, by name, run in the order written | the stage | a step is `tool`, `args` and one key per flag |
| `run` | `dir`: run directory<br>`stages`: stages to run (default: every configured stage)<br>`multi`: train every fold in turn<br>`train`: `num_workers`, `in_memory`, `val_batch_size`, `precision` (`full`, `mps`, `bf16`), `accelerator`, `devices` and any Lightning `Trainer` argument. It cannot set what the experiment fixes elsewhere: the five blocks, any key of `train_config` (`max_epochs`, `gradient_clip_val`), the seed, the run directory and the folds<br>`handoff`: per stage, the configuration files that stage writes, laid over when it has finished | the entry | `cerberus.experiment.RunConfig` |

The first six rows define what is trained. In `run`, `dir` and `stages` do not define the
experiment. `multi` does, because it decides which folds are held out, and so can the settings in
`run.train` that change a result (precision, devices, gradient accumulation).
`cerberus.components` labels them accordingly: `multi` as protocol, those settings as recipe.

For [single-task training](usage.md#single-task-training), pair
`examples/configs/single_task/common.yaml` with one model file from the same directory.
The common file supplies the fold and training settings shared by seven presets. The
model file supplies the window, sampler, objective, optimizer and precision for that model.
Files in `inputs/` select data and files in `variants/` modify an existing preset.

A step of a stage outside training:

```yaml
interpret:
  attributions:                        # the step's name, free
    tool: export_tfmodisco_inputs      # a script in tools/, without its suffix
    run-dir: ${run.dir}                # a flag, spelled as in the tool's --help
    split: test
    n-examples: 2000
    seed: ${seed}
    attribution-method: integrated_gradients
    quantity: log_counts               # the readout by name: what is read per task,
    basis: one_vs_rest                 # how the tasks are combined,
    basis-row: B_cell_vs_rest          # and which row of that basis
    output-dir: ${run.dir}/interpret/B_cell
  motifs:
    tool: run_tfmodisco
    ohe-path: ${interpret.attributions.output-dir}/ohe.npz
    attr-path: ${interpret.attributions.output-dir}/shap.npz
    modisco-output: ${interpret.attributions.output-dir}/modisco_results.h5
```

- **Flags.** `true` gives the bare flag, `null` leaves the flag out, a list gives the flag
  followed by its values. `false` is refused, because leaving a flag out does not switch off one
  that is on by default: write the tool's own negative flag, `no-run-motifs: true`.
- **`args`** is a list, passed as written before the flags: positional arguments, and a flag the
  tool takes more than once (`args: [--motif, GATA=AGATAA, --motif, CTCF=CCCTC]`).
- **References.** `${dotted.key}` is replaced by the value at that key, so paths follow
  `run.dir`, fold flags follow `genome_config.fold_args`, and one step can name the output of
  another. A value that is one reference and nothing else keeps its type (a number, a list,
  `null`). Inside a YAML list, quote it (`args: ["${run.dir}"]`); on the command line, use
  single quotes so the shell leaves it alone (`--set 'run.dir=runs/kl_seed${seed}'`). A
  reference reads the configuration as written: a key left to its default has no value to
  refer to, so write `fold_args.test_fold` and `fold_args.val_fold` when a step refers to them.

### Running it

```bash
# every stage the configuration describes
python tools/run_experiment.py examples/configs/protocol_atac_multitask.yaml \
    examples/configs/recipe_adam.yaml examples/configs/model_pomeranian_bias.yaml \
    examples/configs/objective_softmax_kl.yaml examples/configs/evaluate_tracks.yaml \
    examples/configs/evaluate_metrics.yaml \
    examples/configs/interpret_tfmodisco.yaml examples/configs/run_gpu.yaml \
    --set run.dir=runs/pomeranian_kl10

# swap one component: the recorded run, one value changed
python tools/run_experiment.py runs/pomeranian_kl10/train.yaml \
    --set model_config.loss_args.classification_weight=0 --set run.dir=runs/pomeranian_no_kl

# stop after training
python tools/run_experiment.py ... --set run.stages=train

# one stage of a finished run: the model is read from run.dir, nothing is trained
python tools/run_experiment.py runs/pomeranian_kl10/train.yaml --set run.stages=interpret

# check the configuration and print it with every command, run nothing
python tools/run_experiment.py ... --dry-run
```

- **Files** are merged in order. Mappings merge key by key; any other value replaces the earlier
  one. A file per component (`protocol_*.yaml`, `recipe_*.yaml`, `model_*.yaml`,
  `objective_*.yaml`, `interpret_*.yaml`) keeps each swap to one file. Merging never removes a
  key, so a file laid over another keeps the keys it does not mention: swap a model by
  *replacing* its file in the command, not by adding a second model file after it. Within one
  file a key is written once: a second `interpret:` block is refused, since YAML would keep
  only the last.
- **`--set dotted.key=value`** replaces the value at that key, a whole mapping included. The
  value is read as YAML: `10`, `1e-5`, `true`, `null`, `[a, b]`, `{k: v}`. To swap the model of
  a recorded run, replace its mappings whole:
  `--set model_config.model_cls=... --set 'model_config.model_args={...}'`. The tasks do not
  have to be repeated there: `output_channels` is filled from `data_config.targets`.
- **Checked before the first stage starts** (and by `--dry-run`): the top-level keys; the `run`
  block; the shape of every step and that its tool exists; the flags of every step, by the
  parser of its tool ([the tool contract](#the-tool-contract)): a misspelled flag, a value
  that is not one of the choices, a missing flag and a refused combination of flags;
  references; the selected stages; and, when `train` is selected, the five blocks against
  their schemas, the fold indices (for one fold, the test and the validation fold must
  differ), the precision preset, and that the fold is not already trained — these last ones
  as soon as the hand-off file has been laid over when a stage hands one to training. `--dry-run` prints
  the checked configuration on standard output, with references as written, and then, as
  comments, the stages and the command of every step with its references resolved. That
  output is a configuration file: passed back, also with another `run.dir`, it is the same
  experiment.
- **Checked when its stage runs:** the free-form arguments (`model_args`, `loss_args`,
  `sampler_args`, `Trainer` arguments) by the class that takes them, data files by the code that
  opens them, and what a step can only know from the run directory (a `basis-row` that names
  no task of the model). A step that fails stops the run; the stages before it are done and
  recorded. Repeat its stage with `run.stages`. A stage repeats whole: there is no selection
  of single steps.
- **A finished run is a configuration.** Each stage, when it finishes, writes
  `<run.dir>/<stage>.yaml`: the configuration as it was asked for, with the seed written out,
  references kept as written, and `run.stages` set to that stage and the ones after it. Passed
  back, the file repeats the run from that stage on and never an earlier stage; to run other
  stages from it, set `run.stages`. It records the last invocation of that stage. An
  `hparams.yaml` can be passed back too, but it holds the five blocks only: give the seed
  (`--set seed=...`, else 42) and the `run` block with it.
- **A stage hands what it writes to the stages after it.** A step's output can be a
  configuration file: the normalization writes `data_config.yaml`, the normalized tracks and
  their fitted `target_scale` and fit ID, into its output directory. `run.handoff` names such a file by
  the stage that writes it, and the entry lays it over the configuration when that stage has
  finished, as if it had been passed after the files of the command line. So one invocation
  goes from fragments to a trained model:

    ```yaml
    run:
      handoff:
        preprocess: [/path/to/pseudobulk_normalized/data_config.yaml]
    ```

    ```bash
    python tools/run_experiment.py protocol.yaml examples/configs/preprocess_scatac.yaml \
        recipe.yaml model.yaml --set run.dir=runs/x
    ```

    - **What it may change.** Every file it names must exist when its stage has finished,
      and be no older than that stage, so a file an earlier invocation left behind is not
      read as this one's. `run` and `seed` stay as they were, and so do the stages, so the
      rest of the run happens where it was asked to. The `--set` overrides are applied again
      on top, so the command line still has the last word.
    - **Targets.** Files merge key by key, so the tasks of the two must agree: a target only
      the configuration names would be trained on a track the stage never wrote, and a target
      only the hand-off names would be one more task than the configuration asks for. The
      entry refuses either. Leave `data_config.targets` out of the protocol file, or give it
      the names of the groups the preprocess stage writes.
    - **When training is checked.** A hand-off can change the five blocks, so when one reaches
      training the blocks, the fold indices and the already-trained check wait until that file
      has been laid over. What the hand-off cannot change is checked before the first stage as
      always: the `run` block and its precision preset, the steps and their flags, the
      references and the stages.
    - **The stage that does not run.** A hand-off file of a stage this invocation leaves out
      was written earlier, so it is laid over before the first stage, under the same rules
      except the one about its age. The same configuration then trains again, with
      `--set run.stages=train`, on the tracks the preprocess stage made.
    - **The record.** A hand-off that has been laid over is dropped from the `run.handoff` of
      every `<stage>.yaml` written after it, and its values are in the record instead. So a
      recorded run repeats from its own file and never reads the hand-off file again.
    - **Two invocations instead.** Without `run.handoff`, training reads `data_config` as it is
      when the invocation starts: make the tracks first (`--set run.stages=preprocess`), then
      pass `/path/to/pseudobulk_normalized/data_config.yaml` after the protocol file. The entry
      warns when `preprocess` and `train` run in one invocation with no hand-off between them.
- **A protocol of two training runs is two configurations**: a bias model and then the model
  that uses it, or a Base stage and then a Fine stage. The second names the first run's
  `fold_k/model.pt` in `model_config.pretrained`.
- **Folds.** One invocation trains one fold into `fold_<test_fold>/`; another fold of the same
  experiment can be trained into the same run directory. For another fold, change `test_fold`
  and `val_fold` together, or leave `val_fold` out, and the fold after the test fold
  validates. Any distinct validation fold is valid. With more than one fold,
  using the same fold for selection and testing is refused. `run.multi` rotates
  validation to the next fold. `ModelEnsemble` matches each interval's centre
  to the actual split saved by each model. The later stages choose what they read with their tools' own flags: `fold`
  takes a fold index, `use-folds` takes roles (`test`, `val`, `train`).

## The tool contract

A script in `tools/` can be a step when it keeps this contract; `tests/test_tool_contract.py`
holds every tool to it.

| Part | Rule |
|---|---|
| `build_parser()` | Returns the `argparse` parser of the tool. It opens no file and loads no model. A combination of flags that cannot run is refused by the parser as well, through a check added with `StepParser.add_check` (`tools/_step_cli.py`), so the tool and the entry refuse the same command lines |
| `main(argv=None)` | Runs the tool on those arguments. Run as a script, the tool calls `main()` |
| Shared flags | A flag that several tools take is defined once, in a module next to the tools, and a tool takes it under that spelling. An earlier spelling stays as an alias |
| Result | A result that a later step or a comparison reads is one JSON file, written whole or not at all (`write_record`), with every value that is not finite as `null` |
| Failure | The tool exits non-zero when it fails |

Before the first stage, and in `--dry-run`, the entry gives the arguments of every step to the
parser of its tool (`cerberus.experiment.check_steps`). The parsers run together in one
separate interpreter, so the process that trains next imports no tool. A tool that cannot be
imported there, for a dependency that is not installed, is a problem too: its step would fail
the same way. A shell script has no parser to ask, and the dry run names such a step.

| Shared flags | Meaning | Taken by | Defined in |
|---|---|---|---|
| `run-dir` | the run directory | every tool that reads a trained run. `export_bigwig`, `export_predictions`, `export_metrics`, `score_variants` and `plot_training_results` also take it as their first argument; in `export_tfmodisco_inputs`, `score_motif_insertions` and `run_tpcav`, `checkpoint-dir` is its earlier name | `_step_cli.add_run_dir_argument` |
| `regions` | optional BED replacing the candidate sampler, scored on the original held-out split without added background | `export_metrics`, `export_contrast_metrics` |
| `metrics-output` | write standard scores together with contrasts, one model load and one forward per batch | `export_contrast_metrics` |
| `fold`, `split`, `seed`, `batch-size`, `num-workers`, `device` | the trained fold, which of its held-out folds is scored (`test` or `val`), the seed of the region sampler, and how the regions are loaded | `export_metrics`, `export_contrast_metrics`, `score_edit_panel`, `check_attributions` | `_heldout_cli.add_heldout_arguments`; the regions are drawn by `_heldout_cli.split_loader`, the model of a fold is loaded by `_heldout_cli.fold_model` |
| `quantity`, `branch`, `window-start`, `window-end`, `basis`, `basis-row` | the readout: the value read per task, and the row of a contrast basis that combines the tasks. A tool that scores every row takes `basis` as one basis or several, and no `basis-row` | `export_tfmodisco_inputs` and `check_attributions` (one row); `export_contrast_metrics` and `score_edit_panel` (every row) | `_readout_cli.add_quantity_arguments` and `add_basis_arguments`, together `add_readout_arguments`; the readout is built by `_readout_cli.named_readout`, its halves by `named_quantity` and `named_row` |
| `n-loci`, `loci` | the single sequences a tool reads from the held-out fold: the first peaks of the split in the order of its sampler, the peaks most specific to each task, or a table of loci | `score_edit_panel`, `check_attributions` | `_loci_cli.add_loci_arguments`; the loci are drawn by `_loci_cli.first_loci`, `specific_loci` and `listed_loci` |
| `n-references`, `ig-steps`, `ig-engine` | the setting of expected integrated gradients: shuffled references per sequence, integration steps per reference, and what integrates them. The default number of steps is the tool's (the panel integrates finely, the check integrates at the setting it checks, the attribution step keeps the one it had) | `score_edit_panel`, `check_attributions`, `export_tfmodisco_inputs` | `_readout_cli.add_expected_ig_arguments`; the estimator is `cerberus.interpret.expected_integrated_gradients` |
| `use-folds` | fold roles for a prediction with the ensemble (`test`, `val`, `train`, joined by `+`). Not the same as `fold`, which names one trained model | `export_bigwig`, `export_predictions`, `score_variants` | each tool |

## Output contracts

A combination trains when its parts accept the same output type, and the entry refuses one
that does not: `cerberus.output.check_output_contract` reads the type a model returns from
its own `forward` annotation and the types a loss or a metric collection declares
(`accepts`, or `accepts_from` for a wrapper), and `CerberusModule` calls it before training,
so every entry is covered. The type is compared **exactly**, not by subclass, because that is
the mismatch that trains without an error: a `LogCountOutput` is a `PeakRegressionOutput`,
but one holds log counts and the other counts, so a loss of either row runs on the other and
reads its values on the wrong scale. `cerberus.module.check_task_count` likewise refuses a
loss or a collection built for another number of tasks than the model predicts
(`loss_args.num_tasks`). A part that declares nothing is left alone, so a model or a loss
from outside the package still trains. The rows below are what the code declares, and
`tests/test_output_contract.py` holds it to them.

`cerberus.output_consumer(criterion)` follows the declared `accepts_from` chain.
Output checks and adaptive calibration use the same underlying loss, even when
`UncertaintyWeightedLoss` wraps a `ComposedLoss`.

| Output type | Models that return it | Bias wrapper | Losses | Metric collections | Readout quantities |
|---|---|---|---|---|---|
| `ProfileCountOutput`: profile logits `(B, T, L)` and log counts `(B, T)` | `BPNet`, `MultitaskBPNet`, `Pomeranian`, `PomeranianK5`, `CherimoyaNative`, `MultitaskFiLM` (around one of these trunks), `ChromBPNet`, `MultitaskChromBPNet` | ✓ `BPNet`, `Pomeranian`, `PomeranianK5` or `CherimoyaNative` as `accessibility_cls`, or `MultitaskFiLM` around one of them. `MultitaskBPNet` is not accepted there: the wrapper makes the task heads | profile + count family and every cross-task term | `BPNetMetricCollection`, `PomeranianMetricCollection`, `DefaultMetricCollection`, the one-vs-rest and differential collections | all four |
| `LogCountOutput`: one log count per task `(B, T)`, a `PeakRegressionOutput` | `AlphaGenomeFinetune` | ○ none (no profile to add a bias to) | `LogCountSoftmaxKLLoss` | `LogCountRegressionMetricCollection` | ◐ `log_counts` only |
| `PeakRegressionOutput`: one value of linear signal per task `(B, T)` | `DeepPBMC` | ○ none | `CosineMSELogLoss` | `DeepPBMCMetricCollection` | ○ none |
| `ProfileLogRates`: binned log rates `(B, T, L)` | `GlobalProfileCNN` (Gopher), `ConvNeXtDCNN` (ASAP) | ○ none | `ProfilePoissonNLLLoss`, the `Coupled*` losses | `DefaultMetricCollection` | ○ none |
| `FactorizedProfileCountOutput` | `Dalmatian` (BiasNet + Pomeranian signal) | built in | `DalmatianLoss` around a profile + count loss | as `ProfileCountOutput` | `branch: total` only |

## Swappable parts

### Protocol

Fixed within a comparison: two runs that differ here are not on the same benchmark. The first
four rows are steps of the `preprocess` stage; the rest are keys of the training blocks.

| Part | Options | Selected by |
|---|---|---|
| Signal tracks from scATAC fragments | ✓ Tn5 insertion sites<br>✓ fragment coverage<br>◐ `paired-insertion`: offered, fails in the SnapATAC2 backend<br>✓ Tn5 shift: default, none, custom<br>✓ blacklist<br>✓ raw, CPM, RPKM, BPM | step `scatac_pseudobulk`: `counting-strategy`, `shift-left`, `shift-right`, `no-shift`, `blacklist`, `normalization`, `groupby`, `groups` |
| Peak set | ✓ shared consensus with median summit in `tools/_tracks_cli.py`<br>✓ `cerberus.iter_peak_rows` reads BED, unambiguous MACS and declared narrowPeak rows for merging, normalization, training and evaluation<br>◐ per-group peak calling requires `macs3` | step `scatac_pseudobulk`: `call-peaks`, `peak-qvalue`, `no-merge` |
| Multi-task inputs | ✓ normalize and sort channel names in `tools/_multitask_inputs.py`<br>✓ three legacy trainers share reference, track and sampler construction. Linked normalized JSON carries the YAML scale and split<br>✓ reuse a shared BED as supplied, or merge per-task peaks into a persistent consensus with summit-aware windows | step `prepare_multitask` with `targets-json`, optional `peaks` and `output`. See `examples/configs/multitask/inputs.yaml` |
| Track normalization | ✓ check selected task names and files against the fit at training and scoring<br>✓ bind both fit modes to the completed outputs by `target_fit_id`, preserved on cache reuse and renewed on overwrite<br>✓ assign training anchors and Gini fits by original summit or midpoint<br>✓ preserve summit offsets and Gini in specific peak subsets<br>✓ reuse tracks for the same inputs and fit settings, ignoring unused library-size and fold options<br>✓ `data_config.target_fit` records completion and any held-out folds. A single train-fitted track set cannot rotate across splits<br>✓ constitutive-anchor weights fitted on the training folds or on all peaks<br>✓ anchor set per group or shared<br>✓ reference max, median, mean<br>✓ the normalized tracks and the fitted `target_scale` are written as `data_config.yaml`, a configuration file for the next invocation<br>◐ tracks that were CPM already (`input-scale: cpm`): `target_scale` is not known, and the file names the tracks and fit record<br>◐ fitted for one split: with `run.multi`, the training folds of the other folds differ from the ones the fit used | step `scatac_normalize_pseudobulk`: `fit-peaks`, `anchor-set`, `reference-strategy`, and the fold flags as references to `genome_config` |
| Signal tracks from bulk ATAC | ✓ Tn5 insertion sites from BAMs, in the layout of `scatac_pseudobulk` (one BigWig of raw counts per group, its peaks, the consensus set, `group_summary.tsv` with the library sizes and `insertion_qc.json`), so the normalization step reads it as it reads a pseudobulk directory<br>✓ several BAMs per group are pooled; blacklist; `mapq`; the shift of each strand<br>✓ the chromosomes to read are named (`chrom-sizes`, `species`, `chroms`), and only the positions that have an insertion are held, so a genome of contigs is neither read by surprise nor dense in memory<br>✓ a rerun keeps the groups that finished and redoes a group whose track is there without its peaks or its summary row<br>✓ peaks with MACS3 on the insertion sites, or the peaks that came with the data<br>◐ read coverage from BAM (`bamCoverage`, no Tn5 shift): a shell step, which the entry cannot check before it runs<br>◐ one process per run: a panel of large BAMs is read one BAM at a time | step `bulk_insertions`: `bam` (`NAME=FILE`, once per BAM), `chrom-sizes` or `species`, `chroms`, `blacklist`, `mapq`, `shift-forward`, `shift-reverse`, `call-peaks`, `peaks`, `peak-qvalue`, `macs-genome-size`, `no-merge`, `overwrite`.<br>Or: step `preprocess_bam_bed_for_cerberus`; its repeated flags go in `args: [--bam, r1.bam, --bed, peaks.bed]` |
| Genome | ✓ human and mouse through the `species` short form<br>✓ any genome in the full form | `genome_config.species` with `fasta_path`, or `allowed_chroms` + `chrom_sizes` |
| Excluded regions | ✓ any number of BED lists | `genome_config.exclude_intervals` |
| Fold partition | ✓ `chrom_partition`: whole chromosomes in `k` folds<br>✓ `bed_partition`: regions labelled in a BED, including the packaged 8-fold Borzoi split (its path: `cerberus.fold_bed_path("human")`) | `genome_config.fold_type`, `genome_config.fold_args.k`, `genome_config.fold_args.path` |
| Held-out folds | ✓ one test fold and one validation fold. Defaults: test fold 0, validation fold the one after the test fold<br>✓ custom validation fold recorded per model and used by `use-folds`<br>✓ every fold in turn | `genome_config.fold_args.test_fold`, `genome_config.fold_args.val_fold`; `run.multi` |
| Regions | ✓ `peak`: peaks and complexity-matched background<br>✓ `peak_fixed_background`<br>✓ `negative_peak`<br>✓ `interval`<br>✓ `sliding_window`<br>✓ `random`<br>◐ `complexity_matched` on its own: Python only | `sampler_config.sampler_type`, `sampler_config.sampler_args` |
| Tracks | ✓ BigWig signal<br>✓ BigBed mask<br>✓ BED mask<br>◐ another format through `register_extractor`: Python only | `data_config.targets`, `data_config.inputs` (name to file) |
| Tasks | ✓ any number. Tasks are ordered by the sorted names of `data_config.targets`, and `channel-index` and `target-channel` of the later stages count in that order; `basis-row` names a task by its name | `data_config.targets`. `model_config.model_args.output_channels` is filled with the same names, in that order, when it is not written. A model uses only how many there are, but tools name its outputs by position in the list, so a written list in another order is refused. Arguments that repeat the number of tasks (`loss_args.num_tasks`, `metrics_args.num_tasks`) are written by hand and must equal it |
| Window | ✓ input and output length<br>✓ sum-binned output | `data_config.input_len`, `data_config.output_len`, `data_config.output_bin_size`, `sampler_config.padded_size` |
| Target scale | ✓ one multiplier for all tracks<br>✓ log1p<br>◐ square root, arcsinh, mean or max binning: Python only<br>○ one scale per task | `data_config.target_scale`, `data_config.log_transform` |
| Sequence input | ✓ `ACGT` or `AGCT` one-hot<br>✓ extra input tracks | `data_config.encoding`, `data_config.use_sequence`; extra tracks in `data_config.inputs` with matching `model_args.input_channels` |
| Panel manifest | ○ one file per panel with its tasks, lineage tree and fitted PCA, from which its `ContrastBasis` objects are built | |

### Training

| Component | Options | Selected by |
|---|---|---|
| Architecture | ✓ `BPNet` (CNN)<br>✓ `Pomeranian`: `norm` rms, group or none; `gate` on or off<br>✓ `PomeranianK5`<br>✓ `CherimoyaNative`<br>✓ `AlphaGenomeFinetune`: AlphaGenome 1 trunk, one log-count head per task; input length a multiple of 2048, so it changes the protocol too<br>✓ `DeepPBMC`, `GlobalProfileCNN`, `ConvNeXtDCNN`: stand-alone models | Without a bias branch: `model_config.model_cls` and `model_config.model_args`.<br>Behind the bias wrapper: `model_args.accessibility_cls` and `model_args.accessibility_args`.<br>Under FiLM conditioning: `trunk_cls` and `trunk_args` of `MultitaskFiLM` |
| Task structure | ✓ shared trunk, one profile and one count head per task<br>✓ FiLM conditioning: the task is an input. One trunk with a single output channel runs once per task, and a learned task embedding scales and shifts its stream at named modules of the trunk. A forward pass costs about one pass of the trunk per task, from the first conditioned module on<br>✓ single task<br>◐ independent: one single-task run per task; the runs are not yet presented as one model<br>○ task stack: N single-task models as one N-output model | Heads per task: `MultitaskBPNet`, `MultitaskChromBPNet`, `CherimoyaNative`, or `predict_total_count: false` on `Pomeranian`.<br>FiLM: `cerberus.models.film.MultitaskFiLM` as `model_cls`, or as `accessibility_cls` behind the bias wrapper, with `trunk_cls`, `trunk_args`, `sites` (module paths of the trunk, as for `freeze`; a `ModuleList` is each of its members) and `embedding_dim` (`examples/configs/model_pomeranian_film.yaml`).<br>One task: `BPNet`, `ChromBPNet` |
| Bias count calibration | ✓ off by default, fixed shift or one adaptive shift per training fold<br>✓ total or per-task counts and pseudocount from the underlying loss<br>✓ preserve profile logits, skip in `profile_only`, restore the fitted buffer on resume | [Tn5 bias](workflow_map.html#calibration/bias) on either ChromBPNet wrapper. In the [model preset](usage.md#calibrate-a-pretrained-bias-branch), set `model_config.model_args.bias_logcount_offset` to `none`, a number or `adaptive`. Optional `bias_calibration_max_batches` caps the background pass. See [count units](models.md#bias_logcount_offset-calibration). |
| Tn5 bias | ✓ none<br>✓ frozen pretrained bias branch, profile and counts<br>✓ `profile_only`: bias enters the profile, not the count<br>✓ trainable bias branch<br>✓ `Dalmatian`: bias trained on background with separated gradients (Pomeranian signal only)<br>○ a bias class other than BPNet<br>○ "no bias" as an option of the same wrapper | None: the trunk class itself.<br>Bias: `model_cls: cerberus.models.chrombpnet.MultitaskChromBPNet` (or `ChromBPNet`), `model_args.bias_args`, `model_args.bias_count_mode`, a `pretrained` entry with `target: bias_model`, a `freeze` entry with `pattern: bias_model`.<br>The bias model is a run of its own, trained first: `examples/configs/model_bias.yaml` (`BPNet` on `sampler_type: negative_peak`). Every key of `bias_args` must equal the bias run's `model_args`: another residual architecture loads without an error and computes something else.<br>`Dalmatian`: `model_cls: cerberus.models.dalmatian.Dalmatian`, `loss_cls: cerberus.loss.DalmatianLoss` with `base_loss_cls`, `base_loss_args` and `bias_weight`, `sampler_args.background_ratio` above 0, and an input length that fits its two branches (the model says which) |
| Pretraining | ✓ from scratch<br>✓ a checkpoint loaded into the whole model or a named sub-module<br>✓ released AlphaGenome weights<br>✓ any module frozen by name<br>○ nested target (`accessibility_model.stem`)<br>○ `.safetensors` checkpoints and a key-prefix include list | `model_config.pretrained` (`weights_path`, `source`, `target`; all three keys are required), `model_config.freeze`, `model_args.weights` for `AlphaGenomeFinetune` |
| Objective, base term | ✓ multinomial profile + log-count MSE (`BPNetLoss`, `MultitaskBPNetLoss`, `MSEMultinomialLoss`)<br>✓ Poisson (`PoissonMultinomialLoss`, `BPAITACPoissonNLLLoss`)<br>◐ negative binomial: integer targets only<br>✓ profile only (`ProfileJSDLoss`)<br>✓ log-count regression (`LogCountSoftmaxKLLoss`, `CosineMSELogLoss`) | `model_config.loss_cls`, `model_config.loss_args`, `model_config.count_pseudocount` (in scaled units; defaults to 0, and the profile + count losses take `log(count + pseudocount)`, so write it: with 0, one window without reads makes the loss NaN) |
| Objective, cross-task term | ✓ any number of terms in one objective, written in the configuration: a term is a `ContrastBasis` (`absolute`, `one_vs_rest`, `pairwise`, or a saved lineage or PCA basis), a space (`log`, `linear`) and a distance (`huber`, `mse`, `l1`, `kl`, `cosine`), with a weight relative to the count term or absolute<br>✓ `ComposedLoss` returns the number of the class that adds the same term exactly, for the three terms that are a basis, a space and a distance: softmax KL across tasks (`absolute`/`kl`), the cosine term (`absolute`/`linear`/`cosine`, with an absolute weight) and one-vs-rest Huber (`one_vs_rest`/`huber`)<br>◐ the other two classes are not terms of this shape and keep their own class: the dynamic cosine weighs the count loss by the cosine term rather than adding it, and the joint differential term is the log ratio of a counted pair (`DifferentialCountLoss`), not a difference of log counts<br>◐ a term reads log counts per task: a profile-space or binned cross-cell term is not one of the choices<br>○ count penalty on the off-target tasks | `loss_cls: cerberus.loss.ComposedLoss` with `base_loss_cls`, `base_loss_args` and `terms` (`examples/configs/objective_composed.yaml`).<br>Or one class per term: `MultitaskBPNetSoftmaxKLLoss`, `MultitaskBPNetCosineLoss`, `MultitaskBPNetDynamicCosineLoss`, `MultitaskBPNetOneVsRestLoss`, `MultitaskBPNetJointDifferentialLoss`; weights in `loss_args` |
| Objective, term weights | ✓ fixed weights<br>✓ count weight from the training fold (`alpha: adaptive`)<br>✓ learned uncertainty weights<br>✓ fold-specific count pseudocount from `loss_args.noise_floor` | `loss_args`; `loss_cls: cerberus.loss.UncertaintyWeightedLoss` with `base_loss_cls` |
| Recipe, optimizer and schedule | ✓ any `timm` optimizer name<br>✓ `muon_adamw`<br>✓ constant rate (`default`), `warmup_cosine`, any `timm` scheduler<br>✓ EMA of the weights<br>✓ gradient clipping<br>✓ early stopping | `train_config.optimizer`, `learning_rate`, `weight_decay`, `adam_eps`, `optimizer_args`, `scheduler_type`, `scheduler_args`, `ema_decay`, `gradient_clip_val`, `patience`, `max_epochs`, `batch_size`; precision and gradient accumulation in `run.train` |
| Recipe, checkpoint selection | ✓ any logged loss term or metric<br>○ a composite rule as a named metric<br>○ metrics per stratum of regions | `train_config.checkpoint_monitor`, `train_config.checkpoint_mode` |
| Recipe, augmentation | ✓ jitter<br>✓ reverse complement, random or paired | `data_config.max_jitter`, `data_config.reverse_complement`, `data_config.reverse_complement_mode` |
| Recipe, stages | ✓ initialize a new run from the matching fold's weights<br>✓ differential BPNet reuses the saved B minus A direction and verifies each split before interpretation<br>✓ the default checkpoint callback records each completed epoch and retains the best score across versions<br>✓ extend a budget-linked cosine schedule at the restored step<br>✓ `cerberus.check_resume_config` checks partition, training file revisions, sampler, gradient accumulation and optimizer settings before skipping or resuming<br>✓ resume interrupted folds from `last.ckpt` and skip completed folds with the requested epoch budget<br>✓ refuse automatic resume with only `model.pt` | `model_config.pretrained`, `run.train.resume`, `cerberus.resume_checkpoint` and `cerberus.fold_pairs` |
| Seed | ✓ one seed for Python, NumPy, torch and the samplers<br>◐ with `run.multi` it is set once, before the first fold, so a fold trained in turn does not repeat the same fold trained alone | top-level `seed` |

### Evaluation and interpretation

Every part with a tool is a step of the `evaluate` or `interpret` stage. A part marked "Python
only" is a library function without a tool, so it cannot be a step yet.

| Part | Options | Selected by |
|---|---|---|
| Predicted tracks | ✓ one BigWig per task, genome-wide or on one region, from one fold or the ensemble<br>◐ a BED of regions: the step fails when two regions overlap or lie within about one stride of each other<br>◐ models with a profile only: the step fails for a count-only model | step `export_bigwig`: `run-dir`, `channel-index`, `region`, `regions-bed`, `use-folds`, `stride` |
| Held-out prediction metrics | ✓ verify normalized targets before scoring either metric family<br>✓ region selection is independent of the metric family. Both exporters accept `regions`. `export_contrast_metrics` with `metrics-output` produces both reports in a single pass<br>✓ `tools/_heldout_cli.py` records the count and fingerprint of each fold's target windows, partition and track revisions for both metric exporters<br>✓ the metric collection, on the validation fold every epoch<br>✓ the loss terms and the metric collection on the test fold, for a model that trains from configuration (`CerberusModule.test_step`): at the end of training, on the selected checkpoint, and as a step on a finished run, on `model.pt` of each fold<br>◐ with several devices the test pass at the end of training runs on every rank, and Lightning may repeat regions to fill the last batch; the step scores each region once, on one device<br>◐ in the step, a loss with trainable weights (`UncertaintyWeightedLoss`) is scored with its initial weights; the metric collection does not depend on them<br>◐ count-only models (`AlphaGenomeFinetune`, `DeepPBMC`): the step was not run on them<br>◐ observed and predicted log counts per test peak: single-task models only<br>✓ contrast metrics as a step: predicted against observed log counts on every row of every named `ContrastBasis` (a task, a task against the rest, a pair, the rows of a saved lineage or PCA basis), as Pearson and Spearman correlation across regions; and per region the correlation across tasks<br>◐ contrast metrics read log counts only: counts in a window of the profile have no observed value in the log-count contract yet<br>○ strata of regions | `model_config.metrics_cls`; `run.train.run_test: true`; step `export_metrics`: `run-dir`, `split` (`test` or `val`), `fold`, `seed` (as a reference to the seed of the run), `output`; step `export_contrast_metrics`: the same flags, and `basis` (one or several), `branch`, `pseudocount`; step `export_predictions` |
| Variant effects | ✓ reference and alternate allele scores from a VCF or a table | step `score_variants`: `run-dir`, `vcf` or `variants`, `use-folds` |
| Motif insertion | ✓ response to motifs inserted into the original or a dinucleotide-shuffled sequence | step `score_motif_insertions`: `run-dir`, `intervals-path`, `meme-path`, `background-mode` |
| Edit panel | ✓ as a step: occlusion selectivity, window choice by each method, SNV fidelity, retrieval ratio, and the mean of every metric with a block-bootstrap interval<br>✓ the loci are chosen from the observed tracks (the peaks most specific to each task), so two runs are scored on the same ones and `paired_difference` compares them locus by locus<br>✓ a table of loci instead (`loci`); loci outside the held-out fold are left out<br>◐ the readout is one row of `absolute` or `one_vs_rest`: a pairwise or saved basis is not a panel mode yet<br>◐ `interpret_locus` scores one locus at a time, so the step is serial over loci | step `score_edit_panel`: `run-dir`, `split`, `fold`, `seed`, `n-loci`, `loci`, `quantity`, `branch`, `basis`, `edit-width`, `edit-region`, `edit-repeats`, `edit-snvs`, `no-expected-ig`, `n-references`, `ig-steps`, `ig-engine`, `output`.<br>Python: `cerberus.interpret_locus`, `evaluate_locus`, `paired_difference` |
| Readout | ✓ in a step, by name: `Quantity` (four outputs, two branches) × `ContrastBasis`. `absolute`, `one_vs_rest` and `pairwise` are built from the task names; a `lineage`, `pca` or custom basis is named by the file it was saved to; a row is named by task (`B_cell`, `B_cell_vs_rest`, `B_cell_minus_T_cell`)<br>✓ accessibility branch of a bias wrapper: read by default when the model has one, so a step is valid with and without a bias branch<br>✓ in a step, nine target modes that fix the quantity and the kind of basis together; task by its index among the sorted target names. A step names its readout one way or the other<br>✓ Python: the same two classes<br>◐ a lineage, PCA or custom basis is built and saved in Python (`ContrastBasis.save`); no tool builds one<br>○ non-linear "target minus the largest other task" | step `export_tfmodisco_inputs`: `run-dir`, `quantity`, `branch`, `basis`, `basis-row`, `window-start`, `window-end`.<br>Or: `target-mode`, `target-channel`, `target-cond-a`, `target-cond-b`, `bin-index`, `chrombpnet-accessibility-only` (or `no-chrombpnet-accessibility-only`).<br>Python: `cerberus.Quantity`, `cerberus.ContrastBasis` (`from_name`) |
| Attribution | ✓ in a step, the same estimators as the library: integrated gradients from a zero baseline, expected integrated gradients from shuffled references, saliency, input × gradient, in-silico mutagenesis, first-order (Taylor) ISM<br>✓ the step writes the complete allocation of expected IG and records the completeness of every map (`expected_ig_scaled_residual`)<br>◐ the three estimators of `cerberus.interpret` need the readout named by `quantity` (they take the readout and its weights apart); `target-mode` is refused for them<br>◐ DeepLIFT-SHAP in a step: BPNet with ReLU only<br>◐ hypothetical scores of expected IG (what TF-MoDISco calls seqlets on) are Python only: they carry a reference field, which `check_attributions` reports as the contribution offset<br>○ occlusion as a named estimator | step `export_tfmodisco_inputs`: `attribution-method`, `ig-steps`, `n-references`, `ig-engine`, `ism-start`, `ism-end`, `split`, `n-examples`, `seed`.<br>Python: `cerberus.interpret` |
| Attribution checks | ✓ as a step, on the regions the attribution step reads: completeness, step convergence, reference convergence, and the pooled contribution offset (`check_locus`)<br>✓ the step reports the checks; no threshold is applied and nothing downstream is stopped<br>◐ expected integrated gradients only: the checks of an ISM or DeepLIFT-SHAP step are not defined<br>◐ window additivity and map agreement between two runs: Python only | step `check_attributions`: `run-dir`, `split`, `fold`, `seed`, `n-loci`, `quantity`, `branch`, `basis`, `basis-row`, `n-references`, `ig-steps`, `ig-steps-fine`, `ig-engine`, `output`.<br>Python: `cerberus.interpret.check_locus`, `step_convergence`, `reference_convergence`, `contribution_offset`, `map_agreement` |
| Motif discovery | ✓ TF-MoDISco, with the optional report against a motif database | step `run_tfmodisco`: `max-seqlets`, `modisco-window`, `run-report`, `meme-db`, `no-run-motifs` |
| Attribution tracks | ✓ attribution scores as a BigWig | step `export_attribution_bigwig` |
| Concept attribution | ◐ TPCAV: single-task BPNet only | step `run_tpcav` |
| Model access | ✓ any PyTorch model in a run directory (`ModelEnsemble`)<br>○ task stack<br>○ AlphaGenome 2 API (forward only) | the run directory; Python: `cerberus.ReadoutBackend` |
| Record and compare | ✓ `<stage>.yaml` (what was asked) and `hparams.yaml` (what was built, per fold)<br>✓ `components.describe`, `diff`, `label` over the whole configuration, steps and `run` included<br>✓ ensemble loading and comparison follow each published fold version<br>✓ compare standard loss and metric definitions separately when both reports identify metric names<br>✓ a comparison table as a step: the component verdict, raw values with differences withheld for incompatible measurements or unverified held-out windows in that fold, and where both scored the same loci under the same settings the difference taken locus by locus with a 95% block-bootstrap interval<br>✓ runs recorded different ways (an experiment configuration against a `hparams.yaml`) are compared on the keys they share<br>◐ labels follow key names: a change of `model_cls` counts as architecture, task structure and Tn5 bias together, and is reported as confounded; so is heads against FiLM conditioning behind the bias wrapper (architecture and task structure)<br>◐ the interval covers the sample of loci, not the training seed: a one-seed difference is not a noise floor over seeds | `cerberus.components`; step `compare_runs`: `run-dir`, `against`, `fold`, `output` |

## What is not built yet

In the order in which each one limits a run from one configuration.

| Gap | Effect today | Smallest change that closes it |
|---|---|---|
| A file cannot replace a mapping | Files merge key by key. Normalized targets are checked against the fit, and stage hand-offs check task sets. For raw inputs an extra task in an earlier file can still survive. | Replace the mapping with `--set` or omit it from the earlier file. |
| A hand-off under a launcher that starts every rank at once | with `torchrun` or `srun`, only the first rank runs the steps of a stage, so the other ranks reach the hand-off before the file is written and stop there, naming the launcher. Lightning's own subprocess launch is unaffected: it starts the other ranks after the first one has preprocessed | the ranks that do not run the steps wait for the stage of the first rank |
| The path of a hand-off file is written twice | `run.handoff` names the file, and the step names the directory it writes; a reference cannot reach into the `args` list of a step, so the two are kept in step by hand | a step states its outputs, or a reference form for a list element |
| A lineage, PCA or custom basis is built in Python | `score_edit_panel` and `export_contrast_metrics` read a saved basis by its file, but no tool writes one, so a run that compares lineages starts outside the configuration | a tool that writes a basis from the task names and a table of rows (`ContrastBasis.from_rows`, `save`) |
| Count-only models in the later stages | `AlphaGenomeFinetune` and `DeepPBMC` train from configuration; `export_bigwig` fails for them, and the other evaluate and interpret tools were not run on them | run them; a tool that reads profile logits takes its readout from `Quantity` instead |
| A run that ends with NaN weights is not detected | training exits normally (a zero `count_pseudocount` with an empty window does it), and the entry goes on to evaluate and interpret that model | `train_single` raises when the monitored value of the selected checkpoint is not finite |
| Seeding inside `train_single` | the entry seeds Python, NumPy and torch once per invocation, so fold 1 of a `run.multi` run differs from fold 1 trained alone with the same seed | `train_single` seeds everything from its `seed` argument (this changes every `tools/train_*.py` too) |
| Some tools report failure with exit status 0 | `export_predictions` returns 0 when it writes no prediction; `export_bigwig` writes an empty track for a region on an unknown chromosome (with a warning) or past the end of its chromosome (without one). The entry continues after both | these tools exit non-zero |
| Predicted tracks on a BED of neighbouring regions | the windows of a region reach up to one stride past its end, so the predictions of close regions overlap and the BigWig writer rejects them; `predict_to_bigwig` raises | regions whose windows meet are predicted as one island |
| The interval lists of a run are not read by every tool | `fold_k/intervals_test.bed`, the held-out regions of a run, starts with a header line that `score_motif_insertions` rejects | the BED reader skips a header line |
| Labels follow key names | wrapper class and pretraining target are not read, so some single swaps are labelled as confounded | labels read values: wrapper class, `pretrained` target, AlphaGenome weights |
| The per-model training scripts | thirteen `tools/train_*.py` remain next to the entry and call the same `train_single`; their fate (kept for bug fixes only, or removed) is not decided | a decision, then one example configuration per script that is kept |
| Options marked ○ in the tables | | each is one class, one row above and one cell in the swap matrix |

What the tests run (`tests/test_experiment.py`): every combination of four accessibility trunks,
two task structures (heads per task, FiLM conditioning), three bias modes and four objectives
builds from configuration and runs a forward and a backward pass (the swap matrix); the example
files compose, every step of theirs is accepted by the parser of its tool, and the example
bias model computes the same function as the bias branch it is loaded into. Every tool keeps
the tool contract (`tests/test_tool_contract.py`). On a small synthetic genome the entry:

- refuses a misspelled flag and a refused combination of flags of a later step before it
  trains, and in a dry run;

- trains with the test pass at the end, exports a predicted track, the test-fold metrics (equal
  to those of the test pass) and attribution scores (named by target mode and by quantity and
  basis, with equal scores), runs the interpret stage alone on the finished run, trains a
  second fold next to the first, and repeats a run exactly from its seed;
- scores the contrast metrics (one row against a value computed from the model and the
  regions), the edit panel (on the loci the observed tracks choose), expected integrated
  gradients (each map sums to the readout difference it allocates), the attribution checks
  (on the regions the attribution step read) and the run against itself, where every
  difference is zero and the components are identical;
- continues an interrupted run, republishes a finished checkpoint once if export was interrupted, and trains only the epochs that are
  left (`run.train.resume`), checks the restored optimizer and the first resumed cosine learning rate,
  retains the best model through worse epochs, and rejects changes to training files, gradient accumulation or sampler settings;
- normalizes the tracks in a `preprocess` invocation and trains on them in the next one, from
  the `data_config.yaml` the step wrote; runs all four stages in one invocation through
  `run.handoff`, applies each stage's files once, and refuses a hand-off file that was not written, one older than its stage,
  one whose targets are not the configuration's, one that would move the run and one that
  would add a stage; and refuses a fold that is already trained unless the run is continued;
- checks default and fixed bias counts across the trunk and task structure matrix,
  checks scalar bias predictions against both total and per-task counts, trains
  BPNet, Pomeranian and CherimoyaNative on three folds, verifies the fitted
  shift with a nested loss and resumes without refitting;
- trains a FiLM-conditioned Pomeranian behind a bias branch and runs the metrics and the
  attribution step on it.

The other tools were not run through the entry: the preprocessing tools, the variant and
motif-insertion scorers, TF-MoDISco, TPCAV and the plots. They are held to the tool contract
and to their own tests.

## Rules for changes

1. **Place the change first.** Find its stage and part on this page. If it fits none, or the plan
   would have to change, ask before writing code. Do not add a stage, a block or an entry point.
2. **A new option is a class or a configuration value** in training, **or a tool** in the other
   stages. It is not a new `tools/train_*.py`, not a script that chains tools, and not a flag on
   the entry. A preset is a configuration file under `examples/configs/`.
3. **Every stage runs through `tools/run_experiment.py`, and the entry stays generic.**
   `cerberus.experiment` and the entry name no tool, model, loss or flag.
4. **A tool stands alone and keeps [the tool contract](#the-tool-contract).** It reads the run
   directory or files, takes everything as arguments, creates its output directory, writes
   files, and exits non-zero when it fails. It exposes `build_parser()` and `main(argv)`,
   takes a shared flag under its shared spelling, and does not import another tool; what two
   tools need is a module next to them (`_step_cli`, `_heldout_cli`, `_readout_cli`).
5. **Every key belongs to a component.** Map a new key in `cerberus.components.RULES`;
   `components.unmapped` stays empty for the example configurations. A key that fixes several
   components is reported as confounded, not hidden.
6. **Shared pieces are written once.** `ContrastBasis`, `Quantity`, the interpret backends,
   `cerberus.experiment` and `cerberus.train.resolve_folds` are reused, not reimplemented next
   to a new feature.
7. **Match the output contract.** A new model returns one of the output types above; a new loss,
   metric or quantity states which types it accepts and fails clearly on the others.
8. **Keep the plan true in the same change.** Update the status marks on this page, the swap
   matrix in `tests/test_experiment.py` and the example files when an option is added, finished
   or removed.
9. **Existing behaviour stays.** Old checkpoints and `hparams.yaml` files keep loading; existing
   model classes change only additively or with identical outputs.
