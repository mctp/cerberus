# Preprocessing BAM/BED for Cerberus

Cerberus training tools (`tools/train_bpnet.py`, `tools/train_pomeranian.py`) expect:

- A signal file in BigWig format (`--bigwig`)
- A training-interval file in BED or narrowPeak format (`--peaks`)

This repository includes a preprocessing helper script that converts BAM + BED inputs into those files using `bamCoverage`.

## Script

`tools/preprocess_bam_bed_for_cerberus.sh`

## Requirements

- `samtools`
- `deepTools` (`bamCoverage`)
- `gzip`

## ENCODE FOXA1 K562 Example

```bash
bash tools/preprocess_bam_bed_for_cerberus.sh \
  --bam data/ENCODE_FOXA1_K562/ENCFF543GEC_replicate1.bam \
  --bam data/ENCODE_FOXA1_K562/ENCFF933WEU_replicate2.bam \
  --bed data/ENCODE_FOXA1_K562/ENCFF624PSE_replicate1.bed.gz \
  --bed data/ENCODE_FOXA1_K562/ENCFF122DVT_replicate2.bed.gz \
  --out-dir data/ENCODE_FOXA1_K562 \
  --prefix encode_foxa1_k562_encsr819lhg \
  --threads 8 \
  --mapq 30 \
  --ignore-duplicates \
  --blacklist data/genome/hg38/blacklist.bed
```

Outputs:

- `data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.counts.bw`
- `data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.peaks.bed.gz`

## Use Outputs for Training

BPNet:

```bash
python tools/train_bpnet.py \
  --bigwig data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.counts.bw \
  --peaks data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.peaks.bed.gz \
  --fasta data/genome/hg38/hg38.fa \
  --blacklist data/genome/hg38/blacklist.bed \
  --gaps data/genome/hg38/gaps.bed \
  --output-dir data/models/chip_foxa1_k562_encode_bpnet
```

Pomeranian:

```bash
python tools/train_pomeranian.py \
  --bigwig data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.counts.bw \
  --peaks data/ENCODE_FOXA1_K562/encode_foxa1_k562_encsr819lhg.peaks.bed.gz \
  --fasta data/genome/hg38/hg38.fa \
  --blacklist data/genome/hg38/blacklist.bed \
  --gaps data/genome/hg38/gaps.bed \
  --output-dir data/models/chip_foxa1_k562_encode_pomeranian
```

## Full Example Pipeline Script

Use `examples/chip_foxa1_k562_encode_bpnet_pomeranian.sh` to run preprocessing and both trainings end-to-end.

## Notes

- `bamCoverage` is run with `--binSize 1 --normalizeUsing None` to produce base-resolution raw counts.
- Multiple BAMs are merged with `samtools merge` before coverage generation.
- Multiple BED files are concatenated, sorted, and merged into a single interval set.

## Bulk ATAC insertion tracks (`tools/bulk_insertions.py`)

The script above writes **read coverage**: how much sequence piled up at a base. A model of
chromatin accessibility is trained on **Tn5 insertions**: where the transposase cut. For a
bulk ATAC library (a BAM, not a fragment file), `tools/bulk_insertions.py` writes the
insertion track, in the layout `tools/scatac_normalize_pseudobulk.py` reads, so a GEO panel
of BAMs reaches training without a script in between.

```bash
python tools/bulk_insertions.py tracks/ \
    --bam LNCaP=lncap_rep1.bam --bam LNCaP=lncap_rep2.bam --bam PC3=pc3.bam \
    --chrom-sizes hg38.chrom.sizes --blacklist hg38-blacklist.bed --call-peaks
```

As a step of the `preprocess` stage:

```yaml
preprocess:
  tracks:
    tool: bulk_insertions
    args: [${run.dir}/tracks]
    bam: [LNCaP=lncap_rep1.bam, LNCaP=lncap_rep2.bam, PC3=pc3.bam]
    chrom-sizes: hg38.chrom.sizes
    blacklist: hg38-blacklist.bed
    call-peaks: true
  normalize:
    tool: scatac_normalize_pseudobulk
    args: [${run.dir}/tracks, ${run.dir}/tracks_normalized]
    ...
```

- **The insertion.** A forward read cuts at `reference_start + 4`, a reverse read at
  `reference_end - 5` (`--shift-forward`, `--shift-reverse`): both the centre of the 9-bp
  duplication Tn5 leaves, so the two strands of one cut land on the same base. Each read of
  a proper pair contributes one insertion, so a fragment contributes two.
- **Which reads.** A proper pair, none of the flags unmapped, mate unmapped, secondary, QC
  fail, duplicate or supplementary (3852), and mapping quality at least `--mapq` (30). An
  insertion in a `--blacklist` region or off the end of its chromosome is dropped and
  counted in the QC.
- **Groups.** `--bam NAME=FILE` once per BAM, or several after one flag; the BAMs of one
  name are summed, so replicates and sequencing runs pool into one track. The names become
  the tasks of the model.
- **Which chromosomes.** `--chrom-sizes`, or the header of the first BAM, named down by
  `--species` (the standard chromosomes of human or mouse) or `--chroms`. One of the three
  is required: every chromosome named is read, and a genome file full of alternative and
  unplaced contigs is a lot of them.
- **Reruns.** A group whose track, peaks and summary row are all there is skipped; a group
  whose run did not finish is written again. The summary and the QC are added to, not
  replaced, so an interrupted panel can be finished in a second invocation.
- **Peaks.** `--call-peaks` runs MACS3 on the insertion sites of each group
  (`--nomodel --shift -75 --extsize 150 --keep-dup all`); `--peaks NAME=FILE` takes the
  peaks that came with the data. Either way they are merged into
  `bulk_merge.narrowPeak.bed.gz`, the consensus set the samplers read.
- **Raw counts.** The values are insertion counts, not CPM: the next step
  (`scatac_normalize_pseudobulk.py`) reads the library size of each group from
  `group_summary.tsv` and writes the `data_config.yaml` training reads.
- **QC.** `insertion_qc.json` holds, per BAM, the reads kept, what was dropped and the
  fraction of fragments shorter than 100 bp (the nucleosome-free fraction).

Bulk ATAC and scATAC preprocessing write the selected peak paths, sizes and
modification times to `bulk_merge.inputs.json`. An unchanged selection reuses
the indexed `bulk_merge.narrowPeak.bed.gz` without changing its timestamp.
Changing the selected peak files rebuilds the consensus. The scATAC merge
excludes the all-cell call and files left by previously selected groups.

## scATAC pseudobulk normalisation

For multi-task training on scATAC-seq cell-type pseudobulks, raw
per-cell-type BigWigs often have different library sizes and different
baseline peak-height scales. `tools/scatac_normalize_pseudobulk.py` is a
self-contained tool that writes normalized BigWigs with two multiplicative
passes:

1. **CPM scaling** converts raw coverage to counts-per-million using each
   group's library size. Library sizes are read from `group_summary.tsv` when
   available, or computed from each BigWig's total signal. Build the BigWigs
   with `tools/scatac_pseudobulk.py --blacklist` so blacklisted regions are not
   part of that total.
2. **Constitutive-anchor baseline rescaling** fits one additional scalar per
   group. The scalar is estimated from strong peaks that are low-specificity
   across groups, then applied to the entire group BigWig.

The final output value for every record in a group BigWig is:

```text
normalized_signal[group] = raw_signal[group] * final_scale[group]
final_scale[group] = cpm_scale[group] * baseline_weight[group]
cpm_scale[group] = 1_000_000 / library_size[group]
```

### Constitutive-anchor selection

The method uses a shared consensus peak universe, but by default the final
anchor set is chosen separately for each group. This matches the CREsted-style
peak-height normalization strategy; `--anchor-set shared` (below) averages
every group over the same anchors instead.

For each consensus peak, the script scores a fixed-width window centered on the
narrowPeak summit when available, otherwise on the peak center. The default
window is 1000 bp (`--target-region-width`) and the default statistic is the
BigWig `sum` over that window (`--signal-stat`).

### Training peaks only

The anchor weights are fitted on the peaks of the training folds only
(`--fit-peaks train`, the default). The weights become part of the training
targets, so fitting them on validation or test peaks would let held-out signal
set the scale of the targets. The fold arguments are the ones the `train_*`
tools take, with the same defaults:

| Flag | Default | Meaning |
|---|---|---|
| `--fold-type` | `chrom_partition` | `chrom_partition` or `bed_partition` |
| `--num-folds` | 5 | Number of folds |
| `--fold-bed` | none | Fold BED for `bed_partition` (for example `cerberus.fold_bed_path("human")`) |
| `--test-fold` / `--val-fold` | 0 / next after test | Held-out folds. Validation wraps to 0. |
| `--species` | `human` | Sets the standard chromosomes the folds are built on |

Pass the split the model will be trained with. Folds are built with
`cerberus.genome.create_genome_folds` on the species' standard chromosomes
(`cerberus.standard_chrom_sizes` of the BigWig header), and each peak is routed
by its original summit or, when missing, the midpoint of the original peak.
Normalization and training share `cerberus.peak_center` and `owning_fold`.
The same training mask selects peaks for anchors and the Gini threshold.
Using the full peak (`--target-region-width 0`) or moving the scoring
window at a chromosome end changes only the measured signal. For example,
a summit at 110 in [100, 200) stays on the left of a split at 130 even
if the scoring window spans [0, 1000). With three folds, `--test-fold 1`
defaults to validation fold 2. An explicit 0 is preserved. Test and
validation must differ when there is more than one fold. Peaks owned by the validation
or test fold are left out, and so are peaks owned by no fold (other
chromosomes, gaps between region-level folds). The fitted weight is then
applied to the whole BigWig, held-out chromosomes included.
`normalization_metadata.json` records `n_peaks`, `n_fit_peaks` and the fold
arguments. `--fit-peaks all` fits on every peak given, for example when
`--peaks` already holds training peaks only.

```bash
# Region-level folds: AlphaGenome FOLD_1 on the Borzoi regions
python tools/scatac_normalize_pseudobulk.py \
    path/to/pseudobulk_dir path/to/output_dir \
    --fold-type bed_partition --fold-bed sequences_human.bed.gz \
    --num-folds 8 --val-fold 3 --test-fold 4
```

The scored peak-by-group matrix is first converted to CPM units:

```text
cpm_matrix[peak, group] = raw_peak_signal[peak, group] * cpm_scale[group]
```

The script then computes one Gini value per peak across groups. Low Gini means
the peak is broadly accessible rather than specific to one group. The low-Gini
cutoff is:

```text
gini_threshold = mean(peak_gini) - gini_std_threshold * std(peak_gini)
                                  ^^^^^^^^^^^^^^^^^^^^^
                                  --gini-std-threshold
```

For each group independently:

```text
candidates[group] = peaks where cpm_matrix[:, group] > peak_threshold
                                                       ^^^^^^^^^^^^^^
                                                       --peak-threshold
top_peaks[group]  = top_k_percent strongest candidates in that group
                    ^^^^^^^^^^^^^
                    --top-k-percent
anchors[group]    = top_peaks[group] intersect low_gini_peaks
constitutive_mean[group] = mean(cpm_matrix[anchors[group], group])
```

If a group has fewer than `min_anchor_peaks` (`--min-anchor-peaks`) anchors,
the tool can fall back to the lowest-Gini peaks among that group's top peaks
unless `--no-anchor-fallback` is set.

### Baseline weights

After each group has a `constitutive_mean`, the tool chooses a reference anchor
level. The default is `--reference-strategy max`:

```text
reference = max(constitutive_mean[group] for group in groups)
baseline_weight[group] = reference / constitutive_mean[group]
```

This means each group's strong, low-specificity anchor set is brought to the
same average height as the highest such group. The script does not modify
individual peaks separately; `baseline_weight[group]` is a single scalar applied
to the full BigWig for that group.

### Interpretation

This is not a fixed housekeeping-peak normalization where every group is
measured on the exact same regions. Instead:

```text
anchors[A] = top strong low-Gini peaks for group A
anchors[B] = top strong low-Gini peaks for group B
```

These anchor sets usually overlap, because low-Gini peaks are shared by design,
but they are not required to be identical. The reason for this choice is that a
single fixed anchor set can be weak or noisy in some groups. Per-group top peaks
ensure every group estimates its baseline from high-confidence accessible
regions, while the low-Gini filter removes strongly group-specific peaks.

The tradeoff is important. This normalization is appropriate when global
differences in peak height are treated mainly as technical depth or baseline
scale effects. It is not appropriate if the biological signal of interest is a
true global increase or decrease in accessibility across an entire cell type,
because the normalization deliberately removes that kind of global scale
difference.

### Shared anchors (`--anchor-set shared`)

Per-group selection has a cost. Ranking each group's top peaks on that group's
own signal favours peaks where the group happens to be relatively high, which
raises its `constitutive_mean` and pulls its weight toward 1. The groups most
unlike the reference are affected most. `--anchor-set shared` removes this by
measuring every group on the same peaks:

```text
shared_anchors = intersection of anchors[group] over all groups
constitutive_mean[group] = mean(cpm_matrix[shared_anchors, group])
```

The per-group anchors are built exactly as above (top peaks, low-Gini filter,
fallback), so the shared set is the peaks that are strong and broadly
accessible in every group. It is still selected (top peaks in every group), so
it is not biased toward any one group, but it is not a random sample of
constitutive peaks either. The run fails if fewer than `--min-anchor-peaks`
peaks are shared; there is no fallback for the shared set, so raise
`--top-k-percent` or use the default `per-group` rule. Every group's rows in
`constitutive_anchor_peaks.tsv` then list the same peaks, and
`normalization_metadata.json` records `anchor_set` and `n_shared_anchor_peaks`
(the size of the intersection, reported for both rules).

```bash
python tools/scatac_normalize_pseudobulk.py \
    path/to/pseudobulk_dir path/to/output_dir \
    --anchor-set shared --top-k-percent 0.03
```

This mirrors CREsted's `crested.pp.normalize_peaks` approach, which computes
normalization weights from the top values per cell type after low-Gini filtering
and rescales each cell type by a single weight. See the CREsted
[`normalize_peaks` documentation](https://crested.readthedocs.io/en/latest/api/_autosummary/crested.pp.normalize_peaks.html)
and
[`_normalization.py`](https://github.com/aertslab/CREsted/blob/main/src/crested/pp/_normalization.py).

```bash
python tools/scatac_normalize_pseudobulk.py \
    path/to/pseudobulk_dir path/to/output_dir \
    --input-scale raw \
    --reference-strategy max \
    --top-k-percent 0.01 --gini-std-threshold 1.0
```

### Count scale at training time (`target_scale`)

The output BigWigs are on the CPM scale: `raw × 1e6 / library_size × baseline_weight`.
Count losses and `log1p`-style pseudocounts expect count-like values, so the
tracks are multiplied back by one constant shared by all groups:

```text
target_scale = mean(library_size[group] for group in groups) / 1e6
```

The tool does not write a second set of BigWigs for this. It records
`target_scale` in `normalization_metadata.json` and logs it. Training takes the
value as `data_config.target_scale` (`--target-scale` in the `train_*` tools),
where the `Scale` transform multiplies the targets as they are loaded.
One constant for all groups keeps their relative normalisation. `target_scale`
is `null` when `--input-scale cpm` is used and the library sizes are unknown.

### Handing the result to training (`data_config.yaml`)

The tool writes `data_config.yaml` into its output directory. It is a
configuration file for `tools/run_experiment.py`
([architecture plan](experiment_components.md)) with the normalized tracks,
their scale when known and the normalization record. The tool generates
the fit ID. Keep it with the fragment.

```yaml
# Written by tools/scatac_normalize_pseudobulk.py: ...
data_config:
  targets:
    B_cell: /data/pseudobulk_normalized/B_cell.bw
    Monocyte: /data/pseudobulk_normalized/Monocyte.bw
  target_scale: 516.733
  target_fit: /data/pseudobulk_normalized/normalization_metadata.json
  target_fit_id: 3776e6ac56a14f47871c922649c0eff2
```

Pass the generated file after the [shared files](usage.md#shared-training-files).
Use the same split and exclusions as normalization. Supply the sampling BED
separately because this hand-off provides only tracks and their scale.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" /data/pseudobulk_normalized/data_config.yaml \
    --set sampler_config.sampler_args.intervals_path=/data/pseudobulk/bulk_merge.narrowPeak.bed.gz \
    --set run.dir=runs/x
```

Or name it in `run.handoff`, and the same invocation that makes the tracks
trains on them:

```yaml
run:
  handoff:
    preprocess: [/data/pseudobulk_normalized/data_config.yaml]
```

- The tasks are the groups, and a model gets them as its `output_channels`.
- Configuration files merge key by key. A later file with A and B leaves
  C in an earlier A/B/C mapping. Training and held-out scoring check each
  final task and BigWig path against the completed fit, so this mixture is
  rejected even if the new file supplied the current fit ID. Start from a
  protocol without old targets or replace the entire mapping with
  `--set 'data_config.targets={...}'`. A subset of the current tracks and
  an explicit `target_scale` override are allowed. A stage hand-off still
  requires matching task sets when the protocol specifies them.
- With `--input-scale cpm` the protocol supplies `data_config.target_scale`.
- For both fit modes, `data_config.target_fit` links to the completion
  record. Training and scoring check `data_config.target_fit_id` against `fit_id` in
  that record before using the tracks. Only `--fit-peaks train` binds the fit
  to a split. Changing its test or validation folds requires
  fitting fresh tracks in another directory. Use one run per split, since a
  single train-fitted set cannot be shared by `run.multi`. The metadata
  records `cerberus.partition_fingerprint(chrom_sizes, fold_type, fold_args)`.
  It covers the chromosome set and lengths, tie order for chromosome
  partitions, fold count, partition type and the file bytes for BED
  partitions. Training checks it even when preprocessing is skipped.
  A changed or recompressed BED, or a legacy training fit without this
  fingerprint, requires a fresh fit. Training fits on BED partitions also
  require `fold_assignment: peak_center` to rule out earlier window-based fits.
- Repeating a fit reuses the normalized BigWigs when the selected tracks,
  consensus peaks, scoring settings and training split match. Files are
  identified by resolved path, size and modification time. A partition BED
  counts only for a training fit with `bed_partition`. With `--fit-peaks all`,
  fold settings have no effect.
- For raw counts the library-size table and its columns matter only when the
  tool reads that table. With `--input-scale cpm` or `--library-size-source
  bigwig-sum`, changes to `group_summary.tsv` do not invalidate the fit.
- A cache hit writes a fresh `data_config.yaml` for the runner and can copy
  peak files or write `targets.json` without refitting. Changed fit inputs,
  missing tracks or summary, and metadata without the current input revisions
  require a new output directory or explicit `--overwrite`.
- A cache hit keeps the same fit ID. Each successful `--overwrite` creates a
  new one, even when group names and file paths stay the same. Discard old
  YAML copies, including saved training configurations. Use the new
  `data_config.yaml` or rerun `prepare_multitask` with the current
  `targets.json`. Use separate directories to keep two fits available.
  Explicit `--set data_config.target_scale=...` or `--target-scale` overrides
  remain valid for the current fit.
- Before replacing tracks, the tool removes the previous completion record
  and `data_config.yaml`. Even a copied configuration that references this
  record will fail training checks during an interrupted overwrite.
  It publishes `normalization_metadata.json` only after the tracks, diagnostics
  and requested hand-off files have been written. After an interruption,
  run again with `--overwrite` or use a fresh directory. A cache hit checks
  the anchor summary and the recorded size of a requested specific-peak
  file. A completed selection of zero peaks can have an empty file.

### Group-specific peaks (`--specific-gini-std`)

Multi-stage recipes fine-tune on the peaks that differ between groups.
`--specific-gini-std K` writes them as `specific_peaks.bed`
with chromosome, start, end and Gini in the first four columns. Plain BED
inputs keep this four-column layout. For a narrowPeak input, columns 5–9
are `0 . -1 -1 -1` and column 10 keeps the original relative summit. An
offset of `-1` selects the midpoint. For example, a peak spanning [100, 200)
with offset 10 stays centered on 110 when training or scoring the subset.
Read columns 1–4 if you only need Gini. Regenerate old four-column subsets
from their original summit-bearing inputs with `--overwrite`.

The rule is CREsted's
`filter_regions_on_specificity`: the Gini of each peak across groups is computed
on the normalized peak heights (after the baseline weights), and a peak is
specific when its Gini exceeds `mean(gini) + K * std(gini)`; CREsted uses
`K = 1`. The mean and SD are taken over the fit peaks (the training folds by
default) and the cutoff is applied to every peak given, so the validation and
test peaks do not move the cutoff. `normalization_metadata.json` records
`specific_gini_threshold` and `n_specific_peaks`.

Outputs per group:

| File | Contents |
|---|---|
| `<group>.bw` | Normalised BigWig (CPM × baseline weight) |
| `specific_peaks.bed` | With `--specific-gini-std`: peaks with a high Gini across groups |
| `<group>.narrowPeak.bed.gz` | Copied from input (if present) |
| `normalization_summary.tsv` | Per-group: library size, CPM scale, anchor count, baseline weight, final scale |
| `constitutive_anchor_peaks.tsv` | Diagnostic: chosen anchor peak indices and Gini values |
| `normalization_metadata.json` | Fit ID, effective fit and scoring settings, input revisions, split and summary counts |
| `data_config.yaml` | Target paths, known scale and a completion record for `tools/run_experiment.py` |
| `targets.json` | Per-group `bigwig`, optional `peaks` and a `data_config` link to the fitted YAML |

Use `data_config.yaml` directly with the runner when the sampling regions
are already configured. If you also want to prepare regions, pass the
generated `targets.json` to `prepare_multitask`. The multi-task ChromBPNet,
parallel differential ChromBPNet and Dalmatian scripts read the same JSON.
All four paths check the tracks against the linked YAML and use its
`target_scale` when known, `target_fit` and `target_fit_id` for both fit modes.
An explicit `--target-scale` on these trainers overrides only the scale.
A single train-fitted set is still restricted to the recorded split.
With `--fit-peaks all` there is no split restriction.

A linked `targets.json` reads the current YAML and checks that the listed
tracks still match. The YAML written by `prepare_multitask` keeps that
specific fit ID. A configuration without an ID cannot use a record that has
one. If both files predate fit IDs, earlier overwrites cannot be detected.
Regenerate such fits once to bind future hand-offs.

Keep the linked files available. For an older unlinked `targets.json`, keep
the original name and the adjacent normalization records and YAML. If the
generated YAML has no `target_fit`, only a recorded `all` fit can be used.
Regenerate older training fits with `--overwrite`. A detached legacy list of
paths or a hand-written YAML without provenance looks like raw input. Restore
the generated hand-off before using it as normalized data.


### Multi-task BigWigs and peak sets

For raw tracks no normalization files are required.
Use `tools/prepare_multitask.py` to turn a targets JSON file into the input
fragment for the experiment runner. A task can name a BigWig directly or give
both a BigWig and a BED. Relative paths use the working directory.

```json
{"A B": {"bigwig": "a.bw", "peaks": "a.bed"}, "A0": {"bigwig": "b.bw", "peaks": "b.bed.gz"}}
```

```bash
python tools/prepare_multitask.py --targets-json targets.json --output runs/demo/inputs/tracks.yaml
```

The fragment sets `data_config.targets` and `sampler_config.sampler_args.intervals_path`.
Spaces become underscores before names are checked and sorted. The example
produces channels `A0` and `A_B`. All multi-task trainers use the same
consensus rule as bulk ATAC and scATAC preprocessing in `tools/_tracks_cli.py`.

- **Per-task peaks.** The union includes regions unique to one task. Duplicate,
  overlapping and touching intervals on one chromosome become one sampling
  region. Each input can be plain or gzipped. BED regions without summit
  information use their midpoint.
- **Summits.** `cerberus.iter_peak_rows` applies the same rules to merging,
  normalization, sampling and held-out BED selection. A filename containing
  `narrowPeak` declares the format (`cerberus.is_narrowpeak`, case insensitive).
  For a plain or gzipped BED, an unstranded MACS row is also recognized when
  it has exactly ten columns, `.` for strand, integer score and offset, numeric
  columns 7–9 and columns 7–8 that cannot represent a BED thick interval
  inside the peak. Use a narrowPeak filename for ambiguous or stranded MACS
  records. Ordinary BED and BED12 use the midpoint. For a recognized summit,
  `-1` means unknown and uses the midpoint when sampled. Other offsets must
  lie inside the peak. The example `chr1 850 1150 name 0 . 0 0 0 5` centers
  on 855 even when supplied directly as `.bed.gz`.
- **Consensus.** The merger takes the median of known absolute summit
  positions, ignoring `-1` and
  plain BED intervals, then writes the offset from the merged start. For
  example, summits at 1020 and 1040 in a union spanning 900–1900 give offset
  130. A 100 bp training window spans [980, 1080).
- **Reuse.** The YAML points to `merged_peaks.<hash>.bed` or
  `merged_peaks.<hash>.narrowPeak.bed` beside it. The latter name tells
  `IntervalSampler` to read column 10. A region with no known summit in a
  mixed set gets `-1`. Updated regions get a new file, so earlier runs keep
  their inputs.
- **Shared peaks.** Pass `--peaks shared.bed` or the existing scATAC
  `bulk_merge.narrowPeak.bed.gz` to use that file directly. This skips the
  merge, including when per-task files are also listed. To reproduce a historical sampling
  distribution with repeated regions, pass the original BED explicitly.

For a single invocation, load the [shared files](usage.md#shared-training-files)
and the reference with `preprocess_tracks.yaml`. The preprocessing step supplies
the targets and the sampling intervals. Omit any dataset YAML in this case.

```bash
cfg=examples/configs
python tools/run_experiment.py "$cfg"/{data,sampler,model,train,run}.yaml \
    "$cfg/inputs/hg38.yaml" "$cfg/preprocess_tracks.yaml" \
    --set preprocess.tracks.targets-json=/data/targets.json --set run.dir=runs/from_json
```
