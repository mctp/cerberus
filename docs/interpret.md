# Interpretation (`cerberus.interpret`)

`cerberus.interpret` scores how a model's condition-specific predictions can be
explained. It divides the work in two:

- **Estimators are called, not rewritten.** For PyTorch models, gradients and
  Integrated Gradients come from [Captum](https://captum.ai), and DeepLIFT-SHAP,
  in-silico mutagenesis (ISM) and dinucleotide shuffles from
  [tangermeme](https://github.com/jmschrei/tangermeme). Both are optional
  dependencies: `pip install -e .[extras]`.
- **The protocol is defined here.** That covers what is attributed (a
  condition or a contrast), the reference set shared by every model, the checks
  a map must pass, the edit-panel metrics and the genomic-block bootstrap
  intervals.

Models outside PyTorch (for example a JAX model, or one behind a prediction API)
connect through a small backend protocol, so they are scored with the same
metrics.

## What is attributed

A readout is two choices: the quantity read for each task (a `Quantity`) and how the tasks are
combined (a `ContrastBasis`, or one weight vector).

| Object | Output | Use |
|---|---|---|
| `QuantityReadout(model, quantity)` | `(B, T)` per-condition values of any `Quantity` | log counts, a profile window or predicted counts, on the total or the accessibility branch |
| `LogCountsReadout(model, branch)` | `(B, T)` per-condition log counts | the log-count `QuantityReadout`; `branch="accessibility"` explains a bias-factorized model without its Tn5 bias branch (`ChromBPNet.accessibility_log_counts`) |
| `readout_weights(target, n_tasks, mode)` | `(T,)` weights | `"absolute"`: the target; `"mean_ovr"`: target minus the mean of the others |
| `WeightedReadout(readout, weights)` | `(B,)` | the scalar handed to Captum and tangermeme |
| `ContrastReadout(readout, basis)` | `(B, K)` | every row of a `ContrastBasis` at once |

`cerberus.interpret.AttributionTarget` ([Scalar attribution targets](usage.md#scalar-attribution-targets))
names eight fixed combinations of a quantity and a task combination (profile-bin and
pairwise-delta targets among them) on the combined output. It lives in
`cerberus.interpret.readout` with the other readouts; `cerberus.attribution` still re-exports it.
A `QuantityReadout` plus a weight vector covers any linear contrast of any quantity, including on
the accessibility branch.

### Quantities

`cerberus.quantity.Quantity` (also `cerberus.Quantity`) says which per-task value is read. It is
defined once for predictions and for observed tracks, so a loss term, a metric and a readout that
say "log counts" use the same number.

| Field | Options | Meaning |
|---|---|---|
| `output` | `"log_counts"` | the count head, `(B, T)` |
| | `"profile_window_sum"` | profile logits summed over `window` output bins |
| | `"pred_count_window_sum"` | `softmax(logits) * exp(log_counts)` summed over `window` |
| | `"profile_shape"` | how far the predicted profile is from flat: `sum_l p_l * (z_l - mean(z))`, `p = softmax(z)` detached |
| `branch` | `"total"` | the model's output |
| | `"accessibility"` | a bias-factorized model's accessibility branch, without the Tn5 bias branch (`ChromBPNet.accessibility_log_counts`, `ChromBPNet.accessibility_output`) |
| `window` | `(start, end)` or `None` | output bins of the two window sums; `None` is every bin, one bin is `(i, i + 1)` |

A model with a scalar log-count head and no profile returns `cerberus.output.LogCountOutput`
(`AlphaGenomeFinetune`): a `PeakRegressionOutput` whose `predictions`, `(B, T)`, are log counts
and are also exposed as `log_counts`. `Quantity("log_counts").readout(model)`,
`LogCountsReadout(model)`, `WeightedReadout` and `ContrastReadout` read it like the count head
of a profile + count model. The three profile quantities and `branch="accessibility"` raise a
`ValueError` for it. A plain `PeakRegressionOutput` is not read: its scalars need not be log
counts (DeepPBMC's are linear signal), and it has no `log_counts`.

```python
from cerberus import Quantity
from cerberus.interpret import WeightedReadout

quantity = Quantity("log_counts", branch="accessibility")
readout = quantity.readout(model)                   # QuantityReadout: (B, 4, L) -> (B, T)
values = quantity.predicted(model(x))               # (B, T) from a model output
observed = quantity.observed(targets, pseudocount)  # log(sum_l targets + pseudocount), (B, T)
quantity.to_dict()                                  # the run's score_config.readout.quantity

footprint = Quantity("profile_window_sum", window=(450, 550))
scalar = WeightedReadout(footprint.readout(model), basis.row("CD14_vs_CD16"))
```

A model trained without a bias branch has no `"accessibility"` branch: its total already is
accessibility. Profile logits are defined only up to a constant per task, so
`"profile_window_sum"` has no observed value (`quantity.has_observed` is false).

`"profile_shape"` (`cerberus.quantity.profile_shape`) is the profile attribution target of BPNet
and ChromBPNet, read for each task. `"log_counts"` asks which bases change how many reads a region
has; `"profile_shape"` asks which bases change where the reads fall, and does not depend on the
count head.

- **Value.** Logits `[2, 0, 0, -2]` give probabilities `[0.776, 0.105, 0.105, 0.014]` and the
  value `0.776 * 2 + 0.014 * (-2) = 1.52`. A flat profile gives 0. The value equals
  `KL(p || uniform) + KL(uniform || p)` and does not change when a constant is added to the logits.
- **Gradient.** The probabilities are detached, so they act as fixed weights
  (`d value / d z_l = p_l - 1 / L`), as in BPNet and ChromBPNet.
- **Window.** It reads every output bin and takes no `window`. It has no observed value.
- **Tn5 bias.** Enzyme sequence preference changes where reads fall much more than how many there
  are, so it enters this quantity. On a bias-factorized model, read `branch="accessibility"`.

```python
shape = Quantity("profile_shape", branch="accessibility")
scalar = WeightedReadout(shape.readout(model), basis.row("CD14"))
```

The log-count contract itself is a set of functions on tensors in `cerberus.quantity`, called by
the losses and metrics: `observed_counts`, `observed_log_counts`
(`log(sum_l targets + pseudocount)`), `predicted_log_counts` (the count head in the same
`log(count + pseudocount)` space), `total_log_counts` (one value per locus over all tasks),
`log_count_contrasts` (predicted and observed log counts on one `ContrastBasis`) and
`log_count_deltas` (predicted and observed log fold change between two channels).

The contrast-space losses and metrics are built from those two functions, so a loss and the
metric reported for it read the same pair of tensors:

| Contrast | Loss | Metric | Shared pair |
|---|---|---|---|
| one-vs-rest | `MultitaskBPNetOneVsRestLoss` | `OneVsRestLogCountsMetrics` | `log_count_contrasts` on `ContrastBasis.one_vs_rest` |
| delta between two channels | `DifferentialCountLoss`, `MultitaskBPNetJointDifferentialLoss` | `DifferentialLogCounts*` metrics | `log_count_deltas` (a `pair_basis` row) |

### Contrast bases

`cerberus.contrast.ContrastBasis` (also `cerberus.ContrastBasis`) names `K` linear readouts over
the `T` task outputs and holds their `(K, T)` weight matrix. The same object can weight a loss,
define a metric and pick an attribution target, so all three use one contrast.

| Constructor | Rows (`K`) | Row `k` |
|---|---|---|
| `absolute(tasks)` | `T` | one task |
| `one_vs_rest(tasks)` | `T` | the task minus the mean of the other tasks |
| `pairwise(tasks, pairs=None)` | one per pair (all `T(T-1)/2` by default) | `a - b` |
| `lineage(tasks, splits, shared=True)` | 1 + one per split | `shared`: `1/sqrt(T)` everywhere; each split `(name, left, right)`: the unit-norm balance `sqrt(rs/(r+s)) * (mean(left) - mean(right))` |
| `pca(tasks, values, n_components=None)` | up to `T` | principal directions of a `(N, T)` target matrix (columns centered), largest variance first |
| `from_rows(tasks, rows)` | one per given row | any weights, given as `{task: weight}` or a full vector |

```python
from cerberus import ContrastBasis
from cerberus.interpret import ContrastReadout, LogCountsReadout, WeightedReadout

basis = ContrastBasis.lineage(cells, [
    ("lymphoid_vs_myeloid", lymphoid, myeloid),
    ("CD14_vs_CD16", ["CD14_monocyte"], ["CD16_monocyte"]),
])
coordinates = basis.project(log_counts)        # (B, T) -> (B, K); numpy or torch, any axis=
scalar = WeightedReadout(LogCountsReadout(model), basis.row("CD14_vs_CD16"))
every_row = ContrastReadout(LogCountsReadout(model), basis)   # (B, K)

pca = ContrastBasis.pca(cells, train_log_counts)   # fit on training loci only
pca.save(run_dir / "contrast_basis.json")          # and keep it with the run
```

`ContrastBasis.from_name(name, tasks)` gives the basis that a configuration or a command line
names: `"absolute"`, `"one_vs_rest"` and `"pairwise"` are built from the task names (pairwise
with both orders of every pair, so `b_minus_a` is a row as well as `a_minus_b`), and any other
value is the path of a saved basis, which must be over the same tasks in the same order.
`tools/export_tfmodisco_inputs.py` reads its `--basis` this way, so a step of the `interpret`
stage attributes a row of a lineage or PCA basis by naming the file:

```yaml
interpret:
  attributions:
    tool: export_tfmodisco_inputs
    quantity: log_counts
    basis: ${run.dir}/contrast_basis.json
    basis-row: CD14_vs_CD16
```

`basis.project_log(values)` is `basis.project(log(values))` for positive values such as counts
plus a pseudocount; a pairwise basis takes the log of the ratio. `cerberus.contrast.pair_basis(n_tasks,
minus, plus)` is the cached one-row basis `values[plus] - values[minus]` by channel index.

`K` need not equal `T`. A basis that reweights a loss along its rows should be orthonormal
(`basis.is_orthonormal()`): the lineage basis of a sequential binary partition and a full PCA
basis are, one-vs-rest and pairwise rows are not. Absolute, one-vs-rest and pairwise projections
are computed by indexing and subtraction; `readout_weights` and `cerberus.one_vs_rest_contrast`
return exactly what they returned before and are now rows and projections of these bases.

## Estimators

| Function | Computed by | Returns |
|---|---|---|
| `saliency(readout, x, weights)` | Captum `Saliency(abs=False)` | raw gradient, all four bases |
| `input_x_gradient(readout, x, weights)` | Captum `InputXGradient` | gradient at the observed base |
| `expected_integrated_gradients(backend, x, references, weights, steps, quadrature, engine)` | Captum `IntegratedGradients(multiply_by_inputs=False)`, one call per reference chunk | `ExpectedIG` (complete allocation, hypothetical scores, residual) |
| `deep_lift_shap(readout, x, weights, references=..., hypothetical=...)` | tangermeme `deep_lift_shap` | observed-base or hypothetical scores |
| `ism(readout, x, weights, start, end)` | tangermeme `saturation_mutagenesis(raw_outputs=True)` | readout change of every substitution (not tangermeme's z-scored aggregate) |
| `compute_ism_attributions(target_model, inputs, span)` | plain PyTorch, one forward per position | `(B, 4, L)` tensor of substitution deltas; observed base holds `-mean` of the four (TF-MoDISco convention) |
| `compute_taylor_ism_attributions(target_model, inputs, span, tf_modisco_format)` | plain PyTorch, one forward and one backward | first-order Taylor ISM (Sasse et al. 2024), same layout as exact ISM |
| `mean_center_attributions(attrs)` | NumPy | `(N, 4, L)` minus the per-position mean over bases |
| `dinucleotide_references(x, n, seed)` | tangermeme `ersatz.dinucleotide_shuffle` | `(n, 4, L)` references |
| `shuffled_references(x, n, seed)` | NumPy (the PBMC benchmark's generator) | `(n, 4, L)` mononucleotide shuffles |
| `estimator_versions()` | `importlib.metadata` | installed Captum and tangermeme versions, to store with results |

The two plain-PyTorch ISM functions take a scalar target module (an `AttributionTarget` or a
`WeightedReadout`) and torch tensors, and moved here from `cerberus.attribution`, which still
re-exports them.

`x` is one-hot DNA `(4, L)` or a batch `(N, 4, L)`; arrays go in and come out
as NumPy.

```python
from cerberus import interpret as ci

readout = ci.LogCountsReadout(model, "accessibility")        # exclude the Tn5 bias
w = ci.readout_weights(target=2, n_tasks=7, mode="mean_ovr")  # condition 2 vs the rest

grad = ci.saliency(readout, x, w)
dls = ci.deep_lift_shap(readout, x, w, references=ci.dinucleotide_references(x, 20, seed=0))

backend = ci.ReadoutBackend(readout, device="cuda")
eig = ci.expected_integrated_gradients(backend, x, ci.shuffled_references(x, 25, seed=0), w, steps=25)
print(eig.engine, eig.scaled_residual)                       # "captum 0.9.0", completeness error
```

**Expected IG engines.** `engine="captum"` (the default for a PyTorch
`ReadoutBackend`) integrates with Captum. `engine="backend"` integrates the
backend's own gradients with the same nodes. Use it for any
`GradientBackend` (the default for non-PyTorch backends), or to reproduce the
PBMC benchmark records bit for bit. On PyTorch models the two engines agree
to float32 precision, which the test suite checks.

**Captum's trapezoid weights.** In Captum 0.9.0, `riemann_trapezoid` weights
each of its `n` nodes on `[0, 1]` by `1/n`, with the two ends halved. The
weights therefore sum to `(n − 1)/n`, and completeness falls short by `1/n`:
4% at 26 nodes, 1% at 101. The Captum engine rescales by `n/(n − 1)`, which
gives the trapezoid rule exactly. A test fails if a Captum release changes
this convention. Gauss-Legendre weights are used unchanged.

**DeepLIFT-SHAP conservation.** tangermeme raises when attributions do not sum
to the readout difference within `warning_threshold`. This happens when a
model uses an operation that has no DeepLIFT rule. Register the operation with
`additional_nonlinear_ops`, or use Expected IG instead.

## Models outside PyTorch

A backend is any object with `batch_size` and the methods below:

| Protocol | Methods | What it can be scored on |
|---|---|---|
| `ForwardBackend` | `predict(values) -> (N, T)` | occlusion and random-window rows of the edit panel |
| `GradientBackend` | `predict`, `gradient(values, weights) -> (N, 4, L)` | everything, with Expected IG from `engine="backend"` |

`ReadoutBackend(readout, device, batch_size)` is the PyTorch implementation.
A JAX model implements `gradient` with `jax.grad` of `weights @ readout`. A
model behind an API implements `predict` only.

## Checks every map must pass

Calling a standard estimator does not make its settings right for a given
model. These checks belong to the protocol:

| Check | Function | Fails when |
|---|---|---|
| Completeness | `ExpectedIG.relative_residual`, `scaled_residual` | the allocation does not sum to the readout difference (too few steps) |
| Step convergence | `step_convergence(backend, x, refs, w, steps=(25, 100))` | coarse and fine integration choose different positions (`map_r`) |
| Reference convergence | `reference_convergence(backend, x, refs_a, refs_b, w)` | the map depends on which references were drawn |
| Sign balance | `contribution_offset(scores, x)` | a map-wide offset (`offset_sd`) would push TF-MoDISco toward one sign |

`map_agreement(a, b, x)` compares two maps on their observed-base
contributions, the quantity windows and seqlets are called on. Centering scores
over bases does not remove a contribution offset. It shifts the mean, so
`contribution_offset` reports the offset rather than correcting it.

## Edit-panel metrics

The edit panel asks two questions of one locus:

- **Selectivity.** Does shuffling the window that occlusion picks lower the
  target condition more than every other condition?
- **Readability.** Does the window that a gradient method picks do as well?

`make_edit_bank(x, seed)` fixes the edits before any model is run: 50
windows of 20 bp tiling the central 1,000 bp, each shuffled 8 times, and 32
SNV positions with all three alternatives. `score_locus` runs a backend on
every edit. `evaluate_locus` chooses one window per method on the first four
shuffle repeats and scores it on the other four. `interpret_locus` does all of
this for one locus.

| Method | Window chosen by |
|---|---|
| `"occlusion"` | largest readout drop on the selection repeats (outputs only) |
| `"input_gradient"` | summed, base-centered readout gradient (gradient backends) |
| `"expected_ig"`, `"path_gradient"` | Expected IG hypothetical scores, centered mean path gradient |
| `"random"` | a seeded control window |
| any key of `attributions=` | that `(4, L)` map, e.g. `deep_lift_shap(..., hypothetical=True)` |

Each row reports `preferential_drop_10pct`, `worst_rest_margin`,
`random_adjusted_drop` and `heldout_window_percentile`. The input-gradient row
adds SNV and 20-bp window Taylor fidelity (`snv_taylor_metrics`,
`window_taylor_additivity`). The Expected IG row adds `scaled_ig_residual` and
`ig_engine`.

```python
rows = [
    row
    for locus in panel                       # chosen by observed specificity, never by a model
    for row in ci.interpret_locus(
        backend, locus.x, locus.target, seed=20260930 + locus.index,
        metadata={"locus": locus.index, "block": f"{locus.chrom}:{locus.start // 1_000_000}"},
    )
]
```

With `seed = 20260930 + locus index`, 25 references, 100 trapezoid steps and
`engine="backend"`, `interpret_locus` reproduces the PBMC interpretation
benchmark. The research write-up and worked example of that benchmark are kept
with the experiments that produced it, not in this library.

## Across loci

`block_bootstrap_mean`, `block_bootstrap_ratio`, `paired_difference` (model A
minus model B on the same loci) and `retrieval_ratio` (grad/EIG) resample
genomic blocks, for example 1-Mb bins, so nearby loci are not treated as
independent. The intervals cover locus sampling, not variation between
training seeds.
