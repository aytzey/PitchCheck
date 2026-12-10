# Signed cortical evaluation and offline calibration

`/score` and refinement now use `context_cortical_utility_v1`, the same frozen
objective. The historical global absolute-value features and neural-signal keys
remain API diagnostics. They do not determine the new utility.

TRIBE predicts the average subject on the **cortical** fsaverage5 mesh. These
outputs are not this recipient's fMRI or a persuasion probability. The
[16-study 2025 mega-analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12586322/)
motivates studying measured reward and mentalizing responses. Transferring that
research to TRIBE-predicted, coarse cortical-network patterns is an explicit
working hypothesis. A cortical limbic/default label does not establish a
measured reward/mentalizing ROI; no striatum or other subcortical ROI is scored.

## Atlas provenance and signed features

`tribe_service/assets/schaefer100_yeo7_fsaverage5.npy` contains 20,484 uint8 labels,
left hemisphere first, 10,242 vertices per hemisphere. The labels are derived
from the real Schaefer2018 100-parcel fsaverage5 annotations, aggregated using
the Yeo2011 7-network names present in each parcel's source name. Background/
medial-wall vertices are excluded, not assigned a biological network. The
[CBIG README](https://github.com/ThomasYeoLab/CBIG/tree/634f676630929a71297852d01dd92a287103e861/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal)
describes the surface resampling and network assignment. The source commit,
both annotation hashes, derived-asset SHA256 and source URLs are recorded in
`tribe_service/assets/cortical_atlas.json`; the source MIT license is bundled.
The verified model ordering comes from
[TRIBE utils_fmri.py](https://github.com/facebookresearch/tribev2/blob/af58661791a351a448a489042a28f6c37e1c14b7/tribev2/utils_fmri.py).

Rebuild from **locally downloaded** pinned annotation files (no runtime download):

```sh
python scripts/build-cortical-atlas.py /path/lh.annot /path/rh.annot
```

The builder rejects a mismatched annotation hash or vertex ordering. Runtime
loading checks the derived hash and exact shape. Other vertex counts/model IDs,
missing assets and nonfinite predictions explicitly lack regional evidence.

Each hemisphere/network exposes signed mean, median, and at most 64 temporal
bins with their original segment-index ranges. Scoring uses the full trace.
The compact frozen feature schema `signed_cortical_patterns_v1` contains default,
limbic, control and attention contrasts plus opening, closing, continuity and
temporal variation. Network contrasts compare each segment's regional median
with its cortical median and divide by a centered dispersion (P75 absolute
deviation, with centered mean absolute deviation for sparse patterns), followed
by `tanh`. Adding a common cortical offset or multiplying by a positive scalar
does not improve utility. Opposite signed patterns remain distinguishable.

Default readout weights, in the exposed feature order, are
`[.30, .20, .05, .05, .15, .15, .10, 0]`. They are **untrained research hypotheses**,
not empirically fitted persuasion coefficients. Neural utility is
`50 + 40*tanh(sum(weight*feature)*numerical_quality)`. At full numerical quality,
it carries 60% of the shared objective; independently assessed context-fit
facets carry 40%. Missing/poor evidence increases the context share rather than
inventing a neural difference. Without context facets, the neural utility is
returned alone. The LLM's holistic scalar is diagnostic and never a training
label or a substitute for facets.

Continuity's frozen readout value remains `-mean(abs(diff(focus)))` in `[-2, 0]`.
Its **diagnostic display** maps that known domain to 0–100: stable supported
patterns can display 100 and strong oscillation displays low values. Missing,
zero or numerically unusable evidence displays neutral 50. The compatibility
keys `clarity` and `processing_fluency` describe regional predicted-pattern
continuity here, not measured human clarity or fluency. This display correction
does not change the feature schema, fitted coefficients or shared utility.

Refinement applies a **3-point context tolerance** before common-objective
selection when the original is eligible: a candidate below original context
minus three cannot win through neural utility. Three points is a small bounded
policy allowance for minor differences in context assessment, not an empirically
validated persuasion threshold. Within that allowance, TRIBE retains its 60%
role at full numerical quality. An ineligible original imposes no context floor.
Rejected rows expose `context_rejection` with scores, tolerance and reason.
Context facets are assessed by different score/refinement interpreters; sharing
the formula does not promise identical facet judgments across separate calls.

## Segment alignment and controlled drafts

Upstream [`predict`](https://github.com/facebookresearch/tribev2/blob/af58661791a351a448a489042a28f6c37e1c14b7/tribev2/demo_utils.py)
returns a prediction row for each kept segment; empty segments may be removed.
The service keeps those actual segment start/duration/timeline intervals and
matches overlapping Word events to validated original character offsets. It
does not apply the upstream five-second compensation again. Direct-text
intervals remain explicitly **synthetic word order**, not elapsed recipient
time or measured attention. If offsets are unavailable, legacy proportional
localization is explicitly approximate; actual model intervals remain available.
The absolute-amplitude trace is kept as an API diagnostic. It does **not** select
weak/peak repair spans in the primary signed-evidence report, planner or writer.
Those briefs use the active readout's ranked signed interventions and choose
the text to edit from its actual meaning and recipient context. No per-segment
decomposition of the aggregate objective is invented. When regional evidence
is missing/zero, neural guidance is explicitly unavailable and contextual
commentary remains usable; absolute weak-span guidance is not reactivated.

The ndarray return contract of `score_text` is retained. Per-request scalar
metadata travels with the result and its bounded cache copies; no segment,
event DataFrame or model/GPU references are retained. Array slicing/reordering
or numeric transformations discard attribution. The cache byte budget includes
metadata and unload clears it. Attribution never depends on global last-request
metrics.

The existing single writer call still produces exactly three drafts. Two
recorded interventions target the largest opportunity under the same active
readout weights/ranges/directions; the third is a minimally reordered control.
They preserve supplied facts, original intent, recipient preferences, voice,
numerical/product scope, and 80–120% source length. Real TRIBE evaluates each
draft once. Existing supported-fact/intent/preference/voice checks and length/
concrete-detail rejection determine eligibility; failed drafts cannot win.
Incompatible candidate/runtime evidence cannot establish an uplift. The
original remains the fallback. Component and neural deltas compare the same
model/encoder/device/batch/input mode, atlas, feature version and readout.

## Independent offline readout

**No human-labelled or outcome dataset is bundled, and no fitted outcome claim
is made.** The service works without an artifact. To fit later, collect frozen
feature pairs labelled independently as `human_preference` or `observed_outcome`.
Do not use the writer/critic's own judgments as labels. Keep all related source
messages, variants, recipients and campaigns in one stable `group_id`; if groups
overlap through those identities, merge them before fitting. That ownership is
part of dataset preparation, not something the fitter can infer from numbers.

Every JSONL row has this shape (feature objects must contain all eight fields):

```json
{"group_id":"independent-campaign-or-recipient-group","label_source":"human_preference","compatibility":{"...":"copy exact empirical_evidence.compatibility"},"preferred":{"...":"eight frozen numeric features"},"other":{"...":"eight frozen numeric features"}}
```

Save the exact compatibility object separately as `signature.json`, then run:

```sh
python scripts/calibrate-tribe-readout.py independent-pairs.jsonl signature.json readout.json
```

The small CPU fitter uses regularized pairwise logistic regression and a
deterministic **grouped** train/holdout split. Fewer than eight train groups and
two holdout groups remains explicitly untrained. The JSON artifact records the
dataset hash, label sources, feature schema, runtime/atlas signature, group
split, regularization and held-out prior/fitted accuracy and logistic loss.
It becomes usable only when holdout accuracy is at least the default prior's
and loss improves; these are preference discrimination checks, not recipient
probability calibration or independent proof of persuasion.

To consume a usable artifact, set `TRIBE_READOUT_PATH=/local/readout.json` and
restart the service. Loading requires exact schema/runtime/atlas compatibility,
finite correctly shaped weights, independent label sources, a disjoint group
split and the recorded held-out improvement. Missing, malformed or incompatible
artifacts expose `artifact_rejected` and retain the explicit research default.
Only JSON/NumPy arrays with pickle disabled are read. No training, network
download or additional model inference occurs on the request path.

Tests use clearly synthetic predictions and preferences to check sign,
alignment, splitting, learning, malformed artifacts and API behavior. Synthetic
training is test-only and produces `synthetic_test_only` artifacts which runtime
loading rejects. These tests do not validate human persuasion.
