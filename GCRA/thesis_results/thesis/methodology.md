# Methodology — temporal propagation with geometry-adaptive fusion

Thesis chapter draft. Frozen reference code:
[0e92c85](https://github.com/riccardo-5/GCRA-ConfidencePropagation/tree/0e92c857b15e5ee8388f66c8b40b819b352223ce).
The commits identified in the [report index](../report_index.csv) are retained for the historical experiments.
This chapter describes the pipeline actually evaluated; it does not modify the code
or attribute unverified learning capabilities to the network.

## 1. Objective and scope

Semantic segmentation of LiDAR point clouds in driving scenarios is affected by
sensor distance, sampling density and changes in acquisition conditions.
This work addresses the reliability of predictions from a pretrained network
by leveraging information available in earlier scans. A point observed near
the sensor in the past may provide a useful semantic distribution when a
corresponding region is subsequently observed with greater uncertainty.

The work starts from the project's GCRA infrastructure but isolates temporal
probability propagation using a frozen network. Unlike online parameter
adaptation, the proposed method operates exclusively in prediction space:
it requires no backpropagation, optimization, BatchNorm updates or target
training. Multi-view test-time augmentation (TTA) is investigated in an
ablation. Throughout this chapter TTA means test-time augmentation, not
test-time adaptation through weight updates.

The specific contribution replaces the constant temporal fusion coefficient
with a coefficient that depends on the confidence of the two predictions
and the local geometric distance of the correspondences. The design separates
the contribution of propagation, confidence-based modulation, and the
geometric factor. KISS-ICP pose estimation is a secondary comparison,
not a new odometry algorithm.

## 2. Reference semantic prediction

Let $\mathcal{P}_t=\{x_{t,i}\}_{i=1}^{N_t}$ be the point cloud at frame $t$,
with $x_{t,i}\in\mathbb R^3$ expressed in the local LiDAR coordinate system
in metres. The model $f_\theta$ is a sparse-convolution MinkUNet18 with
one input channel (a constant unit feature in the evaluated protocol)
and $C=7$ output classes. Coordinates are voxelized at 0.05 m resolution.
Softmax is applied to voxel logits, and probabilities are mapped back
to the original points using the inverse voxelization map. The prediction
for point $i$ is

$$
p_{t,i}=\operatorname{softmax}(f_\theta(\mathcal{P}_t))_i,
\quad \hat y_{t,i}=\arg\max_c p_{t,i,c},
\quad c_{t,i}=\max_c p_{t,i,c}.
$$

The notation implicitly includes voxelization and devoxelization.
The maximum softmax probability is used as a confidence score, not as
an already calibrated probability of correctness. Parameters $\theta$
remain frozen; inference is performed in evaluation mode without gradients.

The configuration and the checkpoint filename
`epoch=99-step=12499.ckpt` are consistent with the Synth4D-KITTI source
model distributed with GIPSO (Saltori et al., 2022). Binary identity with
the upstream release and the actual training split have not been verified.
The Phase C audit instead corroborates the identity of the converted
weights used across the six project experiments. See
[provenance](../provenance/README.md) for details and bibliography.

### 2.1. Test-time augmentation ablation

Multi-view TTA computes four predictions, each mapped back to the same
original points before aggregation. If $p_{t,i}^{(v)}$ denotes the
distribution produced in view $v$, the arithmetic mean is

$$
\bar p_{t,i}=\frac{1}{4}\sum_{v=0}^{3}p_{t,i}^{(v)}.
$$

The deterministic views are: identity; X-axis reflection, Z-axis rotation
of $+\pi/6$ and scale 1.02; Y-axis reflection, rotation of $-\pi/6$ and
scale 0.98; X- and Y-axis reflection, rotation of $+\pi/4$ and scale 1.
These transformations do not change the model. Discrete disagreement is
defined by at least two distinct argmax classes among the four views.

The sequence 08 ablations evaluate TTA and target selection by distance,
confidence, disjunction/conjunction, and agreement/disagreement.
Because multi-view averaging did not improve global mIoU in the observed
protocol, the final experiments use only the identity view. This limits
complexity and isolates the contribution of geometry; it does not show
that TTA is generally ineffective.

## 3. Temporal selection and spatial alignment

At most one past frame $j<t$ is associated with each current frame $t$.
The selection searches backwards within 45 frames for the first frame
whose translation relative to $t$ is at least 10 m. If none exists, it
uses $j=t-15$ when available; otherwise no transfer is performed. Distance
is calculated from KITTI poses even in the KISS-ICP experiments. Neither
the current frame as its own predecessor nor future scans are used.

Let $T_t\in SE(3)$ transform the LiDAR frame $t$ into the initial reference
frame. For KITTI poses, with calibration $A$ from the LiDAR to the reference
camera and camera pose $P_t$, the conversion is $T_t=A^{-1}P_t A$.
For KISS-ICP, the estimated poses are treated directly as LiDAR transforms
in the initial reference frame. Pose checks verify matrix consistency
(orthonormal rotations, positive determinant and initial origin).

Projection of a past point into the current frame is given by

$$
\begin{bmatrix}\tilde x_{j,k}\\1\end{bmatrix}
= T_t^{-1}T_j\begin{bmatrix}x_{j,k}\\1\end{bmatrix}.
$$

The transformation compensates for sensor motion, not independent
object motion. KISS-ICP 1.2.3 is used as an alternative backend for the
relative transformation (deskew disabled and one registration thread
in the frozen protocol). SuMa is included in the initial sequence 08
ablations but not in the final KITTI/KISS-ICP comparison for sequences
09 and 10. Retaining KITTI pairing enables a controlled comparison of
alignment; it does not demonstrate operation entirely independent of
official poses.

## 4. Temporal probability propagation

### 4.1. Selection masks

Define the reliable source-point set as

$$
S_j=\{k: \|x_{j,k}\|_2<20\,\mathrm{m}\ \land\
                \max_c p_{j,k,c}>0.85\}.
$$

Distance is measured relative to the sensor in the past frame, before
projection. In the final protocol a candidate target belongs to

$$
L_t=\{i:c_{t,i}<0.70\}.
$$

The 25 m distance threshold defines the `far` region for analysis; it
is not a necessary condition for a target point to receive transfer.
To preserve the order and chunks of the previous computation, the
implementation also queries kNN for the disjunction of `far` and
`low`; the actual fusion mask includes only `low` points with at
least one valid correspondence. This implementation must not be
described as a distance/confidence AND filter.

### 4.2. Geometric interpolation

For each current candidate point $x_{t,i}$, up to $K=5$ neighbours are
searched among the projected source points. Let $d_{ik}$ be the Euclidean
distance between $x_{t,i}$ and $\tilde x_{j,k}$; the retained neighbours are

$$
V_i=\{k\in \operatorname{kNN}(i):d_{ik}<0.30\,\mathrm{m}\}.
$$

A point receives information only if $V_i$ is nonempty. Past semantic
distributions are aggregated using inverse-distance weights:

$$
w_{ik}=\frac{1}{d_{ik}+10^{-6}},\qquad
\tilde w_{ik}=\frac{w_{ik}}{\sum_{\ell\in V_i}w_{i\ell}+10^{-12}},
\qquad
q_i=\sum_{k\in V_i}\tilde w_{ik}p_{j,k}.
$$

The small denominator constant provides numerical stability; the
distribution is normalized up to its negligible stabilizing effect.
Invalid neighbours receive zero weight. For a fixed backend, the
temporal index, masks and correspondences are shared by Fixed, Ratio
and Geometry. Geometry does not guarantee semantic identity: moving
objects and nearby surfaces can produce incorrect correspondences.

## 5. Adaptive fusion: proposed contribution

For active points the final distribution takes the form

$$
p_i^{\mathrm{out}}=(1-\alpha_i)p_{t,i}+\alpha_i q_i.
$$

For other points $p_i^{\mathrm{out}}=p_{t,i}$. The following
variants are compared:

- **Source:** current prediction without transfer.
- **Fixed:** $\alpha_i=\alpha_{\max}=0.80$.
- **Ratio:** weight modulated by distribution confidence.
- **Geometry:** Ratio multiplied by a Gaussian geometric factor.

Defining $c_s=\max_c q_{i,c}$ and $c_t=\max_c p_{t,i,c}$, Ratio is

$$
\alpha_i^{\mathrm{ratio}}=
\alpha_{\max}\frac{c_s}{c_s+c_t+10^{-12}}.
$$

Note that $c_s$ is the confidence of the interpolated distribution $q_i$,
not the mean of the individual source-point confidences. This can
attenuate transfer when neighbours have disagreeing distributions.

Let $d_i^{\min}=\min_{k\in V_i}d_{ik}$. Geometry is defined by

$$
\boxed{
\alpha_i^{\mathrm{geom}}=
\alpha_{\max}\frac{c_s}{c_s+c_t+10^{-12}}
\exp\left(-\frac{(d_i^{\min})^2}{2\sigma^2}\right)
},\qquad \sigma=0.15\,\mathrm{m}.
$$

The code uses the minimum of all kNN distances for active points:
since at least one neighbour is below the threshold and the minimum
is necessarily valid, it equals the minimum over $V_i$.

Since $0\le c_s/(c_s+c_t+\epsilon)\le1$ and the Gaussian factor
belongs to $(0,1]$, it follows that $0\le\alpha_i^{\mathrm{geom}}\le
\alpha_i^{\mathrm{ratio}}\le0.80$. At fixed confidence the weight
decreases with the residual; at $d_i^{\min}=\sigma$ the factor is
$e^{-1/2}\simeq0.607$, and at the 0.30 m validity boundary it
approaches $e^{-2}\simeq0.135$. Fusion remains a convex combination
of distributions (within numerical precision) and requires no new
features or network updates.

The geometric factor is a local reliability heuristic, not a
certified probabilistic estimate of pose uncertainty. It can attenuate
incorrect transfers but also useful corrections. It guarantees
neither lower ECE nor higher accuracy in every frame; its benefit
must be tested empirically.

## 6. Experimental protocol

The first 200 scans of SemanticKITTI sequences 08, 09 and 10 are used
with the same checkpoint, semantic mapping and hyperparameters. Sequence
08 guided the ablations; 10 informed the fusion choice; 09 was evaluated
after the parameters were frozen. Sequence 09 is therefore independent
in the experimental sequence, not necessarily independent of historical
checkpoint training.

Seven macroclasses are used (vehicle, pedestrian, road, sidewalk,
terrain, manmade, vegetation); ignored labels are excluded from
denominators. The project-specific map assigns 17 raw semantic IDs
that GIPSO ignores: scores are not directly comparable to upstream
scores or to the official 19-class benchmark. Sequences 09 and 10
belong to the official SemanticKITTI training split, not the hidden
test set. Labels are used for evaluation and qualitative analysis,
not as input to fusion.

| Parameter | Frozen value |
|---|---:|
| Voxel resolution | 0.05 m |
| Fallback frame step | 15 |
| Search window | 45 frames |
| Ego-motion distance | 10 m |
| Source radius | 20 m |
| Source confidence | > 0.85 |
| Target confidence | < 0.70 |
| Far region (analysis) | > 25 m |
| Number of neighbours | 5 |
| Maximum valid distance | < 0.30 m |
| Maximum fusion weight | 0.80 |
| Sigma | 0.15 m |
| Pseudo-label threshold | >= 0.60 |
| Final views | 1 |

### 6.1. Evaluation metrics

For each valid point, the final prediction is $\hat y_i=\arg\max_c
p_{i,c}^{\mathrm{out}}$ and confidence is $c_i=\max_c p_{i,c}^{\mathrm{out}}$.
The seven-class confusion matrix is pooled over the points of the
region and sequence before metrics are computed. For class $c$,

$$
\mathrm{IoU}_c=\frac{TP_c}{TP_c+FP_c+FN_c},
\qquad
\mathrm{mIoU}=\frac{1}{|\mathcal C^*|}\sum_{c\in\mathcal C^*}\mathrm{IoU}_c,
$$

where $\mathcal C^*$ contains classes with nonzero union.
Accuracy is the number of correct predictions divided by the number
of valid points. Top-label Expected Calibration Error (ECE) with
15 uniform confidence bins is defined as

$$
\mathrm{ECE}=\sum_{b:|B_b|>0}\frac{|B_b|}{N}
\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|,
$$

where $\mathrm{acc}(B_b)$ is the correct fraction and
$\mathrm{conf}(B_b)$ is the average confidence in the bin. The last
bin includes confidence 1. Lower ECE indicates a smaller average
confidence–accuracy gap for this discretization; it alone guarantees
neither better precision nor better class-wise calibration.

With $\tau=0.60$, coverage is the fraction of points with $c_i\ge\tau$,
and pseudo-label accuracy is the correct fraction among accepted points.
If no points are accepted, the latter is undefined. A fixed-threshold
comparison does not imply equal coverage. Regions are `all` (all
valid points), `far` (beyond 25 m), `transferred` (active mask)
and, in the pose comparison, `common` (intersection of KITTI/KISS-ICP
active masks). The `transferred` mask is identical across fusion
variants for a fixed backend, but not necessarily across different
backends. Regions overlap and must not be summed.

### 6.2. Reproducibility and computational costs

Experiments run in Colab on a Tesla T4 with Python 3.10, PyTorch
1.13.1+cu117, CUDA 11.7 and MinkowskiEngine 0.5.4. The workflow
archives manifests containing input and checkpoint digests, parameters
and commits, and publishes only aggregate reports to GitHub; per-point
data and images remain on Drive. Historical results and ablations
are kept separately. The Phase C verification compares 120 sampled
count vectors with archived runs; it is not a full repeat of all
experiments or a bitwise verification of logits.

The timing benchmark uses six deterministic active pairs for each
of sequences 09/10, two repetitions after warm-up, alternating
Fixed/Geometry order and CUDA synchronization. Current/past inference,
kNN, fusion alone and total propagation are measured. The cold-pair
cost is the sum of both inference times and propagation, excluding
I/O, odometry and visualization; past inference may be reused.
KISS-ICP odometry latency is measured separately on CPU for 200
scans of sequence 09. The timings are not an end-to-end real-time
throughput measurement.

## 7. Qualitative analysis and limitations

For each of sequences 09 and 10, two active frames are selected:
the maximum and minimum net count of additional correct Geometry
predictions relative to Fixed on the same valid transferred points.
This explicitly shows favourable and unfavourable cases but is
neither random nor representative sampling. The panels show ground
truth, Source, Fixed, Geometry and maps of corrections/harm relative
to Source and Fixed (top-down view, limits ±60 m). The metrics use
the entire valid evaluated mask, not just the visible window.

The [qualitative review of the four PNGs](qualitative_review.md)
confirms the published net counts and identifies localized changes,
including at semantic-region boundaries. In frame 10/176 Geometry
improves Fixed but worsens Source; the comparison has the opposite
sign for frames 09/174 and 10/060. Top-down projections cannot
attribute errors with certainty to a specific geometric or dynamic
mechanism. The main limitations are partial sequence coverage,
unverified historical checkpoint training split, residual correspondence
errors, KITTI-anchored pairing, and lack of uncertainty intervals or
statistical significance tests for the aggregate metrics. The method is
a simple proposal for prediction calibration and propagation,
not a demonstration of universal superiority.

## References and implementation

- [Verified BibTeX bibliography](../provenance/references.bib): KITTI,
  SemanticKITTI, GIPSO, MinkowskiEngine, KISS-ICP, SuMa, calibration,
  test-time augmentation. The original GCRA manuscript still requires
  exact bibliographic identification via PDF/DOI.
- [Configuration](../../configs/adaptation/temporal_tta_synth4d2kitti.yaml),
  [temporal selection and poses](../../utils/datasets/kitti_paired.py),
  [historical TTA wrapper](../../legacy/tta_wrapper.py), [current identity-only inference](../../utils/single_view.py),
  [final fusion variants](../../scripts/fusion08.py), [kNN](../../utils/confidence_transfer.py),
  [metrics](../../scripts/metrics08.py), [benchmark script](../../scripts/gpu08.py).
- [Consolidated results](../README.md), [Phase C](../phase_c/results/README.md).
