# UniSCP annotation, benchmark generation and evaluation

Code release accompanying *FusionXDrive*, addressing the review request to
"release benchmark-generation and evaluation code to make the work reproducible".

Five command-line tools, one hard dependency (NumPy), deterministic by construction:

| Tool | Entry point | Paper | Purpose |
| --- | --- | --- | --- |
| Dataset adapter | `python -m uniscp.annotate.adapters` | §4 | Convert source datasets into annotation inputs |
| Annotation pipeline | `python -m uniscp.annotate.pipeline` | §4.1 | Hybrid teacher-VLM / geometry / grounding / trajectory annotation |
| Correction audit | `python -m uniscp.annotate.review` | §4.3 | Review sampling and inter-annotator agreement |
| Benchmark generator | `python -m uniscp.build` | §4.2 | Unify the three sources into the UniSCP caption-to-plan benchmark |
| Evaluator | `python -m uniscp.eval.cli` | §5.2 | Captioning, planning and joint metrics |

The chain is `source dataset → adapt → annotate → build → evaluate`.

## Install

```bash
pip install -e .            # runtime (numpy)
pip install -e ".[test]"    # + pytest
```

## Quick start

```bash
python scripts/make_annotation_demo.py --out examples/annotation_demo   # adapt -> annotate -> build -> evaluate
python scripts/make_demo.py --out examples/demo                         # build -> evaluate
python -m pytest -q                                                     # 162 tests
```

Both demos synthesize their inputs and can be run as-is.

## 1. Dataset preparation

```bash
python -m uniscp.annotate.adapters --root /data/TJU4D --subset city --out /data/source
```

The adapter consumes the UniSCP-style seven-folder tree shared by TJ4DRadSet,
MSC-RAD4R and NTU4DRadLM:

```
<sequence>/1_IMAGE/1_IMAGE/{LEFT,timestamp_image_left.txt}
<sequence>/2_LIDAR/2_LIDAR/{PCD,timestamp_lidar.txt}
<sequence>/3_RADAR/3_RADAR/{PCD,timestamp_radar.txt}
<sequence>/4_NAVIGATION/4_NAVIGATION/GPS_IMU.txt
<sequence>/6_CAPTION/000000.json
<sequence>/7_PLANNING/{GNSS,WAYPOINTS}
```

It aligns LiDAR, camera and GPS/IMU streams by timestamp, converts `GPS_IMU`
(`yaw`, `lat`, `lon`) into ego poses, and normalizes the per-frame caption schema
(`illumination: daytime → day`, `traffic_light.present: no → absent`,
`participants.objects[] → key_participants.primary`,
`driving_advice.action: keep → go straight`,
`lane_keeping.deviation: slight_right → right_deviation`,
`explanation.reason → explanation`). Output is the `source` tree used in §2 plus
`adapter_manifest.json`.

## 2. Annotation pipeline (§4.1)

```bash
python -m uniscp.annotate.pipeline \
  --source /data/uniscp_source \
  --out    /data/uniscp_raw \
  --teacher http --teacher-model Qwen/Qwen2.5-VL-72B-Instruct \
  --teacher-endpoint http://localhost:8000 \
  --detector groundingdino --detector-config GroundingDINO_SwinT_OGC.py \
  --detector-checkpoint groundingdino_swint_ogc.pth --sam-checkpoint sam_vit_h.pth
```

The teacher VLM is applied to *aligned multimodal observations* of a single
timestamp: the front camera image plus bird's-eye-view renderings of the LiDAR and
4D radar returns (`bev.py`, 40 m x 40 m, ego at the bottom centre). A view is omitted
from the request when that sensor has no return for the frame.

`--teacher` and `--detector` default to the paper configuration (`http` with
`Qwen/Qwen2.5-VL-72B-Instruct`, and `groundingdino`). Running without
`--teacher-endpoint` or without the detector checkpoints fails with an actionable
message instead of silently producing labels from a different setup; `--teacher stub`
and `--detector stub` are deterministic in-process stand-ins used only by the tests.

### Driving-advice bootstrap (two passes)

`driving_advice` is supervised from the future ego trajectory, mapped through the
K-Means action vocabulary (Section 4.1). The vocabulary has to be fitted before it can
be used, so the released labels need two passes:

```bash
# pass 1 — waypoints only, geometric bootstrap actions (no "slow down" yet)
python -m uniscp.annotate.pipeline --source ... --out /data/raw_pass1 --teacher-endpoint ...
python -m uniscp.build --raw-root /data/raw_pass1 --out-dir /data/out_pass1

# fit the 8 K-Means anchors on the training split only
python -m uniscp.annotate.actions --train-jsonl /data/out_pass1/uniscp-1.0.0.jsonl --out /data/actions.json --k 8

# pass 2 — released labels
python -m uniscp.annotate.pipeline --source ... --out /data/raw --teacher-endpoint ... --actions /data/actions.json
python -m uniscp.build --raw-root /data/raw --out-dir /data/out
```

A pass without `--actions` prints a warning: the bootstrap uses exactly the same
geometric rule as `anchors.classify_anchor`, but cannot assign `slow down`, which is
defined relative to the median progress of the fitted anchor set.

### Source layout

```
<source>/city/city_seq_00.json          # + optional data/ with .npy/.bin/.pcd, images, calib.json
<source>/rural/rural_seq_00.json
<source>/campus/campus_seq_00.json
```

```json
{
  "subset": "city",
  "sequence": "city_seq_00",
  "route": "r0",
  "session": "s0",
  "frames": [
    {
      "frame_idx": 0,
      "timestamp": 1715481600.0,
      "pose": {"x": 0.0, "y": 0.0, "heading": 0.0},
      "files": {"lidar": "data/000000.npy", "calib": "data/calib.json", "image": "data/000000.jpg"},
      "annotations": {"boxes3d": [{"center": [10, 0, 1], "size": [4, 2, 2], "yaw": 0.0, "label": "car"}]}
    }
  ]
}
```

`annotations` is optional: when the source dataset ships calibrated 3D boxes
and lane geometry, they become the highest-priority evidence; otherwise the
pipeline builds evidence itself. Point clouds accept `.npy`, `.bin` (float32
N×4), ascii or binary `.pcd`; calibration is a JSON with `K` and `T_cam_ego`.

### How each field is annotated

| Field | Priority | Implementation |
| --- | --- | --- |
| weather / illumination | dataset → teacher VLM → config default | `teacher.py` (Qwen2.5-VL-72B via OpenAI-compatible endpoint, temperature 0, JSON-only prompt) |
| traffic light | dataset → teacher → `absent` | same |
| traffic sign | dataset → teacher → GroundingDINO(+SAM) → `none` | `grounding.py`, back-projected through calibration |
| key participants | dataset boxes → grounding → LiDAR clustering | `lidar.py` voxel union-find + size classifier; nearest in-path participant |
| hazard region | dataset boxes → grounding → LiDAR clustering | obstacle layout + free-space interruption, 15 classes + `none` |
| forward drivability | LiDAR free-space corridor | clearance/occupancy/free width thresholds |
| lane keeping | lane geometry → ego-lane offset | least-squares fit on left/right lane boundaries |
| driving advice | future ego trajectory | K-means anchor model fitted on the **training split only** (`actions.py`), nearest-anchor action |
| brief explanation | dataset → teacher → template | template derived from action, hazard, drivability |

Every frame stores `annotation.provenance` (which source produced each field),
`annotation.disagreements` (teacher / trajectory / dataset conflicts) and
`annotation.boxes_source`. The run writes `annotation_manifest.json` with prompt
hash, config, per-field source counts, error list and sha256 per output file.

`--teacher stub` and `--detector stub` are deterministic in-process stand-ins used
by the demos and the test suite. Production annotation uses the OpenAI-compatible
endpoint and the GroundingDINO/SAM checkpoints above.

### Correction audit (§4.3)

```bash
python -m uniscp.annotate.review --root /data/uniscp_raw --out review.csv --n 1200
python -m uniscp.annotate.review --agreement-auto auto.json --agreement-reviewed reviewed.json --report audit.json
```

The sampler is stratified by subset × illumination with fog/snow/night
oversampled. The report scores the same eight closed-set fields as Table S1 —
weather and illumination are audited jointly as one `weather / illumination` field —
and gives per-field Cohen's κ and the correction rate over 8 x 1200 = 9600 labels.

## 3. Benchmark generation (§4.2)

```bash
python -m uniscp.build \
  --raw-root /data/uniscp_raw \
  --out-dir  release/uniscp-1.0.0 \
  --vocab    configs/vocab_default.json \
  --version  1.0.0 --seed 0 --k-anchors 8
```

1. **Waypoints** — future ego poses projected into the current ego frame and
   resampled at `t = 0.5 … 4.0 s` (8 points, 4 s horizon, Eq. 20). Frames without
   full horizon coverage are dropped and counted.
2. **Splits** — sequence-level union-find over shared `route` / `session`, then a
   seeded frame-proportional allocation. Defaults are the Table 1 proportions
   (57.9 / 20.0 / 22.1 %). The build writes `splits-<version>.json`
   (sequence → split), and `--split-file` reuses that mapping instead of
   re-deriving it, so a fresh checkout reproduces the published partitions.
3. **Anchors** — deterministic K-means++ (8 anchors, training split only) over
   flattened 8×2 trajectories; each anchor mapped to the action vocabulary.
4. **Audit sample** — stratified review set (1200 frames) with fog/snow/night
   oversampled to at least 100 frames each.
5. **Release artifacts** — sorted JSONL, `manifest-<version>.json` (sha256 per
   file, seed, ratios, k, vocab hash), `splits-<version>.json`,
   `stats-<version>.json` (Table 1 counts, split×subset matrix), class
   distributions, anchors, review ids.
6. **Validation** — schema check, duplicate ids and split leakage abort the build.

Same raw root + seed + version produce byte-identical JSONL.

### Data distribution

The benchmark itself — annotations, splits, statistics, manifest, vocabulary,
schema, anchors, class distributions and all sensor media — is distributed as a
single archive `uniscp-1.0.0.tar.gz` (123.1 GiB); the download link, extraction
code and SHA-256 are listed in the repository root README (`## Dataset`). This
repository ships the generation and evaluation code only.

```bash
sha256sum uniscp-1.0.0.tar.gz
tar -xzf uniscp-1.0.0.tar.gz
python uniscp-1.0.0/examples/load_records.py uniscp-1.0.0/benchmark/uniscp-1.0.0.jsonl.gz
```

## 4. Evaluation (§5.2)

```bash
python -m uniscp.eval.cli \
  --gt   release/uniscp-1.0.0/uniscp-1.0.0.jsonl \
  --pred predictions.jsonl \
  --out  report.json --tau 0.70
```

Prediction record (JSONL or JSON list):

```json
{"sample_id": "city/city_seq_00/000000",
 "caption": {"weather": {"condition": "sunny", "illumination": "day"}, "...": "..."},
 "waypoints": [[1.4, 0.1], "... 8 rows ..."]}
```

Multi-modal planners may send `"trajectories": [[[...8 rows...]], ...]`;
`minADE` is reported over modes and the best mode is used for the rest.

*Captioning* — corpus BLEU-1/2/3/4 (floor smoothing 0.1, brevity penalty),
METEOR (α=0.9, β=3, γ=0.5), ROUGE-L (β=1.2), CIDEr-D (n=1…4, σ=6, 10× scale),
Field Accuracy (macro over the eight closed-set fields; weather × illumination is
the single joint `condition` field with 20 classes), optional BERTScore.

*Planning* — ADE, FDE, weighted ADE, L2 @1/2/3 s, minADE, comfort `C` (fraction
of waypoints within |lateral accel| ≤ 4 m/s², |longitudinal jerk| ≤ 5 m/s³,
curvature ≤ 0.3 m⁻¹).

*Joint* — `ADE@τ` and Pearson `r` between ROUGE-L and ADE.

## 5. Tests

```bash
python -m pytest -q      # 162 tests
```

Annotation and adapters (79 tests): coordinate geometry and projection, voxel clustering and
size classification, free-space/lane-offset/drivability/hazard rules, teacher
prompt and response parsing plus retry path, GroundingDINO back-projection and
deduplication, fusion priority and disagreement logging, trajectory action model,
end-to-end annotation (byte-level determinism, manifest hashes, teacher-failure
handling), dataset adapter alignment and legacy-label normalization, and feeding
the adapted and annotated output straight into the benchmark builder.

Benchmark and evaluation (78 tests): waypoint resampling, grouped splits and
leakage detection, K-means determinism and action mapping, κ and correction rate,
generation determinism, every metric against hand-computed values, CLI contracts.

## Notes

* Comfort uses the Supplementary S2 thresholds — |lateral accel| ≤ 4.89 m/s²,
  |longitudinal jerk| ≤ 4.13 m/s³, curvature ≤ 0.20 m⁻¹ — and differentiates a
  10 Hz cubic-spline resampling of the 8 waypoints (pure NumPy, no SciPy).
  `--lateral-accel`, `--jerk`, `--curvature` and `planning.DEFAULT_THRESHOLDS`
  override them.
* τ for `ADE@τ` defaults to 0.70 (`--tau`), matching Eq. 22.
* `configs/vocab_default.json` holds the canonical vocabulary matching the
  published class counts (5/4/5/14/6/16/5/4/5, absence encoded as `none`).
* CIDEr is reported on the standard 0–10 scale (identical caption ≈ 10).
* Teacher and grounding models run behind the interfaces in `teacher.py` and
  `grounding.py`; prompts, parsing, evidence fusion and thresholds are fixed in
  code so the benchmark is reproducible with the same models.
