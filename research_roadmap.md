# Research Roadmap — Pose-Guided Memory Control for SAM3-DMS (Crowded Human Video)

Implement a **SAM3-first** pipeline for dense human videos (e.g., marathon runners, sagittal view). Run **Promptable Concept Segmentation (PCS)** in video with a frozen concept prompt (start with `"person"`). Integrate **pose estimation per tracked instance** and use pose-derived reliability signals to control **per-object memory updates** (SAM3-DMS) and optional correction triggers.

---

## 0) References

- SAM 3 (PCS for images/videos; detector + memory-based tracker): https://arxiv.org/abs/2511.16719  
- SAM3 code + examples (video predictor notebook): https://github.com/facebookresearch/sam3  
- SAM3-DMS (training-free decoupled per-object memory selection): https://arxiv.org/abs/2601.09699  
- SAM3-DMS code: https://github.com/FudanCVL/SAM3-DMS  
- ProbPose (presence/visibility + probabilistic keypoint localization): https://arxiv.org/abs/2412.02254  
- ProbPose code (MMPose-based): https://github.com/MiraPurkrabek/ProbPose_code  

- EfficientSAM3 (progressive distillation of SAM3 for efficient PCS/video): https://arxiv.org/abs/2511.15833  
- EfficientSAM3 code + weights/releases: https://github.com/SimonZeng7108/efficientsam3  

---

## 1) Define the target problem and outputs

### 1.1 Target scenario
- Dense multi-person video with frequent occlusion (crowds).
- Viewpoint: sagittal (side view) is a primary use case.
- Objective: stable **instance IDs + masks** and stable **pose trajectories** per ID.

### 1.2 Required outputs (per frame)
For each `frame_idx`:
- `obj_id`: integer
- `mask`: binary mask (store as RLE or compressed)
- `bbox_xyxy`: tight bbox derived from mask
- `scores`: detector/tracker scores if available
- `pose`: keypoints in full-frame coordinates (Jx2)
- `pose_presence`: J floats in [0,1]
- `pose_visibility`: J floats in [0,1]
- `pose_signals`: reliability scalars used for gating (defined below)

---

## 2) Repository layout

Create a layout that separates (a) SAM3/SAM3-DMS wrappers, (b) pose wrapper, (c) fusion/control logic, and (d) evaluation.

.
├─ docs/
│  ├─ datasets.md
│  ├─ evaluation.md
│  ├─ baselines.md
│  └─ reproducibility.md
├─ src/
│  ├─ sam3_wrapper/
│  ├─ sam3_dms_wrapper/
│  ├─ pose_wrapper/
│  ├─ control/
│  ├─ metrics/
│  └─ utils/
├─ scripts/
│  ├─ run_sam3.py
│  ├─ run_sam3_dms.py
│  ├─ run_pose_guided_dms.py
│  ├─ export_results.py
│  ├─ visualize_video.py
│  └─ profile_runtime.py
├─ configs/
│  ├─ sam3.yaml
│  ├─ sam3_dms.yaml
│  └─ pose_guided_dms.yaml
└─ research_roadmap.md

Add `data/` to `.gitignore` (videos, extracted frames, annotations).

---

## 3) Environment and checkpoint access

### 3.1 Install SAM3
Follow upstream installation requirements and pin versions in `docs/reproducibility.md`. Confirm:
- Python version meets upstream requirements
- CUDA and PyTorch versions match the upstream recommended configuration
- checkpoint access is granted and authentication works

Use the official video predictor notebook in the SAM3 repo as the reference implementation path.

### 3.2 Install SAM3-DMS
Install SAM3-DMS in a separate environment or the same environment if dependency constraints allow. Confirm it runs with the same SAM3 checkpoints and video inputs.

### 3.3 Install ProbPose
Install ProbPose_code (MMPose-based). Confirm single-image inference works on a person crop. Pin the exact commit hashes for all upstream repos.

---

## 4) Baseline A — SAM3 video PCS with frozen text prompt

### 4.1 Execute
- Freeze the concept prompt: start with `"person"`.
- Run video inference using SAM3’s video predictor workflow (session + propagation).
- Store `obj_id` → `mask` per frame.

### 4.2 Save outputs
Implement a single output schema shared by all methods:
- JSONL metadata + RLE masks (recommended for size)
- or per-video `.npz` for arrays and compressed masks

### 4.3 Acceptance criteria
- Produce stable per-frame outputs: `{frame_idx, obj_id, mask, bbox_xyxy, scores}`
- Produce deterministic results given a fixed seed and fixed dependencies (document any nondeterministic ops)

---

## 5) Baseline B — SAM3-DMS with the same frozen prompt

### 5.1 Execute
- Run SAM3-DMS on the exact same inputs and prompt configuration as Baseline A.
- Store outputs in the exact same schema.

### 5.2 Acceptance criteria
- Confirm the pipeline executes end-to-end and produces per-object tracks/masks.
- Confirm memory selection runs per object (decoupled), per the method description.

---

## 6) Pose-in-the-loop v1 — per-ID pose inference inside the SAM3 loop

### 6.1 Implement the pose wrapper
Expose a single API:
- `predict_pose(frame_rgb, mask_or_bbox) -> (kpts_xy, presence, visibility, aux)`

Use ProbPose as the first implementation because it outputs:
- spatial keypoint likelihood (probability map / heatmap variant)
- keypoint **presence** (inside/outside activation window)
- keypoint **visibility**

### 6.2 Run pose per object ID
For each `(frame_idx, obj_id)`:
1) Derive `bbox_xyxy` from the mask and add a fixed margin.
2) Crop and resize to the pose model input size.
3) Run ProbPose top-down.
4) Reproject keypoints back to full-frame coordinates.
5) Store `kpts_xy`, `presence`, `visibility` in the shared output schema.

### 6.3 Acceptance criteria
- Produce per-ID pose trajectories: `(T, J, 2)` plus `(T, J)` for presence and visibility.
- Verify that presence and visibility decrease under occlusion/out-of-crop conditions.

---

## 7) Define pose-derived reliability signals (per object, per frame)

Implement signals as pure functions over stored outputs. Start with three signals and keep them configurable.

### 7.1 Signal A — Pose quality
Compute a scalar reliability score from keypoint presence and visibility.
- Select a joint set for gait (e.g., hip/knee/ankle).
- Compute:
  - `pose_quality = mean_j (presence[j] * visibility[j])` over the selected joints

### 7.2 Signal B — Pose↔mask consistency
Measure whether the predicted keypoints agree with the instance mask.
- Mark keypoints as “valid” if `presence[j]` exceeds a threshold.
- Compute the fraction of valid keypoints inside the mask (or inside bbox with margin).
- Use this signal to detect drift (mask attaches to a neighbor; keypoints move outside).

### 7.3 Signal C — Temporal pose jump
Measure temporal discontinuity.
- Use robust joints (torso/hip) and ignore joints with low presence.
- Compute frame-to-frame displacement; normalize by bbox scale.
- Use this signal to detect identity swaps and tracking instability.

### 7.4 Acceptance criteria
- Plot signals over time for multiple tracks.
- Confirm signal drops/spikes align with visible failures (occlusion, drift, ID swap).

---

## 8) Main method — Pose-Guided DMS (memory update gating)

Extend SAM3-DMS by adding pose-based gating conditions to per-object memory updates.

### 8.1 Define the memory update gate
Apply a conjunctive gate (AND) as the first policy:
- Update memory for object `id` at frame `t` iff:
  - `dms_conf(id,t) > tau_dms`
  - `pose_quality(id,t) > tau_pose`
  - `mask_pose_consistency(id,t) > tau_cons`

Expose all thresholds in `configs/pose_guided_dms.yaml`.

### 8.2 Implement a hold-out policy (optional)
Prevent error amplification by pausing memory updates after repeated gate failures:
- If an object fails the gate for `N_fail` consecutive frames:
  - disable memory updates for `N_hold` frames for that object
  - keep producing masks/IDs using propagation and matching

Keep this policy off by default; enable via config for ablations.

### 8.3 Acceptance criteria
- Produce outputs with the same schema as baselines.
- Show fewer drift cases and fewer duplicates in dense scenes (qualitative inspection).
- Profile runtime overhead from pose inference and log FPS/VRAM.

---

## 9) Evaluation plan

### 9.1 Multi-target video segmentation / tracking metrics
Follow the evaluation protocol used by SAM3/SAM3-DMS when possible. Report the same PCS/PVS metrics used in those works to keep comparisons aligned.

### 9.2 Human pose tracking metrics
Evaluate pose+ID stability on a standard multi-person pose tracking dataset (e.g., PoseTrack21). Report:
- pose accuracy (OKS-based AP where applicable)
- identity stability metrics (ID switches / fragmentation, depending on toolkit)

### 9.3 Sagittal marathon metrics (gait-focused)
Define and report domain-specific stability metrics computed from per-ID pose trajectories:
- joint trajectory jitter (frame-to-frame velocity/acceleration magnitude) for hip/knee/ankle
- dropout rate for joints (fraction of frames with low presence)
- stride/angle stability if a gait cycle estimator is available

Document all dataset splits and annotation protocols in `docs/datasets.md`.

---

## 10) Ablations (minimum set)

Run all methods with the same input videos and the same frozen prompt.

1) SAM3 (`"person"`)
2) SAM3-DMS (`"person"`)
3) SAM3-DMS + Pose gate (Signal A only)
4) + Consistency (Signals A+B)
5) + Temporal jump (Signals A+B+C)
6) + Hold-out policy (optional)

Report:
- metrics (PCS/PVS + pose tracking)
- runtime (FPS, VRAM)
- qualitative failure modes (drift, duplicates, ID swaps)

---

## 11) Reproducibility and logging

### 11.1 Pin everything
Record and pin:
- upstream repo commit hashes
- checkpoint identifiers
- dependency versions (Python, PyTorch, CUDA, MMCV/MMPose where applicable)

### 11.2 Standardize outputs
Write an exporter:
- `export_results.py` converts raw outputs into a standardized interchange format (JSONL + RLE, or COCO-style where applicable).

### 11.3 Log experiments
Store:
- configs used
- command line
- git commit hash
- random seed
- runtime profiling outputs

---

## 12) Licensing and redistribution

- Do not redistribute SAM3 checkpoints; follow upstream access and usage instructions.
- Treat upstream licenses as binding; document license constraints in `docs/reproducibility.md`.
- ProbPose_code is GPL-3.0; avoid copying GPL code into a differently licensed project unless compatible.

---

## 13) Efficiency track — research EfficientSAM3 (SAM3 compression)

Evaluate and integrate EfficientSAM3 as an efficiency baseline and as an acceleration path for long videos and larger numbers of tracked instances.

EfficientSAM3 distills SAM3 into lightweight students via a three-stage curriculum:
- Stage 1: distilled image/text encoders
- Stage 2: distilled temporal memory module (Perceiver-based compression)
- Stage 3: end-to-end fine-tuning for PCS/video tracking

### 13.1 Track upstream release status and compatibility
- Use EfficientSAM3’s model zoo and release notes to determine which components are available as checkpoints (Stage 1 and any fine-tuned variants; Stage 2/3 may be listed as planned).
- Record in `docs/reproducibility.md`:
  - EfficientSAM3 version/tag or commit hash
  - Exact checkpoint identifiers used (image encoder, text encoder, full model if available)

### 13.2 Add efficiency baselines
Run the following baselines on the same videos and prompt configuration:

1) SAM3 (prompt `"person"`)
2) SAM3-DMS
3) EfficientSAM3 (available Stage 1 / Stage 1+ fine-tuned encoders where supported by the repo)
4) EfficientSAM3 + SAM3-DMS-style memory selection (if the EfficientSAM3 implementation exposes an equivalent memory update policy; otherwise treat as a separate baseline)
5) Pose-Guided DMS on top of the fastest working SAM3-family configuration (SAM3 or EfficientSAM3)

Store outputs with the same schema defined in Section 1.2.

### 13.3 Profile efficiency
Add a profiling protocol and run it for each baseline:
- FPS (end-to-end)
- VRAM peak
- per-frame latency percentiles (p50/p95)
- scaling with number of concurrent objects (plot FPS vs number of tracked IDs)

Implement `scripts/profile_runtime.py` to:
- warm up for N frames
- measure steady-state on the next M frames
- log GPU memory and timing for:
  - vision backbone
  - detector/tracker step
  - pose inference
  - postprocessing/export

### 13.4 Evaluate accuracy-efficiency trade-offs
For each baseline, report:
- segmentation/tracking metrics used by SAM3/SAM3-DMS protocol
- ID stability indicators (duplicates, merges/splits, ID switches if available)
- pose stability metrics (jitter, dropouts)
- runtime metrics from Section 13.3

### 13.5 Integrate EfficientSAM3 with pose-guided control (when feasible)
Once an EfficientSAM3 configuration runs end-to-end on video PCS:
- Apply Pose-Guided DMS gates (Section 8) unchanged.
- Compare:
  - SAM3-DMS + Pose-Guided gates
  - EfficientSAM3 + Pose-Guided gates
- Identify whether bottlenecks shift from segmentation/tracking to pose inference and adjust batching/compute placement accordingly.

### 13.6 Document deployment constraints
If targeting edge/real-time:
- test mixed precision settings supported by the EfficientSAM3 implementation
- document export paths (ONNX/CoreML) if upstream provides them
- log throughput on a constrained GPU (or CPU/edge device if available)
