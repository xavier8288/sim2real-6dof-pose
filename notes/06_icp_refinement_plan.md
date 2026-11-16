# Additional Study (Plan, Awaiting Agreement): Iterative Point-Cloud Refinement (ICP) of Predicted Poses

**Status:** proposal only, nothing executed (2026-11-15).

## Question
Does **iterative point-cloud matching** improve pose accuracy, and if so where?
- The method: transform the model points by the current pose estimate, match them to the observed depth points, re-estimate the pose, apply it, and repeat.
- What we want to know:
  - How does the gain depend on the number of iterations?
  - Does it depend on the domain (clean synthetic vs real depth)?
  - Does it depend on the source model (clean vs depth-noise-trained) and on symmetry or occlusion?
  - Can the residual of the final matching serve as a better failure detector than the network's confidence?

## Why the answer is not obvious (hypotheses)
- **H1, basin of attraction:** ICP is a local method, a coordinate descent on a non-convex objective.
  - It should fix *small* errors but not large ones. Combined source on real data: median rotation error 13.8°, 53% of instances below 15°, about 25% above 90°.
  - Prediction: the gain concentrates in instances with initial rotation error below about 20–30°. The more-than-90° symmetry-ambiguity failures (RQ1) stay unchanged.
- **H2, translation first:** depth fixes the camera-axis position strongly.
  - Prediction: translation error and MSSD improve more than rotation and MSPD.
  - The gain saturates after a few iterations, so the AR-vs-iterations curve is concave.
- **H3, the domain decides:** real Primesense depth has holes, flying pixels and quantisation, and test scenes are cluttered.
  - Prediction: refinement helps on held-out synthetic data at least as much as on real data, so it may *not* close the sim-to-real gap.
  - Without segmentation, clutter points can pull the pose away, so more iterations can *hurt* on real data.
- **H4, a better failure detector:** the post-ICP inlier fraction and RMSE measure geometric consistency between model and observation.
  - Prediction: they detect failures with higher AUROC than the learned confidence, but only for instances inside the basin.

## Method
- **Input per instance:**
  - The predicted pose (R̂, t̂) from a trained run.
  - The crop's depth back-projected to 3D, using the crop box and K to recover original-image pixel coordinates. That's about 16k points at 128 × 128. The study could switch to full-resolution depth if the crop resolution limits accuracy.
- **Scene-point selection (no ground truth at test time):**
  - Keep points within a depth window around t̂_z ± one object diameter.
  - Then use *trimmed* correspondences: only pairs closer than a threshold τ_k are used. τ_k shrinks with the iteration count, from 0.2d to 0.05d.
- **Oracle variant (ablation, upper bound):** the scene points are restricted to the GT visible mask. Clearly labelled as oracle; it separates "matching" errors from "segmentation" errors.
- **Model points:**
  - Points on the CAD model surface (posebench `ObjectBank`), restricted to points *visible* under the current pose. Visibility is approximated by normals facing the camera; z-buffer hidden-point removal is an alternative.
  - The visible set is recomputed every iteration.
- **One iteration:**
  - Find the nearest neighbours from scene points to the transformed visible model points, and discard pairs farther apart than τ_k.
  - Compute the closed-form rigid transform with Kabsch/Umeyama (SVD), apply it, and repeat.
  - Point-to-plane, using normals from depth gradients, is an optional second variant.
- **Iteration counts reported:** 0 (network only), 1, 2, 3, 5, 10, 20, so the curve directly answers "does iterating help?".
- **Symmetric objects:** ICP is symmetry-agnostic. MSSD and MSPD are already symmetry-aware, so no special handling is needed.
- **Implementation:**
  - New `posebench/refine/icp.py`, batched in torch on the GPU (cdist nearest neighbours; about 2k model points vs a few thousand scene points per instance is cheap).
  - No new dependencies (Open3D is not needed).
  - Unit tests: recover a known synthetic perturbation; GT pose is a fixed point.

## Runs refined (no retraining)

| Source of the initial pose | Why |
|---|---|
| clean pm_sym, seeds 0–2 | baseline |
| combined, seeds 0–2 | best synthetic-only model (RQ3); is ICP additive to sensor-noise training? |
| combined + l2sp, K = 50, seeds 0–2 | best overall (RQ2) |
| GDRNPP PBR-only and PBR + real (if the time-box succeeds) | RGB-only initialisation with a weak depth estimate; expected to gain the most from depth |

- Each is evaluated on the real test set (2,209 instances) and held-out synthetic data (2,100). Expected compute is minutes.

## Outcomes and statistics (same protocol as RQ1–RQ3)
- **Accuracy:**
  - AR, AR_MSSD and AR_MSPD vs the number of iterations.
  - Median rotation and translation error.
  - Fraction of instances improved, worsened or unchanged.
- **Breakdowns:** by initial rotation-error bin (H1), symmetry class, visibility bin, and domain (H3).
- **Tests:**
  - Paired per-instance comparisons (Wilcoxon on image means, Holm-corrected), refined vs unrefined, at each iteration count.
  - Sim-to-real gap before and after refinement, with bootstrap CIs.
  - Seed consistency (3/3).
- **Failure detection (H4):** AUROC and AUPRC of the ICP inlier fraction or RMSE vs the network's confidence, and of a simple combination, with a paired bootstrap.
- **Cost:** ms per instance at each iteration count, for the deployment discussion.

## Expected paper placement
A short Section 5.x "Geometric refinement". It connects to the probabilistic framing: ICP is maximum-likelihood alignment under an isotropic Gaussian noise model (an EM view [Citation Needed]). The real sensor's heavy-tailed noise (holes, flying pixels) violates that model, which motivates trimming.

## Open choices for agreement
1. Point-to-point only, or also point-to-plane?
2. Include the oracle-mask upper bound?
3. Crop depth (128 × 128, cheap) or full-resolution depth?
