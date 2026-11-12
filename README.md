# Bridging the Sim-to-Real Gap in RGB-D 6DoF Pose Estimation

CSML (Fall 2026) final project. An ablation study of how loss formulation, few-shot fine-tuning regularization, and simulated depth-sensor artifacts affect sim-to-real transfer for RGB-D 6DoF object pose estimation on the BOP T-LESS dataset.

## Research questions
- **RQ1 (Loss):** MSE-quaternion vs. geodesic vs. point-matching vs. symmetry-aware losses under occlusion and sensor noise.
- **RQ2 (Few-shot regularization):** layer freezing vs. full fine-tuning with 0–50 real annotated frames.
- **RQ3 (Depth artifacts and confidence):** effect of injecting structured-light artifacts (black holes, flying pixels) into synthetic depth on predictive confidence and precision-recall trade-offs.

## Layout
- `PLAN.md`: project plan and timeline
- `yw28662_proposal.md`: original proposal and instructor feedback
- `Requirement/`: assignment requirements and rubric
- `code/`: data loaders, models, losses, metrics, training, analysis (to be added)
- `paper/`: paper draft in Markdown (to be added)

Datasets, checkpoints, and reference PDFs are not tracked.
