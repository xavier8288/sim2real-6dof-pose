# Project Proposal
# Bridging the Sim-to-Real Gap in RGB-D 6DoF Pose Estimation

## Topic Summary
Industrial robotic manipulation relies heavily on accurate 6DoF (degree of freedom) object pose estimation. However, training robust machine learning models for this task faces a critical bottleneck: the extreme scarcity and high annotation cost of real-world physical data with precise 6DoF ground truth. To overcome this, "Sim-to_Real" transfer utilizing synthetic data has become prevalent. Yet, deep learning models often suffer severe performance degradation during real-world deployment due to out-of-distribution (OOD) generalization failures caused by optical differences (domain shift) and sensor noise, and different constraints between sim and real manufacture setup.

This project aims to investigate the machine learning mechanisms behind this degradation/gap. This study will take a pre-trained RGB-D baseline model and conduct a rigorous ablation study. The focus will be on how specific ML constrains - namely, loss function selection and optimization, simulated depth noise injection, and fine-tuning regularization - affect the model's robustness and predictive variance when deployed in a highly constrained "few-shot" real-world industrial scenario.

## Research Questions
- **RQ1 (Loss Optimization)** How different loss formulations (e.g., standard MSE vs. Geometry/Symmetry-aware loss functions) impact the model's robustness against out-of-distribution structural occlusions and sensor noise during Sim-to-Real transfer?
- **RQ2 (Domain Generalization under Constraints)** Under extreme data scarcity (e.g., leveraging 0 to 50 real annotated frames), how does regularizing the fine-tuning process (such as layer freezing of pre-trained backbones vs. full-parameter fine-tuning) affect the models generalization capabilities on physical industrial targets?
- **RQ3 (Distribution Shift & Confidence)** When specific physical sensor artifacts (e.g., simulated "black holes" or fly pixels typical in structured-light depth cameras) are systematically injected into the synthetic training distribution, how does it alter the predictive confidence and precision-recall trade-offs on the clean real-world test set?

## Data, Models and Approaches
- **Data Strategy:**
    - Synthetic Source (Training): I will utilize a programmatic rendering pipeline (e.g., BlenderProc2) to generate synthetic RGB-D datasets of standard texture-less industrial parts (derived from the T-LESS or BOP challenge CAD models). Domain Randomization will be applied to lighting, textures, and backgrounds.
    - Real Source (Validation/Test): To ensure scientifically rigorous evaluation without the immense engineering overhead of physical 6DoF annotation, I will use a severely restricted subset of a public industrial dataset (e.g., the ITODD dataset from the BOP Benchmark). A tiny fraction will simulate the "Few-Shot" real-world data, while the rest serves strictly as a test set.
- **Model Selection:**
    - I will adopt a pre-trained State-of-the-Art dense prediction architecture designed for single-frame RGB-D input, such as GDR-Net (Geometry-Guided Direct Regression Network) or PVN3D.
- **Methodology:**
    - Baseline Evaluation: Assess the zero-shot performance of the pre-trained weights directly on the real-world test set.
    - Controlled Fine-Tuning: Fine-tune the model using our generated synthetic RGB-D data, treating the injection of mathematical noise (Gaussian, dropout patches on depth maps) as controlled variables.
    - Ablation Studies: Systematically swap loss functions and adjust penalty terms (L1/L2 regularization) during training.
    - Quantitative Assessment: Evaluate the outputs using standard BOP metrics (Average Recall of Visible Surface Discrepancy (VSD), Maximum Symmetry-Aware Surface Distance (MSSD)) and plot ROC/PR curves to analyze prediction thresholds.

## Questions for the Instruction Team
- **Q1** Regarding the scope of the final paper, is conducting a comprehensive ablation study on loss functions and data distribution shifts using an existing SOTA architecture sufficient to meet the ML course criteria, or is proposing a fundamentally novel architectural modification strictly required?
- **Q2** Given the extreme engineering difficulty of acquiring precise millimeter-level 6DoF ground truth in a physical lab setup, is it fully acceptable to use a highly constrained, isolated subset of an existing public benchmark (like BOP-ITODD) to serve as our "real-world" test and few-shot fine-tuning environment?
- **Q3** Beyond standard classification/regression metrics (Precision, Recall, AUC), are there specific statistical significance tests (e.g., evaluating the KL divergence of the feature space) that you highly recommend me include to mathematically prove the distribution shift between our simulated and real data?


## Feedback
- Based on the details in your proposal, an ablation study is fine for the purposes of this project. The main goal is to create or fine-tune a model, and provide an analysis related to the model and its performance. Novel modifications are not required.
- This is fine. You can discuss the details of this constrained subset in your paper and how it may be a limitation.
- For the class, the standard classification/regression metrics are enough, but if you encounter other metrics that you would like to include while reading through related papers, then feel free to include those as well.