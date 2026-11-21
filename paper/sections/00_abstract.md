## Abstract

Pose estimators for industrial parts are trained on synthetic renders because real 6DoF labels are expensive. Their accuracy then drops on real sensor data. Several remedies for this sim-to-real gap exist, but they are rarely compared under one protocol, so it is unclear which part of the gap each one addresses.

We decompose the gap for a lightweight two-stream RGB-D network on six T-LESS objects spanning three symmetry classes. We vary one lever at a time, train three seeds per configuration, and use image-level cluster bootstrap and Holm-corrected tests. The four levers are:
- the rotation loss;
- injection of structured-light depth artefacts into synthetic training data;
- few-shot real-data fine-tuning or recalibration;
- iterative ICP refinement at test time.

The levers act on different parts of the gap.
- **Loss.** A symmetry-aware point-matching loss raises real average recall (AR) by 0.22 over quaternion regression. The absolute gap stays at about 0.30.
- **Sensor simulation.** Simulating the sensor's depth degradation, chiefly its resolution, removes about 70% of the gap (0.30 → 0.08). It outperforms fine-tuning on 50 labelled real frames per object.
- **Confidence.** Learned confidence still ranks real poses well (AUROC 0.82–0.88), but its synthetic calibration fails. For the clean-trained model, recalibrating on five real frames per object corrects more of this error than fine-tuning on up to fifty.
- **Mechanism.** Feature-space divergence concentrates in the depth stream and tracks the gap.
- **ICP.** It improves accuracy by up to 0.05 AR but widens the gap. Combined with confidence, its fitness score improves failure detection.

The network runs in 2.7 ms per instance with ONNX Runtime. The results suggest an order of operations for practitioners: model the sensor, calibrate under deployment conditions, and refine geometrically only where the network is already close.

**Keywords:** 6DoF pose estimation, sim-to-real transfer, domain shift, RGB-D, depth sensor noise, uncertainty calibration, few-shot fine-tuning
