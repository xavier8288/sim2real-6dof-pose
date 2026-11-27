## 5. Discussion and Conclusion

### 5.1 Interpretation

The three levers act on three different parts of the gap, as the factorisation in Section 1.2 predicts.
- **The loss acts on conditional ambiguity.** It raises AR in both domains by the same amount and leaves the absolute gap unchanged (Section 4.2). Its effect is concentrated on symmetric objects, where p(R | x) is multimodal.
- **Sensor simulation acts on covariate shift.** It removes about 70% of the gap.
- **Real labels and recalibration act on what remains.**
  - For accuracy, the remainder is largely sensor-related, which is why the value of real frames shrinks once the sensor is simulated. Clutter is not the main driver: in a pilot, the clean model (seed 0) scored no better on uncluttered real frames (0.356 AR) than on the cluttered test set (0.362), although the two sets have different object mixes.
  - For confidence, the remainder is a difference in deployment conditions. Clutter changes the base rate of success, and a calibration map inherits the base rate of the data it is fitted on.

Three independent lines of evidence place the covariate shift in low-level depth statistics, specifically spatial resolution.
1. Low-resolution injection alone accounts for the whole accuracy gain of the combined model.
2. Fine-tuning works only if the earliest backbone layers may change.
3. Domain separability is high in depth features and low in RGB features, and only depth separability tracks the gap.

This is plausible from first principles. A structured-light sensor estimates depth by matching a projected pattern over a correlation window, which blurs depth discontinuities into blocks. Rendered depth contains no such structure. That simulation and real labels act largely as substitutes (Section 4.4) follows from the same view: once the network has seen degraded depth, uncluttered real frames have little left to teach.

Two results caution against single-number evaluation.
- **Accuracy and detectability are distinct objectives.** Gaussian and flying-pixel training raise AR but lower AUROC, so a deployment that relies on rejecting low-confidence poses should select models on precision at a fixed coverage, not on AR alone.
- **Feature invariance is not necessary for robustness.** A model with an almost closed gap remains linearly separable by domain. Divergence measures such as PAD therefore indicate *where* a shift lies. They should not be treated as a target to minimise, even though bounds on target error are stated in terms of such divergences (Ben-David et al., 2010).

### 5.2 Practical Recommendations

1. **Model the sensor before collecting labels.** Matching the depth resolution of the target sensor was worth more than 50 labelled real frames per object, and it costs no annotation.
2. **Spend a few labels on recalibration, collected under deployment conditions.** For the clean-trained model, recalibrating on five frames per object reduced calibration error more than fine-tuning on fifty. Recalibration frames must, however, match the clutter of deployment, because isotonic maps inherit the base rate of the data they are fitted on (Saerens et al., 2002; Lipton et al., 2018).
3. **If fine-tuning, keep the backbone trainable, regularise it towards the source and replay synthetic data.** L2-SP gave the accuracy of full fine-tuning with a fraction of the weight drift, and replay bounded forgetting.
4. **Use ICP selectively.** Refine only poses that are likely inside its basin of convergence, refine only translation when rotation is already accurate, and combine ICP fitness with the network's confidence to reject failures.

### 5.3 Limitations

- **Detection is excluded.** Ground-truth crops isolate pose estimation; a detector would add its own errors and its own domain shift.
- **The metric is incomplete.** AR omits VSD, so absolute values are not comparable with BOP leaderboards.
- **Scope is narrow.** One dataset, one sensor and six objects (two per symmetry class), so class effects are confounded with object identity. The 30-object comparison shows that our per-object numbers are optimistic.
- **Training variance is coarsely sampled.** Three seeds per configuration support the sign-consistency criterion but not a variance estimate.
- **One injector parameter was set by eye.** The low-resolution factor range was chosen visually rather than fitted.
- **The few-shot pool lacks clutter.** This bounds both fine-tuning and recalibration, so the exchange rate of Section 4.4 may differ with cluttered real frames.
- **The reference model is not compute-matched.** GDRNPP is RGB-only, much larger and trained differently; it is a reference point, not a controlled comparison. Its code includes a depth-input variant, but no T-LESS weights are released for it, and we did not train one.

### 5.4 Future Work

- **Fitted sensor models.** Replacing the hand-set resolution range with a sensor model fitted to real depth would turn the strongest lever into a calibrated one.
- **Prior-shift correction.** The residual overconfidence could be reduced by re-estimating the base rate on unlabelled deployment data (Saerens et al., 2002).
- **A complete pipeline.** Evaluating with a detector in the loop would show how much of the gap survives end to end.
- **A depth-input reference.** Training GDRNPP's depth-input variant with and without low-resolution injection would test whether a stronger architecture also inherits the depth-stream gap.
- **Better refinement.** Point-to-plane (Chen & Medioni, 1992) or learned refinement may widen the basin of convergence.

### 5.5 Conclusion

The sim-to-real gap in RGB-D pose estimation is not one quantity. In our controlled decomposition, the rotation loss changes task difficulty equally in both domains. Simulating the sensor's depth degradation, chiefly its resolution, removes about 70% of the gap and outperforms 50 labelled real frames per object. A few real labels are most valuable for recalibrating confidence, provided they reflect deployment conditions. Iterative geometric refinement improves accuracy but reintroduces the depth shift that training removed. For practitioners the order of operations follows directly: model the sensor, calibrate on the deployment scene, and refine only where the network is close.
