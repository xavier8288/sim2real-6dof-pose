## 5. Discussion and Conclusion

### 5.1 Interpretation

The three levers act on the three parts of the gap predicted by the factorisation in Section 1.2. The loss acts on conditional ambiguity: it raises AR equally in both domains, mainly on symmetric objects where p(R | x) is multimodal. Sensor simulation acts on covariate shift and removes about 70% of the gap. Real labels and recalibration act on the remainder, which for accuracy is still largely sensor-related and for confidence is a difference in deployment conditions: clutter changes the base rate of success, and a calibration map inherits the base rate of its fitting data. Clutter does not drive the accuracy gap: in a pilot, the clean model (seed 0) scored no better on uncluttered real frames (0.356 AR) than on the cluttered test set (0.362), although the object mixes differ.

Three lines of evidence place the covariate shift in low-level depth statistics, specifically spatial resolution: low-resolution injection alone accounts for the whole gain of the combined model; fine-tuning works only if the earliest backbone layers may change; and only depth separability is high and tracks the gap. This is plausible from first principles. A structured-light sensor estimates depth by matching a projected pattern over a correlation window, which blurs depth discontinuities into blocks that rendered depth lacks. It also explains why simulation and real labels act as substitutes (Section 4.4): once the network has seen degraded depth, uncluttered real frames have little left to teach.

Two results caution against single-number evaluation. First, accuracy and detectability are distinct: Gaussian and flying-pixel training raise AR but lower AUROC, so a deployment that rejects low-confidence poses should select models on precision at fixed coverage. Second, feature invariance is not necessary for robustness: a model with an almost closed gap remains linearly separable by domain. Divergences such as PAD show *where* a shift lies but should not be treated as a target, even though target-error bounds are stated in terms of them (Ben-David et al., 2010).

### 5.2 Practical Recommendations

1. **Model the sensor before collecting labels.** Matching the depth resolution of the target sensor was worth more than 50 labelled real frames per object, and it costs no annotation.
2. **Spend a few labels on recalibration, collected under deployment conditions.** For the clean-trained model, recalibrating on five frames per object reduced calibration error more than fine-tuning on fifty. Recalibration frames must, however, match the clutter of deployment, because isotonic maps inherit the base rate of the data they are fitted on (Saerens et al., 2002; Lipton et al., 2018).
3. **If fine-tuning, keep the backbone trainable, regularise it towards the source and replay synthetic data.** L2-SP gave the accuracy of full fine-tuning with a fraction of the weight drift, and replay bounded forgetting.
4. **Use ICP selectively.** Refine only poses that are likely inside its basin of convergence, refine only translation when rotation is already accurate, and combine ICP fitness with the network's confidence to reject failures.

### 5.3 Limitations

- **Detection is excluded.** Ground-truth crops isolate pose estimation from detector errors and their own domain shift.
- **The metric omits VSD**, so absolute values are not comparable with BOP leaderboards.
- **Scope is narrow:** one dataset, one sensor and six objects, so class effects are confounded with object identity; the 30-object model shows our per-object numbers are optimistic.
- **Three seeds** support the sign-consistency criterion but not a variance estimate.
- **The low-resolution factor range was set by eye**, not fitted.
- **The few-shot pool lacks clutter**, which bounds fine-tuning and recalibration alike.
- **The reference is not compute-matched.** GDRNPP is RGB-only, larger and trained differently; a depth-input variant exists in its code, but no T-LESS weights are released and we did not train one.

### 5.4 Future Work

- **Fitted sensor models.** Replacing the hand-set resolution range with a sensor model fitted to real depth would turn the strongest lever into a calibrated one.
- **Prior-shift correction.** The residual overconfidence could be reduced by re-estimating the base rate on unlabelled deployment data (Saerens et al., 2002).
- **A complete pipeline.** Evaluating with a detector in the loop would show how much of the gap survives end to end.
- **A depth-input reference.** Training GDRNPP's depth-input variant with and without low-resolution injection would test whether a stronger architecture also inherits the depth-stream gap.
- **Better refinement.** Point-to-plane (Chen & Medioni, 1992) or learned refinement may widen the basin of convergence.

### 5.5 Conclusion

The sim-to-real gap in RGB-D pose estimation is not one quantity. The rotation loss changes task difficulty equally in both domains; simulating the sensor's depth resolution removes about 70% of the gap and outperforms 50 labelled real frames per object; a few real labels are most valuable for recalibrating confidence under deployment conditions; and ICP improves accuracy but reintroduces the depth shift. The order of operations follows: model the sensor, calibrate on the deployment scene, and refine only where the network is close.
