## Appendix A. Use of AI Tools

This project used an AI assistant, Claude (Anthropic, 2026), accessed through the Claude Code coding environment. This appendix describes what the assistant did, what the author decided, and how the assistant's output was checked.

### A.1 What the Assistant Did

- **Code.** The assistant wrote most of the Python code under the author's direction:
  - the BOP data loader and crop cache;
  - the depth-artefact injector;
  - the network, losses and metrics;
  - the training, fine-tuning and evaluation loops;
  - the statistics module;
  - the ICP refiner;
  - the ONNX export and benchmark;
  - the GDRNPP inference wrapper;
  - all analysis and figure scripts.
- **Experiments.** It ran the experiment batches on the author's local GPU and collected their outputs.
- **Analysis.** It ran the analysis scripts and summarised their output in the project notes. Every number in the paper comes from a script output file, not from the assistant's own estimate.
- **Literature.** It searched the web for candidate references and checked bibliographic details (authors, venue, pages, DOI) against publisher, DOI, proceedings or arXiv pages.
- **Writing.** It drafted the paper section by section from the author's outline and the project notes. The author reviewed each section before the next was started.

### A.2 What the Author Decided

All research decisions were made by the author at explicit checkpoints, which are recorded in the project's work log. They include:
- the research questions and the scope of the proposal;
- the switch from ITODD to T-LESS;
- the object subset, including replacing object 27 by object 5;
- the statistical protocol and the "robust" criterion;
- adoption of the mixed-batch replay design after the pilot study;
- the hypotheses of the ICP study, and the translation-only follow-up;
- the ordering of the research questions, the paper title and the citation style;
- which remedies to pursue and which to drop (for example, point-to-plane ICP).

The assistant proposed options and recommendations. It did not start a new phase of work without the author's agreement.

### A.3 How Output Was Verified

- **Code.** Unit tests cover the metrics, losses, symmetry handling, statistics, confidence metrics, few-shot sampling and ICP. Sanity checks confirmed that:
  - ground-truth poses give zero error;
  - symmetric poses give zero symmetry-aware loss;
  - zero ICP iterations reproduce every evaluation result exactly;
  - the ONNX export reproduces PyTorch accuracy.
- **Numbers.** Values reported in the paper were cross-checked against the result files. Where the assistant's draft text disagreed with the data, the text was corrected.
- **Citations.** No reference was taken from the assistant's memory alone. Each entry was checked against an authoritative listing. Fields that could not be confirmed were omitted rather than guessed and are listed in the bibliography's verification log.
- **Responsibility.** The author reviewed the final text and is responsible for all content, interpretations and any remaining errors.
