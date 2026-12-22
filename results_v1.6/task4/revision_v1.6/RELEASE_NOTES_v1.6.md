# v1.6: Task 4 positive-control simulation results (released after the JMIR AI submission)

The submitted manuscript cites v1.5-final and says the Task 4 simulation was not completed. This release is separate and
does not change v1.5-final. Use these results at revision.

## Run
- Code and configuration: tag v1.4-task4 (commit 192b93f, fixed 2026-10-12 before any replicate). Not changed.
- Full run: 8 cells x 100 replicates, 16 simulated participants with the v1.4 recording lengths, computed on Google Colab in 16 sessions with 2 cores each; replicate files finished 2026-10-13 to 2026-10-31.
- Hand-in check passed; determinism 17/17; fidelity to Task 3 within 1e-16.

## What is new in v1.6
- `NDI_task4_revision_report.ipynb`: re-analyses the saved replicates (no re-simulation) with the reporting fixes below.
- `results_task4/revision_v1.6/`: corrected analysis tables, figure, deviation note, consistency check, text for the revision.
  The note, reading and caption in `revision_v1.6/analysis` supersede the ones in `results_task4/analysis` (hand-edited earlier).
- Fixes: (1) achieved oracle rho reported next to the calibration targets; (2) the one-synthetic-feature approximation stated;
  (3) deviation note: Google Colab, 16 sessions, 2 cores each; (4) results published as this new release.

## Headline results (primary metric, V3 vs raw-feature RF)
| Cell | Achieved oracle rho | Mean delta rho | Significant at P<.05 |
|---|---|---|---|
| C0 (no signal) | n/a | 0.003 | 3% either way |
| C1b1 | 0.200 | 0.038 | V3 23% |
| C1b2 | 0.397 | 0.110 | V3 69% |
| C1b3 | 0.562 | 0.180 | V3 92% |
| C1b4 | 0.707 | 0.246 | V3 97% |
| C2b1 | 0.136 | -0.037 | raw-RF 15%; V3 0% |
| C2b2 | 0.289 | -0.139 | raw-RF 94%; V3 0% |
| C2b3 | 0.437 | -0.258 | raw-RF 100%; V3 0% |

MDE (80% power): delta rho 0.145 (95% CI 0.131-0.158) at P<.05; 0.186 (0.173-0.200) at P<.0125.
The simulation has one synthetic feature (sim_feature); the real data have 10. The MDE is therefore approximate for the real comparison.
