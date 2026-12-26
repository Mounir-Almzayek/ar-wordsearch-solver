# Project documentation index

Start with the [main README](../README.md) and [official assignment](assignment/README.md). The five core stages are integrated; live-camera acceptance is distinct from automated verification.

| Stage | Implementation | Guide and verification |
| --- | --- | --- |
| T1 | [video](../ar_wordsearch/video/) | [Guide](stages/t1/t1.md), [Arabic guide](stages/t1/t1_ar.md) |
| T2 | [grid](../ar_wordsearch/grid/) | [Quickstart](stages/t2/t2_quickstart.md), [diagnostic scripts](../scripts/t2/) |
| T3 | [recognition](../ar_wordsearch/recognition/), [search](../ar_wordsearch/search/) | [Recognition guide](stages/t3/README.md) |
| T4 | [tracking](../ar_wordsearch/tracking/), [pipeline](../ar_wordsearch/pipeline/) | [Design](stages/t4/design.md), [experiments](stages/t4/experiments.md), [lab](stages/t4/lab.md), [integration](stages/t4/team-integration.md) |
| T5 | [AR](../ar_wordsearch/ar/), [pipeline](../ar_wordsearch/pipeline/) | [Guide](stages/t5/t5.md), [Arabic guide](stages/t5/t5_ar.md), [integration verification](integration-verification.md) |
| B1 | [Arabic recognition](../ar_wordsearch/recognition/arabic/) | [Arabic support](stages/b1/b1.md) |

## Working folders

- `data/examples/`: original instructor examples (do not edit).
- `data/words.txt`, `data/words_ar.txt`: default English and Arabic target lists.
- `data/snapshots/`, `data/videos/`: local recordings and captures; keep private unless explicitly selected for submission.
- `results/app/`: default application metrics.
- `results/arabic/demo/`: generated printable Arabic puzzle.
- `results/arabic/demo-metrics/`, `results/arabic/live-check/`: Arabic experiments.
- `results/tracking/`: T4 experiments, including archived baseline/candidate measurements.
- `results/submission/`: local final report copies and other deliberately selected deliverables.
- `docs/evidence/`: curated, tracked numeric evidence from reproducible experiments.
- Submission copies remain in `results/submission/`; private captures are not uploaded automatically.

See [camera setup](camera_setup.md), [experiment index](experiments.md), [demo checklist](demo_checklist.md), [architecture](architecture.md), [team](team.md) and [AI assistance log](../AI_LOG.md).

Source modules and original data retain their paths. Stage scripts, guides and tests are grouped by responsibility; see [script index](../scripts/README.md). Historical AI log references describe the checkout at the time of each contribution.
