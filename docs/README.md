# Project documentation index

Start with the [main README](../README.md) and [official assignment](assignment/README.md). The five core stages are integrated; live-camera acceptance is distinct from automated verification.

| Stage | Implementation | Guide and verification |
| --- | --- | --- |
| T1 | [video](../ar_wordsearch/video/) | [Guide](t1.md), [Arabic guide](t1_ar.md) |
| T2 | [grid](../ar_wordsearch/grid/) | [Quickstart](t2/t2_quickstart.md), [diagnostic scripts](../scripts/t2/) |
| T3 | [recognition](../ar_wordsearch/recognition/), [search](../ar_wordsearch/search/) | [Recognition guide](../ar_wordsearch/recognition/README.md) |
| T4 | [tracking](../ar_wordsearch/tracking/), [pipeline](../ar_wordsearch/pipeline/) | [Design](tracking/design.md), [experiments](tracking/experiments.md), [lab](tracking/lab.md), [integration](tracking/team-integration.md) |
| T5 | [AR](../ar_wordsearch/ar/), [pipeline](../ar_wordsearch/pipeline/) | [Guide](t5.md), [Arabic guide](t5_ar.md), [integration verification](integration-verification.md) |
| B1 | [Arabic recognition](../ar_wordsearch/recognition/arabic/) | [Arabic support](b1.md) |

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
- `docs/report/`: reserved for team-approved report files. No generated private captures are uploaded automatically.

See [camera setup](camera_setup.md), [experiment index](experiments.md), [demo checklist](demo_checklist.md), [architecture](architecture.md), [team](team.md) and [AI assistance log](../AI_LOG.md).

Existing source, scripts and evidence retain their paths to avoid breaking imports, commands, references and team workflows.
