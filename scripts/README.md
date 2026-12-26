# Development scripts

Run from the repository root with `python -m scripts.<stage>.<module>`. The main application remains `python -m ar_wordsearch`.

| Folder | Purpose | Entry points |
| --- | --- | --- |
| [t1](t1/) | Preprocessing and word search | t1_preview, t1_benchmark, t1_search |
| [t2](t2/) | Grid detection camera diagnostics | t2_main, t2_camera_test |
| [t3](t3/) | English recognition and orientation experiments | evaluate, benchmark, orientation_report, word_report |
| [t4](t4/) | Tracking and recovery diagnostics | tracking_lab, benchmark_tracking, benchmark_t4_session, evaluate_tracking_video, evaluate_t4_team_integration, reference_tracking_validation |
| [t5](t5/) | AR demo and full application benchmarking | t5_demo, t5_benchmark, t5_app_benchmark |
| [b1](b1/) | Arabic puzzle and recognition experiments | demo, evaluate, preview |

T2's obsolete import-only wrappers were removed. Both live diagnostic entry points use the maintained `ar_wordsearch.grid` package. Only runtime recognition code remains in `ar_wordsearch/recognition`; experiment helpers live in their respective stage folders.

See [stage guides](../docs/README.md) for arguments and output paths. Diagnostic scripts are not runtime entry points and may generate local files under results/.
