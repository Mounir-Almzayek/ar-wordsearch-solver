# AI assistance log

| Date | Member | Task | Assistance | Accepted / rejected | Verification |
| --- | --- | --- | --- | --- | --- |
| 2026-12-12 | Repository preparation | Planning / scaffolding | ChatGPT assisted with the Notion project plan and initial repository layout. | Structural preparation only; no T1–T5 algorithms implemented. | Review repository layout and commit history. |
| 2026-12-12 | Repository preparation | Team standards and workflow | ChatGPT drafted contract/coordinate proposals, standards, PR template, dev tools and CI configuration. | Organization only; no student algorithms or tests. Team must agree on contracts before implementation. | Review commit and actual CI status; original binary references checked against Git blob hashes. |
| 2026-12-12 | T4 / Mounir | Independent implementation | ChatGPT proposed and authored local tracking models, LK/RANSAC pose fitting, stability gate, state/scheduling, voting, identity and occlusion heuristics plus synthetic tests. | Draft for student review; no other member's algorithm or shared contract implemented. Thresholds not calibrated. | See draft PR and actual CI output; real camera and full integration remain pending. |
| 2026-12-12 | T4 / Mounir | Session integration and photometry | ChatGPT drafted the T4 session adapter, structure-aware photometry, camera lab, and additional synthetic tests/benchmarks. | Draft for human review; no other task implemented; explicit clear-grid input and thresholds require real validation. | Diagnostic run 48990286496: 33 passed, 600 synthetic frames; see docs/tracking/experiments.md. Camera not tested. |
| 2026-12-12 | T4 / Mounir | Automatic clarity and hybrid recovery | ChatGPT drafted automatic clarity and reader gating, hybrid ORB/LK recovery, orientation disambiguation, original-image benchmarks and real-video annotation/evaluation tools. | Provisional thresholds, no physical camera validation; user must review and understand code. | Run 48993462136: 39 tests and controlled calibration/replay/session evidence; docs/tracking/experiments.md. |

| 2026-12-12 | T4 / Mounir | Documentation consolidation | ChatGPT consolidated the design around the current implementation and removed incremental release labels. | Documentation only; measured historical comparisons and Git history preserved. | Review documentation diff. |

Add an entry for each subsequent use, including what was accepted/rejected and how the work was verified.
