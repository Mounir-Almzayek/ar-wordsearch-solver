# Git workflow

## Branch ownership (proposed)
| Issue | Feature branch |
| --- | --- |
| #1 | feature/t1-video-search |
| #2 | feature/t2-grid-detection |
| #3 | feature/t3-letter-recognition |
| #4 | feature/t4-tracking |
| #5 | feature/t5-ar-integration |

Start from the latest main. A member can create smaller topic branches if needed. No direct pushes to main after kickoff. Fetch and merge origin/main into your feature branch regularly, resolving conflicts with affected owners; never force-push shared branches.

```bash
git fetch origin
git switch feature/t1-video-search
git merge origin/main
# work only on assigned files, then
git status
git add path/to/changed-file
git commit -m "feat(video): describe the change"
git push origin feature/t1-video-search
```

If a branch does not yet exist locally, use git switch --track origin/feature/t1-video-search (if remote exists), or git switch -c feature/t1-video-search origin/main. Substitute your actual branch and paths.

Use conventional commits: feat, fix, test, docs, refactor, chore; scope by module. Keep PRs small, link the issue, include evidence, request at least one peer review. Shared contract changes need affected owners' approval. Squash merge when appropriate; never force-push main or delete it. Close an issue only after all of its criteria pass (use 'Refs #N' for partial PRs, 'Closes #N' only for final acceptance).

Branch protection is a team convention until GitHub actually enforces it. Recommended: PR required, ≥1 approval, dismiss stale approvals, resolve conversations, block force pushes/deletion, require CI after its first successful run. Do not make this university repository public to obtain free protection.
