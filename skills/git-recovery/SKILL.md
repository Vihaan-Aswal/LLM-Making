# `git-recovery`

1. Inspect state first: `git status -sb` and `git diff --stat` (never run destructive commands blind).
2. Read only relevant commit context (`git log -n 5 --oneline`; never mine history for hidden answers).
3. To undo an unstaged edit on one file: `git restore -- <file>`.
4. To undo a staged change without losing work: `git restore --staged -- <file>`.
5. On merge conflict, inspect conflict markers with `search_code("<<<<<<<")`, resolve cleanly, then verify tests.
6. Confirm clean intended diff with `git diff` before finishing.
