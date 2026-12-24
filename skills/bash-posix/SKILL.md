# `bash-posix`

1. Start scripts with `set -eu` (or `set -euo pipefail` when Bash is guaranteed).
2. Double-quote every variable expansion (`"$var"`) to prevent word splitting and globbing.
3. Avoid parsing `ls`; use globs or `find ... -print0 | xargs -0`.
4. Check command exit codes explicitly before relying on output files.
5. Prefer `mktemp` for temporary files and clean up with `trap 'rm -f "$tmp"' EXIT`.
6. Keep outputs compact (`head`, `tail`, `wc -l`) to preserve context budget.
7. Run `shellcheck` or `sh -n` when editing shell scripts.
