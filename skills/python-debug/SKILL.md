# `python-debug`

1. Read the full traceback bottom-up; note exact file, line, and exception type.
2. Locate the target function with `read_file` (≤200 lines) or `search_code`.
3. Write or run the smallest failing `pytest -q <path>::<test>` command via `bash`.
4. Form one concrete root-cause hypothesis before editing.
5. Apply a minimal surgical patch via `edit_file` (no unrelated rewrites, no `except: pass`).
6. Re-run the failing test and nearest neighbors; verify exit code `0`.
7. Never edit hidden tests or weaken assertions to force a pass.
