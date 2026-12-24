# `regex-safe`

1. Avoid nested quantifiers (`(a+)+`, `(a*)*`) to prevent catastrophic backtracking (ReDoS).
2. Anchor patterns explicitly (`^...$`, `\A...\Z`, or `\b`) when validating whole strings or tokens.
3. Escape untrusted literal substrings with `re.escape(...)` before embedding in a pattern.
4. Prefer non-greedy quantifiers (`.*?`) or negated character classes (`[^/]+`) over greedy `.*`.
5. Test edge cases: empty string, leading/trailing whitespace, Unicode, and long non-matching input.
6. For structured formats (JSON, HTML, CSV), use a real parser instead of regex.
