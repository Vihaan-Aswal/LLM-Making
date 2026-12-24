# `sql-perf`

1. Inspect the query plan first (`EXPLAIN` / `EXPLAIN ANALYZE` on test data).
2. Flag `Seq Scan` / full table scans on large filtered or joined columns.
3. Check composite index column order (equality predicates first, range predicates last).
4. Eliminate N+1 query loops by batching with `IN (...)` or `JOIN`.
5. Replace `SELECT *` with explicit needed columns; add `LIMIT` on exploratory reads.
6. Always use parameterized placeholders (`?` or `%s`); never interpolate raw input into SQL.
7. Verify correctness and row counts after any rewrite.
