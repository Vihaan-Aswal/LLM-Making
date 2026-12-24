# `docker-cli`

1. Check container status and exit code: `docker ps -a --format '{{.Names}} {{.Status}}'`.
2. Read only recent logs: `docker logs --tail 80 <container>`.
3. Verify port bindings, env var names (never dump secrets), and mount paths via `docker inspect`.
4. Distinguish build failure (layer error in `Dockerfile`) vs runtime failure (entrypoint/missing file).
5. Prefer minimal layer fixes and pin base image tags explicitly.
6. Remember: never invoke nested `docker run` inside sandboxed grading workers.
