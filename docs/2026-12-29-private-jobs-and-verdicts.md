# Private jobs, and what a verdict is worth (2026-12-29)

Reviews of the prompt-library jobs found that a verdict could be earned by mixing unlike runs, kept
after the thing it judged had changed, and that private text could leave the machine.

## Decisions

- **The `vault-` name prefix marks a job as private.** A field in `job.yaml` would be lost in a
  personal copy that omits it. Private jobs take a literal loopback `http` address only, because a
  name such as `localhost` can be pointed elsewhere, and ignore proxy settings.
- **A run is job, machine, model, prompt style, URL, engine and reported context.** The verdicts and
  the report share that grouping and score finished runs only.
- **The context is read back from the server.** Ollama ignores the requested one. LM Studio reports
  it on `/api/v1/models`, Ollama on `/api/ps`. A private answer counts only when it matches the job;
  a server that does not report it therefore gets no verdict for private jobs.
- **A verdict records the prompt, the cases, the URL and the context.** `jobs.SCORER` goes into the
  answer fingerprint; raise it when scoring rules change.
- **Private `fields` jobs want exact keys.** Other jobs keep subset scoring, so that existing jobs
  whose schema allows extra keys keep working. All `fields` jobs check JSON types.

## Known limits

- A forwarder or a linked server (LM Link) listening on the loopback port would pass the address
  check.
- `do` checks the context before and after the request; a reload in between goes unseen.
- A model file replaced under the same name keeps its verdict.
- The report still lists finished runs from addresses a machine no longer uses.
- `whole` phrases and the other word checks see words, not meaning.
- The gate and telemetry commands are the user's own and are not restricted.
- Tried with stand-in servers on macOS only: not on Windows, nor against live LM Studio or Ollama.
