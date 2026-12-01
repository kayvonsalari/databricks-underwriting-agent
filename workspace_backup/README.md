# Backup of the workspace notebook with the Langfuse tracing experiments

`underwriting_agent_v3_langfuse.py` is a copy of the notebook
`/Users/<me>/underwriting_agent_v3` as it stood in the Databricks workspace,
last edited there on 4 November 2026 and exported on 1 December 2026. It was
never in this repository before; this branch exists only so the work is not
lost. It is not merged and is not part of the agent.

What it is: a working notebook, not a clean version. It holds, in order:

1. Cells that set up Langfuse and send traces to Langfuse Cloud. The model is
   called through Langfuse's wrapper around the OpenAI client, and each step
   (`load-documents`, `extract-figures`, `save-figures`, `apply-rules`,
   `write-case-note`) is marked with Langfuse's `@observe`, inside one
   `assess-applicant` trace per applicant. Several cells are repeated attempts
   at the same thing; the last complete attempt is the one to read.
2. A pasted copy of notebook version 3 (close to `notebook/underwriting_agent_v3.py`).
3. Cells from debugging the served model.

Settings it needs: three secrets in the Databricks secret scope `underwriting`,
named `langfuse_host`, `langfuse_public_key` and `langfuse_secret_key`. Their
values are in the workspace only, not here.

One change was made to the copy: a Databricks access token that had been typed
into a cell was removed and replaced with a placeholder. Nothing else was edited.
