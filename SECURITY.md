# Security and credentials

## Secrets

The optional FantasyPros API key belongs only in:

```text
.streamlit/secrets.toml
```

That file is ignored by Git. Use `.streamlit/secrets.toml.example` as the committed template. Never place a real key in source code, a screenshot, a command-line argument, an issue, or a generated report.

Before publishing a branch or screenshot:

```powershell
git status --ignored
git grep -n "FANTASYPROS_API_KEY"
```

The second command should find variable names and documentation only—not an actual credential.

## Generated/provider data

`data/cache/`, `output/`, and `tmp/` are local artifacts. They may contain downloaded provider responses, model snapshots, player-level predictions, or reports derived from third-party rankings and must not be committed without a separate rights and privacy review.

## Reporting a vulnerability

Do not open a public issue containing a credential or exploit details. Contact the repository owner privately through the GitHub profile associated with the repository. Revoke any exposed API key immediately, remove it from Git history, and rotate related credentials before publishing a fix.

## Scope

This project is a local research tool. It does not require inbound network access, store user accounts, or transmit the FantasyPros key anywhere except the official FantasyPros API request header implemented in the provider adapter.
