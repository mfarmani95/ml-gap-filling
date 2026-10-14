# Repository publication

Suggested repository: `swat-gnn-gap-filling`, private initially. Owner and visibility need confirmation.
CI runs lint, formatting, synthetic-data tests and package builds on Python 3.10 and 3.12.
Dependabot covers Python dependencies and Actions. CI never downloads the real dataset.
No deployment target exists yet; automatic deployment or PyPI publication is intentionally
not configured. A release deployment can be added when there is an artifact and destination.
After publication, configure required CI checks, pull-request review, secret scanning and private
vulnerability reporting in GitHub settings where supported. Choose a code license with the owner;
there is no implicit license grant, and a code license never covers the dataset.

The workspace's `.git` directory is a read-only placeholder, not a functioning Git checkout.
GitHub CLI is currently unauthenticated. Do not stage `Data`, `Doc`, `.agents`, `.aws` or `.codex`.

A sanitized source archive is available at `dist/ml-gap-filling-repository.zip`.
After authenticating with `gh auth login`, publication from a normal checkout can use:

```bash
unzip /scr/farmani/SWAT/dist/ml-gap-filling-repository.zip -d /tmp
cd /tmp/ml-gap-filling
git init -b main
git add .
git commit -m "Initialize SWaT data audit and graph research project"
gh repo create mfarmani95/ml-gap-filling --private --source=. --remote=origin --push
```

The commit uses your configured Git author identity. Authenticate and configure that identity
before publication. The archive contains code, tests, configuration and documentation only.
