# Security and private data

## Report an issue privately

Use the repository host's private vulnerability reporting channel when enabled. For a private deployment, contact its owner directly. If private reporting is unavailable, ask the maintainer for a private contact channel without posting details publicly. Share the affected version, platform, impact and a minimal synthetic example. Remove credentials, prompts, traces and private attachments before sending.

## Trust model for v0.1

- Run only trusted agents, manifests and saved runs. A local subprocess runs as your user and inherits your environment. Temporary directories, time limits and read-only file copies do not constitute a sandbox.
- An adapter can access files available to your user and can make network calls. Do not run unreviewed workflows or expose credentials that the agent does not need. Keep provider keys out of YAML, arguments and output.
- Use private locations for run directories, custom datasets, downloads and redirected exports. A trace can contain questions, answers, tool arguments, results and stderr. Redaction is best effort. Inspect artifacts before sharing.
- Resume verifies content and settings to detect accidental changes. The manifest checksum is unkeyed. Treat a run obtained from another person as untrusted. Never execute a received manifest or resume a received run without reviewing the command and inputs.
- For paid inference, set provider limits, begin with a small sample, and inspect retries. Process cancellation may leave a remote request billable. Self-reported usage is unsuitable for billing other users.

The hosted platform and tenant isolation are outside v0.1.
