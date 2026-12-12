# The image generated signal code runs in: Python, pandas and NumPy, nothing else. Built on first use by
# mqlab.experiments.generated.ensure_image(); the container itself always runs with no network (see sandbox()).
# Changing a version here changes what generated code computes: bump the tag in generated.IMAGE when you do.
#
# Base image pinned by digest, not by tag, so two builds get the same image. To bump it:
#   1. `docker pull python:3.12-slim`              # or read the tag's digest on Docker Hub
#   2. Copy the printed `Digest: sha256:...` to replace what follows `@`; change `python:3.12-slim` too if the
#      version changes.
#   3. Bump the tag in generated.IMAGE per above, or remove the old local `mqlab-sandbox:1` image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN pip install --no-cache-dir "pandas==2.3.3" "numpy>=2.2,<2.3"
