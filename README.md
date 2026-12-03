# Lossy surprisal project

This repository contains the current VS Code Jupyter notebook and a marimo
conversion of the same work:

- `lossy_surprisal_project.ipynb` is the canonical, editable source notebook.
- `lossy_surprisal_project.py` is generated from it with
  `marimo convert lossy_surprisal_project.ipynb -o lossy_surprisal_project.py`.

## Keeping the notebooks in sync

Changes made in VS Code are local until they are committed and pushed to
GitHub. After editing the Jupyter notebook, save it, regenerate the marimo
version with the command above, and commit and push both files. Before editing
work shared by someone else, pull their changes first to avoid overwriting
their work.

GitHub does not automatically mirror every local save. Use VS Code's Source
Control view to review changes, commit them, and sync/push them to this
repository.

## Project files and data

The notebook expects the Natural Stories and StructuralCost datasets and
project support scripts to be available locally beside this repository, in the
paths referenced by the notebook. Those external datasets and support files
are not included here; access and redistribution must follow their respective
licenses and terms.

The notebook contains results and analysis completed so far. Some cells need
the external data, scripts, Python packages, GPU, and/or R packages to rerun.

## Collaborating

This repository is public, so anyone can view it. Only invited collaborators
can push edits directly. Ask the repository owner to invite your GitHub account
with write access. Alternatively, you can fork the repository and submit a
pull request.
