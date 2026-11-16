# Project instructions

- Use source code, documentation, and synthetic test cases for development and
  verification. Running predictions on real inputs and reading their results
  (input sequences, job results, API responses, probability tracks, job-result
  pages) is also allowed.
- Do not open private data under `data/`, `viral_data_all/`, `training_data/`,
  or research output/data directories. Inspect the code that handles these
  files instead.
- Do not print or inspect credentials, `.env` files, authentication files, or
  private tokens. Use only non-secret configuration metadata needed for the task.
- Preserve existing features, the three frontend examples, and automated tests
  unless the user explicitly requests a particular removal.
- The web application uses the pip-installed `prform` dependency pinned in
  `requirements-web.txt`. Do not restore an editable `prform_pkg` source install.
- Back factual findings with relevant source-file or documentation references.
  Distinguish synthetic verification from checks of real results, and state
  what was actually tested.
