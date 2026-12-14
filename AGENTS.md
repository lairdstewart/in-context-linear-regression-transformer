<!--
Agents: never edit this file!
-->

- Use human readable branch names
- When writing documentation be brief and to the point. Don't add sections like
  "next steps" or "other considerations". Write only what is required.
- Use type hints in Python. Use enough so that an LSP can provide information
  about most objects/parameters. But don't overdo it with lengthy chains of
  conditional types or super complex type hints just for the sake of doing it.
- Format every file you create or edit:
  - Python: `uvx black --line-length 80 <file>`
  - Typst: `typstyle -i -l 80 --wrap-text <file>`
  - Markdown: `prettier --write --print-width 80 --prose-wrap preserve <file>`
- When finished, fetch and rebase onto `origin/main`, run tests, then push to
  main (never force-push). If the push is rejected, another agent has likely
  merged in the interim, so fetch, rebase, retest, and push again.
- Before committing, find every place in the docs that describes the behavior
  you changed, and update it in the same commit. Check that no statement, list
  or table now contradicts the code
