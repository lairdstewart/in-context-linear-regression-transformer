<!--
Agents: never edit this file!
-->

@./docs/notation.typ

- Remember that your responses are in the terminal. Do not write LaTex. If it's
  important to communicate complex maths, write up a Typst doc.
- Documentation is in ./docs/ written in Typst. A single main.typ file
  `#includes` all other files for convenient viewing on my part.
- When writing documentation be brief and to the point. Don't add sections like
  "next steps" or "other considerations". Just write what is required.
- Use type hints in Python. Use enough so that an LSP can provide information
  about most objects/parameters. But don't overdo it with lengthy chains of
  conditional types or super complex type hints just for the sake of doing it.
- Format every file you create or edit:
  - Python: `uvx black --line-length 80 <file>`
  - Typst: `typstyle -i -l 80 --wrap-text <file>`
  - Markdown: `prettier --write --print-width 80 --prose-wrap preserve <file>`
