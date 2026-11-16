<!--
Agents: never edit this file!
-->

- Use type hints in Python. Use enough so that an LSP can provide information
  about most objects/parameters. But don't overdo it with lengthy chains of
  conditional types or super complex type hints just for the sake of doing it.
- If you need to write documentation with more than very basic math (that can be
  easily read in the terminal) please use Typst instead of Markdown.
- Please re-compile the corresponding pdf after updating Typst files.
- When writing documention be brief and to the point. I would rather docs be so
  terse that I need to ask for clarification than so verbose it wastes my time
  to read it.
- Format every file you create or edit:
  - Python: `uvx black --line-length 80 <file>`
  - Typst: `typstyle -i -l 80 --wrap-text <file>`
  - Markdown: `prettier --write --print-width 80 --prose-wrap preserve <file>`
