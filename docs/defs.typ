// Shared notation and helpers. Every section file imports this.

#let tk = $bold(t)$
#let TT = $cal(T)$
#let DD = $cal(D)$
#let Nrm = $cal(N)$
#let tcrit(m) = $t^"crit"_#m$
#let demb = $d_"embed"$
#let dmlp = $d_"MLP"$
#let Btr = $B_"train"$

// Source labels for spec tables.
#let carroll = [Carroll]
#let icl = [icl]

// Values for the 172k model, where they differ from the 2.65M model.
#let alt(x) = text(fill: rgb("#1f6feb"))[(#x)]

// Open question / unfinished item. Red so it stands out when skimming.
#let todo(body) = text(fill: rgb("#cf222e"))[*todo:* #body]

// Shared style for spec tables.
#let spec(columns, header, ..rows) = table(
  columns: columns,
  stroke: none,
  inset: (x: 5pt, y: 3.5pt),
  align: left,
  table.hline(),
  table.header(..header.map(h => [*#h*])),
  table.hline(stroke: 0.5pt),
  ..rows,
  table.hline(),
)

// Mermaid diagrams: #diagram("flowchart LR ...").
#import "@preview/merman:0.6.0": mermaid
#let diagram = mermaid.with(
  theme-preset: "editor",
  theme-appearance: "light",
  document-context: true,
)
