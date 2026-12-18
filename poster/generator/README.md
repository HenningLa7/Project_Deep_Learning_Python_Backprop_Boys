# Poster generator

Builds `../Poster_final.pptx` (120 × 70 cm, one slide) from aggregate results only: no participant data.

| File | Content |
|---|---|
| `build_poster.js` | Draws the whole poster: column 1 (summary, background, dataset), the middle (steps 1–3), results, conclusions, QR code |
| `extract_numbers.py` | Reads the aggregate results files of the repository and writes `poster_numbers.json` |
| `poster_numbers.json` | The numbers on the poster: learning curves and validation MSE of R04, R37 (plus its two extra seeds), R06 (`replication/results`), test scores of the frozen encoders (`frozen_encoders/results`), and their 95 % bootstrap CIs of r (`frozen_encoders/results/test_ci.csv`, R40; the poster uses them for the mean of the four traits, the traits get Fisher z CIs) |
| `aptos_widths.json` | Glyph widths of the Aptos font, used to size labels and boxes |
| `uva_logo.png` | University of Amsterdam logo |
| `package.json` | The Node.js packages the script needs |

## Rebuild the poster

Needs Node.js (18 or newer) and the Aptos font (comes with Microsoft Office).

```bash
cd poster/generator
npm install                 # once: installs the packages into poster/generator/node_modules (git-ignored)
node build_poster.js        # writes ../Poster_final.pptx
```

After new results: `python poster/generator/extract_numbers.py` (from the repository root) updates
`poster_numbers.json`, then rebuild. The run names it reads are listed at the top of the script.

## Editing

- Text boxes meant to be filled in or rewritten are named `TEXT: ...` (PowerPoint: Home > Arrange > Selection Pane),
  e.g. `TEXT: Group members (36 pt, bold)` and `TEXT: Conclusions`.
- The results charts are native PowerPoint charts (right-click > Edit Data); everything else is shapes.
- The QR code is `figures/references_qr.png`; it opens `poster/references.md` on GitHub. The reference list (APA 7) is
  also in the speaker notes.
- Changes made by hand in PowerPoint are lost when the script runs again: move them into the script, or stop using the
  script once the layout is final.

Why Node.js and not Python: the poster was drawn with `pptxgenjs`, which writes native PowerPoint charts and freeform
shapes (the arrows); the icons come from `react-icons` (rendered to PNG with `sharp`); the QR code is an image file from `figures/`.
