# StructRL presentation

Five-slide, ~5-minute talk for the final report (`Project_Report_Template/StructRL_Report.tex`).

| File | What it is |
|---|---|
| `StructRL_Slides.pdf` | 16:9 PDF, one slide per page, for presenting or uploading |
| `StructRL_Slides.html` | Same deck in the browser, with each slide's speaker notes in a collapsible box under it |
| `deck/` | Slide sources: `deck.json` (order, title), `deck.css` (shared styles), `slides/*.html` (one per slide, speaker notes in `<aside>`) |
| `fonts/` | Inter, Space Grotesk and JetBrains Mono (SIL Open Font License), so the HTML works offline and the PDF embeds them |
| `build.py` | Rebuilds the HTML, and with `--pdf` the PDF via headless Chrome |

```bash
python Presentation/build.py --pdf
```

## Slides

1. **Beyond Supervised Fine-Tuning**: title (~20 s)
2. **The output must parse and be right**: task, strict scorer, shaped reward (~60 s)
3. **Three RL methods, one starting point**: DPO, GRPO and PPO from the same SFT adapter, matched budget (~60 s)
4. **GRPO > PPO > DPO on both Gemma models**: all-correct on MASSIVE dev for Gemma 4 E2B, Gemma 3 1B and GPT-2 (~90 s)
5. **What we learned**: three takeaways and the bottom line (~60 s)

## To do

- Rebuild `StructRL_Slides.pdf` with `python Presentation/build.py --pdf`: slide 4 now has the GPT-2 DPO (2.7%) and PPO (68.5%) bars in the HTML, but the PDF still shows the `TBD` placeholders.
