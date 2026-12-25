# Smaller Is Better: Unleashing TorchTPU for Fast, Compact OCR Fine-Tuning

Slidev deck for **Smaller Is Better: Unleashing TorchTPU for Fast, Compact OCR Fine-Tuning** (DevFest Bali 2026, Muhammad Ghifary, Ph.D.).

## Commands

```bash
pnpm install     # Install dependencies
pnpm dev         # Start interactive dev server
pnpm build       # Build static SPA into dist/
pnpm export      # Export deck to torchtpu-unleashed.pdf
```

## Structure

- `slides.md` — Master entry point importing section markdown files
- `pages/` — 6 modular section files covering all 42 slides
- `layouts/` — Custom dark editorial Vue layouts (`hero-cover`, `section-divider`, `default-dark`, `media-frame`, `split-two`, `closing`)
- `components/` — Reusable UI components (`FeatureCard`, `MetricTile`, `SectionIndex`, `StageBadge`, `TerminalBlock`, `FlowPipeline`)
- `public/assets/` — Publication figures from `ocrtorch/docs/figures/` and extracted visual crops from the source PDF
- `styles/index.css` & `uno.config.ts` — Design tokens (`#0D0D0D` canvas, `#38BDF8` sky-blue, `#4ADE80` emerald, `#F59E0B` amber, `#F43F5E` rose; zero violet)
