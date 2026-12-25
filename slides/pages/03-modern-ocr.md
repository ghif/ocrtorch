---
layout: section-divider
index: '03'
accent: amber
---

Efficient Modern<br />OCR

<!--
Section 03: Why specialized visual-sequence OCR beats generalist VLMs for clinical handwriting on the edge.
-->
---
layout: default-dark
eyebrow: 03 · Foundations
title: A Century of OCR & Resolving Sayre's Paradox
subtitle: While machine-printed Latin text (<1% CER) is commoditized, unconstrained handwriting remains challenging (>34% zero-shot CER on RxHandBD)
---

<div class="flex flex-col gap-4 h-full">
  <div class="grid grid-cols-2 gap-5 h-[185px] flex-shrink-0">
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-2.5 flex flex-col overflow-hidden">
      <div class="flex items-center justify-between px-1.5 pb-2 flex-shrink-0">
        <span class="font-mono text-[10.5px] uppercase tracking-[0.12em] text-[#81C995] font-semibold">Machine-Printed</span>
        <span class="font-mono text-[10.5px] text-[#9AA0A6]">&lt;1% CER · Separable glyphs</span>
      </div>
      <div class="flex-1 min-h-0 rounded-[8px] overflow-hidden bg-white flex items-center justify-center p-2">
        <img src="/assets/images/printed-vs-handwritten-printed.png" alt="Machine-printed text with clean segmentation boxes" class="max-w-full max-h-full object-contain" />
      </div>
    </div>
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-2.5 flex flex-col overflow-hidden">
      <div class="flex items-center justify-between px-1.5 pb-2 flex-shrink-0">
        <span class="font-mono text-[10.5px] uppercase tracking-[0.12em] text-[#F28B82] font-semibold">Handwritten Cursive</span>
        <span class="font-mono text-[10.5px] text-[#9AA0A6]">&gt;34% CER · Joined ligatures</span>
      </div>
      <div class="flex-1 min-h-0 rounded-[8px] overflow-hidden bg-white flex items-center justify-center p-2">
        <img src="/assets/images/printed-vs-handwritten-cursive.png" alt="Handwritten cursive prescription text with overlapping strokes" class="max-w-full max-h-full object-contain" />
      </div>
    </div>
  </div>
  <div class="grid grid-cols-2 gap-5 flex-1 min-h-0">
    <FeatureCard index="Legacy" title="Traditional: Character Slicing" badge="Sayre's Paradox (1973)" accent="rose">
      <p><strong class="text-white">The Paradox:</strong> A letter cannot be segmented without being recognized, and cannot be recognized without being segmented.</p>
      <p>In cursive writing, continuous ligatures physically join letters. Heuristic slicers repeatedly shatter individual characters or incorrectly merge adjacent ones.</p>
      <div class="mt-3 pt-2.5 border-t border-[#282C34] font-mono text-[12px] text-[#F28B82]">
        <div class="text-[10px] uppercase tracking-[0.12em] text-[#9AA0A6] mb-1">Heuristic Cutter Failure</div>
        ✗ &nbsp; ✗ &nbsp; ✗ &nbsp; ✗ &nbsp; ✗ &nbsp; <span class="text-[#E8EAED]">Shattered and Merged</span>
      </div>
    </FeatureCard>
    <FeatureCard index="Modern" title="Modern: Continuous CTC Sequence" badge="Abandoning Explicit Segmentation" accent="sky" highlight>
      <p><strong class="text-white">The Resolution:</strong> Treat horizontal spatial dimensions as a continuous time series. No physical glyph cutting is performed.</p>
      <p>Visual backbones extract overlapping receptive-field slices. Connectionist Temporal Classification (CTC) maps unsegmented frame predictions directly to target word strings.</p>
      <div class="mt-3 pt-2.5 border-t border-[#8AB4F8]/25 font-mono text-[12px] text-[#8AB4F8]">
        <div class="text-[10px] uppercase tracking-[0.12em] text-[#9AA0A6] mb-1">Overlapping Receptive Fields + CTC</div>
        Continuous Time Dimension (<span class="text-white">t₁ → tᵢ</span>)
      </div>
    </FeatureCard>
  </div>
</div>

<!--
CTC solves Sayre's Paradox by aligning continuous visual frames to target transcripts without explicit character segmentation.
-->
---
layout: default-dark
eyebrow: 03 · Evolution
title: "Architectural Evolution: From CRNN to SVTR Visual Sequence Models"
subtitle: Moving from recurrent hybrids and autoregressive VLMs to non-autoregressive visual sequence encoders
---

<div class="flex flex-col gap-5 h-full">
  <!-- Native Horizontal Timeline Chart -->
  <div class="relative pt-2 pb-1 flex-shrink-0">
    <!-- Connecting Track Line spanning between centers of cols 1 and 3 -->
    <div class="pointer-events-none absolute top-[23px] h-[2px] rounded-full"
         style="left: 16.66%; right: 16.66%; background: linear-gradient(90deg, #5F6368 0%, #FBBC04 50%, #4285F4 100%);" />
    <div class="grid grid-cols-3 gap-5 relative z-10">
      <div class="flex flex-col items-center text-center">
        <div class="w-7 h-7 rounded-full bg-[#171A1E] border-2 border-[#9AA0A6] flex items-center justify-center mb-1.5">
          <span class="w-2 h-2 rounded-full bg-[#9AA0A6]" />
        </div>
        <div class="font-mono text-[13px] font-bold text-[#E8EAED] tabular-nums leading-none">2016</div>
        <div class="font-mono text-[10px] uppercase tracking-[0.1em] text-[#9AA0A6] mt-1">Recurrent Hybrid</div>
      </div>
      <div class="flex flex-col items-center text-center">
        <div class="w-7 h-7 rounded-full bg-[#171A1E] border-2 border-[#FBBC04] flex items-center justify-center mb-1.5">
          <span class="w-2 h-2 rounded-full bg-[#FBBC04]" />
        </div>
        <div class="font-mono text-[13px] font-bold text-[#FDD663] tabular-nums leading-none">2021</div>
        <div class="font-mono text-[10px] uppercase tracking-[0.1em] text-[#9AA0A6] mt-1">Vision Transformer VLM</div>
      </div>
      <div class="flex flex-col items-center text-center">
        <div class="w-7 h-7 rounded-full bg-[#0D131C] border-2 border-[#4285F4] flex items-center justify-center mb-1.5"
             style="box-shadow: 0 0 0 4px rgba(66, 133, 244, 0.2);">
          <span class="w-2.5 h-2.5 rounded-full bg-[#4285F4]" />
        </div>
        <div class="font-mono text-[13px] font-bold text-[#8AB4F8] tabular-nums leading-none">2022–2026</div>
        <div class="font-mono text-[10px] uppercase tracking-[0.1em] text-[#8AB4F8] mt-1">Visual Sequence</div>
      </div>
    </div>
  </div>
  <!-- Three Era Architecture Cards -->
  <div class="grid grid-cols-3 gap-5 flex-1 min-h-0">
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#5F6368] p-4 flex flex-col hover-m3">
      <div class="h-[118px] rounded-[10px] bg-white p-2 flex items-center justify-center overflow-hidden mb-3.5 flex-shrink-0">
        <img src="/assets/images/arch-crnn.png" alt="CRNN architecture diagram" class="max-w-full max-h-full object-contain" />
      </div>
      <div class="flex items-center justify-between mb-2">
        <span class="font-mono text-[11px] font-semibold text-[#9AA0A6]">01.</span>
        <StageBadge tone="blue" class="!bg-[#1E2228] !text-[#9AA0A6] !border-[#3C4043]">8M–15M Params</StageBadge>
      </div>
      <h3 class="text-[17px] font-semibold text-white mb-2 m-0">CRNN</h3>
      <ul class="space-y-1.5 text-[12px] leading-[1.45] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#5F6368]">
        <li><strong class="text-white">Design:</strong> CNN backbone + Bi-LSTM + CTC alignment.</li>
        <li><strong class="text-white">Bottleneck:</strong> Sequential recurrence limits parallel accelerator scheduling.</li>
      </ul>
    </div>
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#FBBC04] p-4 flex flex-col hover-m3">
      <div class="h-[118px] rounded-[10px] bg-white p-2 flex items-center justify-center overflow-hidden mb-3.5 flex-shrink-0">
        <img src="/assets/images/arch-trocr.png" alt="TrOCR architecture diagram" class="max-w-full max-h-full object-contain" />
      </div>
      <div class="flex items-center justify-between mb-2">
        <span class="font-mono text-[11px] font-semibold text-[#FDD663]">02.</span>
        <StageBadge tone="yellow">60M–558M Params</StageBadge>
      </div>
      <h3 class="text-[17px] font-semibold text-white mb-2 m-0">TrOCR</h3>
      <ul class="space-y-1.5 text-[12px] leading-[1.45] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#FDD663]">
        <li><strong class="text-white">Design:</strong> ViT encoder + autoregressive text decoder (VLM).</li>
        <li><strong class="text-white">Latency:</strong> 300–800 ms per crop on edge CPUs.</li>
      </ul>
    </div>
    <div class="rounded-[14px] bg-[#15181D] border border-[#4285F4]/45 border-t-2 border-t-[#4285F4] p-4 flex flex-col hover-m3">
      <div class="h-[118px] rounded-[10px] bg-white p-2 flex items-center justify-center overflow-hidden mb-3.5 flex-shrink-0">
        <img src="/assets/images/arch-svtr.png" alt="SVTR PP-OCRv6 architecture diagram" class="max-w-full max-h-full object-contain" />
      </div>
      <div class="flex items-center justify-between mb-2">
        <span class="font-mono text-[11px] font-semibold text-[#8AB4F8]">03.</span>
        <StageBadge tone="green">34.5M · 50–60 ms</StageBadge>
      </div>
      <h3 class="text-[17px] font-semibold text-white mb-2 m-0">SVTR / PP-OCRv6</h3>
      <ul class="space-y-1.5 text-[12px] leading-[1.45] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
        <li><strong class="text-white">Design:</strong> PPLCNetV4 + LightSVTR + non-AR CTC head.</li>
        <li><strong class="text-white">Edge Win:</strong> Pure visual sequence, zero decoder bottleneck.</li>
      </ul>
    </div>
  </div>
</div>

<!--
PP-OCRv6 eliminates autoregressive decoding entirely, keeping parameter count compact and latency deterministic.
-->
---
layout: default-dark
eyebrow: 03 · Clinical Edge Constraints
title: "The Edge Clinical Reality: Why Specialized OCR Over Edge-VLMs"
subtitle: Operational, regulatory, and safety requirements in hospital transcription pipelines
---

<div class="grid grid-cols-3 gap-6 mt-5 h-[370px]">
  <FeatureCard index="01." title="Hardware & Latency" accent="sky">
    <ul class="space-y-2.5 text-[12.5px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
      <li><strong class="text-white">Point-of-Care Hardware:</strong> Runs on commodity CPUs / local accelerators vs. costly multi-GPU clusters.</li>
      <li><strong class="text-white">Execution Speed:</strong> ~50 ms per crop on CPU vs. multi-second VLM processing delay.</li>
      <li><strong class="text-white">Memory Footprint:</strong> Low memory footprint vs. gigabytes of VLM model overhead.</li>
    </ul>
  </FeatureCard>
  <FeatureCard index="02." title="Data Privacy & PHI" accent="green">
    <ul class="space-y-2.5 text-[12.5px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#81C995]">
      <li><strong class="text-white">HIPAA Compliance:</strong> Prescriptions carry sensitive PHI requiring strict data protection.</li>
      <li><strong class="text-white">Cloud Risks:</strong> External APIs introduce severe regulatory liabilities and data leak hazards.</li>
      <li><strong class="text-white">Air-Gapped Local:</strong> Demands completely offline, local transcription pipelines in hospitals.</li>
    </ul>
  </FeatureCard>
  <FeatureCard index="03." title="Zero Hallucination" accent="amber">
    <ul class="space-y-2.5 text-[12.5px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#FDD663]">
      <li><strong class="text-white">Autoregressive Risk:</strong> VLMs auto-complete bad handwriting into false medication names/dosages.</li>
      <li><strong class="text-white">CTC Alignment:</strong> Specialized recognizers deliver deterministic, frame-level probabilities.</li>
      <li><strong class="text-white">Visual Grounding:</strong> Outputs remain strictly bound to true visual stroke evidence.</li>
    </ul>
  </FeatureCard>
</div>

<!--
Clinical handwriting demands local execution, zero PHI egress, and visual grounding without language-prior hallucination.
-->
---
layout: default-dark
eyebrow: 03 · Pipeline Anatomy
title: Decoupled Anatomy of Modern End-to-End OCR Pipelines
subtitle: Continuous 2D Spatial Pixel Manifold → Discrete 1D Linguistic Sequence Transformation
---

<div class="h-[340px] mt-8">
  <FlowPipeline :steps="[
    {
      index: '01',
      title: 'Text Detection',
      desc: 'Segmentation network (e.g., DBNet++) predicts probability & adaptive threshold maps.',
      detail: 'Localizes target text lines as oriented bounding polygons across document space.',
      accent: 'sky',
    },
    {
      index: '02',
      title: 'Geometric Rectification',
      desc: 'Applies perspective transformations or Thin-Plate Splines (TPS).',
      detail: 'Unwarps skewed or curved text regions into normalized, horizontal rectangular crops.',
      accent: 'rose',
    },
    {
      index: '03',
      title: 'Text Recognition',
      badge: 'Core Stage',
      desc: 'Transforms rectified word crops into framewise character distributions.',
      detail: 'Operates end-to-end without explicit character segmentation.',
      accent: 'amber',
    },
    {
      index: '04',
      title: 'Lexical Post-Processing',
      desc: 'Refines decoded token probabilities via prefix beam search.',
      detail: 'Enforces ontology constraints (RxNorm, SNOMED-CT) to eliminate phonetically plausible but invalid transcriptions.',
      accent: 'green',
    },
  ]" />
</div>

<!--
Our focus in this talk is Stage 03: Text Recognition on normalized horizontal word crops.
-->
---
layout: media-frame
eyebrow: 03 · Model Selection
title: PaddleOCR's PP-OCRv6
subtitle: Zhang et al. (2026) — From 1.5M to 34.5M parameters, surpassing billion-scale VLMs on OCR tasks
image: /assets/images/ppocrv6-overview.png
lightBg: true
---

<!--
PP-OCRv6 comes in Tiny (1.5M), Small (7.7M), and Medium (34.5M) tiers with a unified detection + recognition design.
-->
---
layout: default-dark
eyebrow: 03 · Head-to-Head Benchmark
title: "Empirical Comparison: PP-OCRv6 vs. 0.9B Multimodal VLMs"
subtitle: Evaluation on 1,115 held-out RxHandBD test crops highlights clinical edge deployment constraints
---

<div class="flex flex-col gap-4 h-full">
  <!-- Sample crop strip -->
  <div class="rounded-[14px] bg-[#0B0D0F] border border-[#282C34] py-2 px-4 flex items-center justify-center flex-shrink-0 h-[92px]">
    <img src="/assets/images/rxhandbd-banner.png" alt="RxHandBD handwritten prescription word crops" class="max-h-full max-w-full object-contain" />
  </div>
  <!-- Side-by-side cards -->
  <div class="grid grid-cols-2 gap-5 flex-1 min-h-0">
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#F28B82] p-5 flex flex-col justify-between">
      <div>
        <div class="text-[20px] font-semibold text-[#F28B82]">PaddleOCR-VL-0.9B</div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-0.5">Generalist Multimodal VLM (Autoregressive Causal LM)</div>
      </div>
      <div class="grid grid-cols-2 gap-4 bg-[#0B0D0F] border border-[#282C34] rounded-[8px] p-4 my-3">
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Parameters</div>
          <div class="font-mono text-[20px] font-semibold text-[#F28B82] tabular-nums">0.9 Billion</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Latency / Crop</div>
          <div class="font-mono text-[20px] font-semibold text-[#F28B82] tabular-nums">2,011.67 ms</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Char Error Rate (CER)</div>
          <div class="font-mono text-[20px] font-semibold text-[#F28B82] tabular-nums">42.44%</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Raw Exact Match</div>
          <div class="font-mono text-[20px] font-semibold text-[#F28B82] tabular-nums">23.77%</div>
        </div>
      </div>
      <div class="rounded-[6px] bg-[#171A1E] border border-[#282C34] py-2 px-3 text-center font-mono text-[12.5px] text-[#9AA0A6]">
        CPU Throughput: <span class="text-[#F28B82] font-semibold">0.50 img/sec</span>
      </div>
    </div>
    <div class="rounded-[14px] bg-[#11151B] border border-[#8AB4F8]/45 border-t-2 border-t-[#8AB4F8] p-5 flex flex-col justify-between">
      <div>
        <div class="text-[20px] font-semibold text-[#8AB4F8]">PP-OCRv6 Medium (JAX)</div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-0.5">Specialized Visual Sequence Model (Fine-Tuned)</div>
      </div>
      <div class="grid grid-cols-2 gap-4 bg-[#0B0E12] border border-[#8AB4F8]/20 rounded-[8px] p-4 my-3">
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Parameters</div>
          <div class="font-mono text-[20px] font-semibold text-[#8AB4F8] tabular-nums">34.5 Million</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Latency / Crop</div>
          <div class="font-mono text-[20px] font-semibold text-[#8AB4F8] tabular-nums">52.59 ms</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Char Error Rate (CER)</div>
          <div class="font-mono text-[20px] font-semibold text-[#81C995] tabular-nums">26.20%</div>
        </div>
        <div>
          <div class="text-[11px] text-[#9AA0A6]">Raw Exact Match</div>
          <div class="font-mono text-[20px] font-semibold text-[#81C995] tabular-nums">36.59%</div>
        </div>
      </div>
      <div class="rounded-[6px] bg-[#121924] border border-[#8AB4F8]/30 py-2 px-3 text-center font-mono text-[12.5px] text-[#E8EAED]">
        CPU Throughput: <span class="text-[#8AB4F8] font-semibold">19.01 img/sec</span>
      </div>
    </div>
  </div>
  <!-- Highlight bar -->
  <div class="rounded-[14px] bg-[#0D131C] border border-[#8AB4F8]/35 px-4 py-3 flex items-center gap-4 flex-shrink-0">
    <span class="px-4 py-1.5 rounded-full bg-[#4285F4] text-white font-mono text-[12.5px] font-bold tracking-[0.04em] whitespace-nowrap">
      ~38× SPEEDUP
    </span>
    <div class="text-[12.5px] leading-[1.4]">
      <div class="font-semibold text-white">Key Deployment Insight: Specialized Visual Sequence Models Excel on Edge Hardware</div>
      <div class="text-[#9AA0A6]">PP-OCRv6 delivers significantly lower CER (−16.24%) and higher Exact Match (+12.82%) while operating 38× faster than 0.9B parameter generalist VLMs on CPU.</div>
    </div>
  </div>
</div>

<!--
A 26x smaller specialized model achieves 16.24 points lower CER and ~38x faster CPU throughput than a 0.9B VLM.
-->
---
layout: media-frame
eyebrow: 03 · Architecture Deep Dive
title: PP-OCRv6 Recognition Architecture
subtitle: PPLCNetV4 backbone + EncoderWithLightSVTR neck + CTC head
image: /assets/images/ppocrv6-arch.png
lightBg: true
---

<!--
EncoderWithLightSVTR replaces heavy global attention with efficient 1x7 local convolutions plus two lightweight MHSA layers.
-->