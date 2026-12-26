---
layout: section-divider
index: '04'
accent: sky
---

Finetuning<br />Strategy

<!--
Section 04: Porting PP-OCRv6 to PyTorch with strict numerical parity, CTC fine-tuning, and TPU speedup benchmarks.
-->
---
layout: split-two
eyebrow: 04 · Engineering Parity
title: Paddle-to-PyTorch Weight Conversion & Strict Parity
subtitle: Verified activation parity across all intermediate stages before fine-tuning
ratio: 48-52
---

<TerminalBlock label="ppocrv6.py" tag="PIR → PyTorch nn.Module" accent="sky">

```python
class PP_OCRv6MediumRec(nn.Module):
    """PP-OCRv6 medium recognition CTC model."""

    def __init__(self, num_classes: int = 18710):
        super().__init__()
        self.backbone = PPLCNetV4Rec("medium")
        self.neck = LightSVTR(768, 192, 2, 7)
        self.ctc = nn.Linear(192, num_classes)

    def forward(self, images_nchw: torch.Tensor):
        x = self.backbone(images_nchw)
        x = self.neck(x)
        # [B, 40, 192]
        seq = x[:, :, 0, :].permute(0, 2, 1)
        # [B, 40, 18710]
        return self.ctc(seq)
```

</TerminalBlock>

<template #right>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] overflow-hidden">
    <div class="px-4 py-2.5 bg-[#171A1E] border-b border-[#282C34] flex items-center justify-between">
      <span class="font-mono text-[11px] font-medium text-[#E8EAED]">Paddle vs. PyTorch Activation Parity</span>
      <StageBadge tone="green">100% Match</StageBadge>
    </div>
    <table class="deck-table">
      <thead>
        <tr>
          <th>Stage</th>
          <th>Output Shape</th>
          <th class="text-right">Max Abs Diff</th>
          <th class="text-right">Mean Abs Diff</th>
        </tr>
      </thead>
      <tbody class="font-mono text-[11.5px] tabular-nums">
        <tr>
          <td><span class="text-[#8AB4F8]">backbone_stem</span></td>
          <td class="text-[#9AA0A6]">[1, 128, 12, 80]</td>
          <td class="text-right">4.00 × 10⁻⁵</td>
          <td class="text-right">8.89 × 10⁻⁷</td>
        </tr>
        <tr>
          <td><span class="text-[#8AB4F8]">backbone_blocks5</span></td>
          <td class="text-[#9AA0A6]">[1, 768, 3, 80]</td>
          <td class="text-right">5.26 × 10⁻⁵</td>
          <td class="text-right">2.14 × 10⁻⁶</td>
        </tr>
        <tr>
          <td><span class="text-[#8AB4F8]">backbone_pool</span></td>
          <td class="text-[#9AA0A6]">[1, 768, 1, 40]</td>
          <td class="text-right">2.71 × 10⁻⁵</td>
          <td class="text-right">1.69 × 10⁻⁶</td>
        </tr>
        <tr>
          <td><span class="text-[#8AB4F8]">neck_block_1</span></td>
          <td class="text-[#9AA0A6]">[1, 40, 192]</td>
          <td class="text-right">1.95 × 10⁻⁵</td>
          <td class="text-right">3.42 × 10⁻⁶</td>
        </tr>
        <tr>
          <td><span class="text-[#8AB4F8]">ctc_logits</span></td>
          <td class="text-[#9AA0A6]">[1, 40, 18710]</td>
          <td class="text-right">8.42 × 10⁻⁵</td>
          <td class="text-right">6.49 × 10⁻⁶</td>
        </tr>
        <tr>
          <td><span class="text-[#8AB4F8]">probabilities</span></td>
          <td class="text-[#9AA0A6]">[1, 40, 18710]</td>
          <td class="text-right">2.90 × 10⁻⁵</td>
          <td class="text-right">1.08 × 10⁻⁹</td>
        </tr>
        <tr class="highlight-row">
          <td class="font-sans font-semibold text-white">Argmax Token Agreement</td>
          <td class="text-white font-semibold">40 / 40 steps</td>
          <td class="text-right text-[#9AA0A6]">—</td>
          <td class="text-right text-[#81C995] font-semibold">100.00%</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<!--
All 161 parameter tensors map cleanly from Paddle PIR to PyTorch, hitting 10^-5 max diff and 40/40 argmax token agreement.
-->
---
layout: split-two
eyebrow: 04 · Dataset & Metrics
title: "RxHandBD Benchmark: Composition & Evaluation Metrics"
subtitle: "Islam, Md Masudul (2026), “RxHandBD: A Handwritten Prescription Word Image Dataset”"
ratio: 48-52
---

<div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5 flex flex-col gap-4 h-full justify-between">
  <div>
    <div class="font-mono text-[11px] uppercase tracking-[0.14em] text-[#8AB4F8] mb-2">Dataset Composition &amp; Splits</div>
    <p class="text-[12.5px] leading-[1.45] text-[#9AA0A6] m-0">
      5,578 cropped word images extracted from medical prescriptions in Bangladesh, spanning 1,559 unique vocabulary entries (generic compounds, brand names, clinical shorthand, code-switching).
    </p>
  </div>
  <div class="grid grid-cols-2 gap-3">
    <div class="rounded-[8px] bg-[#0B0D0F] border border-[#282C34] p-3">
      <div class="font-mono text-[26px] font-semibold text-[#8AB4F8] tabular-nums leading-none">5,578</div>
      <div class="text-[11.5px] text-[#9AA0A6] mt-1">Cropped Word Images</div>
    </div>
    <div class="rounded-[8px] bg-[#0B0D0F] border border-[#282C34] p-3">
      <div class="font-mono text-[26px] font-semibold text-[#81C995] tabular-nums leading-none">1,559</div>
      <div class="text-[11.5px] text-[#9AA0A6] mt-1">Unique Vocabulary Entries</div>
    </div>
  </div>
  <div class="rounded-[8px] bg-[#0B0D0F] border border-[#282C34] p-3.5">
    <div class="text-[12.5px] font-semibold text-white mb-1.5">Official 80/20 Benchmark Split</div>
    <div class="text-[11.5px] text-[#9AA0A6] mb-2">
      <span class="text-[#8AB4F8] font-mono font-semibold">4,463</span> Training Images (80%) &nbsp;|&nbsp;
      <span class="text-[#F28B82] font-mono font-semibold">1,115</span> Held-out Test Crops (20%)
    </div>
    <div class="w-full h-2.5 rounded-full overflow-hidden flex bg-[#282C34]">
      <div class="h-full bg-[#8AB4F8]" style="width: 80%"></div>
      <div class="h-full bg-[#F28B82]" style="width: 20%"></div>
    </div>
  </div>
  <div class="rounded-[8px] bg-[#0B0D0F] border border-[#282C34] p-3.5 flex items-center justify-between gap-4">
    <div>
      <div class="text-[12.5px] font-semibold text-[#FDD663] mb-1">CTC Fine-Tuning Partition</div>
      <div class="font-mono text-[10.5px] text-[#9AA0A6] mb-1.5">seed: 20261017 (split from training partition)</div>
      <div class="text-[12px] text-[#E8EAED]">• <strong>3,794</strong> Training Samples</div>
      <div class="text-[12px] text-[#E8EAED]">• <strong>669</strong> Validation Samples</div>
    </div>
    <img src="/assets/images/rxhandbd-banner.png" alt="Sample crops" class="h-12 w-36 object-cover object-left rounded border border-[#282C34]" />
  </div>
</div>

<template #right>
  <div class="grid grid-cols-2 gap-4 h-full">
    <FeatureCard index="EM" title="Raw Exact Match" accent="sky">
      <p>Strict character-by-character string equality between prediction and ground truth without normalization.</p>
    </FeatureCard>
    <FeatureCard index="N-EM" title="Normalized Exact Match" accent="green" highlight>
      <p>Exact string matching after target and predicted strings are case-folded and whitespace-collapsed.</p>
    </FeatureCard>
    <FeatureCard index="CER" title="Character Error Rate" accent="amber">
      <p>Corpus-level metric calculating normalized Levenshtein edit distance at the character level.</p>
    </FeatureCard>
    <FeatureCard index="WER" title="Word Error Rate" accent="rose">
      <p>Standard word-level recognition accuracy tracking word substitutions, insertions, and deletions.</p>
    </FeatureCard>
  </div>
</template>

<!--
RxHandBD captures authentic noisy clinical prescriptions; we track both character-level edit distance (CER) and exact word match metrics.
-->
---
layout: default-dark
eyebrow: 04 · Methodology
title: "Computer Vision Fine-Tuning Paradigms: A Taxonomy"
subtitle: Why Full Fine-Tuning with Frozen BatchNorm is preferred for clinical handwriting OCR
---

<div class="flex flex-col gap-3.5 h-full">
  <div class="flex-1 min-h-0 rounded-[14px] bg-[#0B0D0F] border border-[#282C34] p-2 flex items-center justify-center overflow-hidden">
    <img src="/assets/images/cv-finetuning-simple.png" alt="Comparison of Linear Probing, Full Fine-Tuning, and PEFT/LoRA" class="max-w-full max-h-full object-contain rounded-[8px]" />
  </div>
  <div class="grid grid-cols-3 gap-3.5 flex-shrink-0">
    <div class="rounded-[12px] bg-[#111315] border border-[#282C34] border-l-2 border-l-[#4285F4] px-4 py-3">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#8AB4F8] font-semibold mb-1">01 · Domain Shift</div>
      <div class="text-[12px] leading-[1.4] text-[#E8EAED]">Early conv &amp; sequence layers must adapt from printed text to cursive prescription strokes — updating only the head isn't enough.</div>
    </div>
    <div class="rounded-[12px] bg-[#111315] border border-[#282C34] border-l-2 border-l-[#34A853] px-4 py-3">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#81C995] font-semibold mb-1">02 · Compact 34.5M Model</div>
      <div class="text-[12px] leading-[1.4] text-[#E8EAED]">Unlike billion-param VLMs, the full model fits easily on a single accelerator — LoRA saves little memory while restricting capacity.</div>
    </div>
    <div class="rounded-[12px] bg-[#111315] border border-[#282C34] border-l-2 border-l-[#FBBC04] px-4 py-3">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#FDD663] font-semibold mb-1">03 · Frozen BatchNorm</div>
      <div class="text-[12px] leading-[1.4] text-[#E8EAED]">Locking running stats in eval mode prevents variance drift on small, noisy minibatches while keeping weights adaptable.</div>
    </div>
  </div>
</div>

<!--
Because clinical handwriting represents a large domain shift from printed text and the model is compact (34.5M params), full fine-tuning with frozen BatchNorm stats gives the best accuracy without memory pressure.
-->
---
layout: split-two
eyebrow: 04 · Objective & Loop
title: Fine-Tuning Recipe
subtitle: CTC negative log-likelihood objective and hybrid bfloat16 PyTorch training step
ratio: 52-48
---

<div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5 space-y-2.5 text-[12.5px] leading-[1.45] text-[#E8EAED] h-full flex flex-col justify-center">
  <div>
    <p class="m-0 mb-0.5 text-[#9AA0A6]">The recognizer maps an image batch <span class="font-mono text-white">X ∈ ℝ<sup>B×3×48×320</sup></span> to frame logits:</p>

$$
f_\theta(X) = Z \in \mathbb{R}^{B \times T \times C}, \qquad T = 40, \quad C = 18{,}710
$$

  </div>
  <div>
    <p class="m-0 mb-0.5 text-[#9AA0A6]">Framewise posterior probability for class <span class="font-mono text-white">c</span> at step <span class="font-mono text-white">t</span>:</p>

$$
p_{i,t,c} = \mathrm{softmax}(z_{i,t,\cdot})_c = \frac{\exp(z_{i,t,c})}{\sum_{k=0}^{C-1}\exp(z_{i,t,k})}
$$

  </div>
  <div>
    <p class="m-0 mb-0.5 text-[#9AA0A6]">Marginal probability over all valid collapsed paths <span class="font-mono text-white">ℬ⁻¹(yᵢ)</span>:</p>

$$
P(y_i \mid x_i) = \sum_{\pi \in \mathcal{B}^{-1}(y_i)} \prod_{t=1}^{T} p_{i,t,\pi_t}
$$

  </div>
  <div class="pt-1.5 border-t border-[#282C34]">
    <p class="m-0 text-[#9AA0A6] text-[12px]">Negative log-likelihood loss:</p>

$$
\ell_i(\theta) = -\log P(y_i \mid x_i)
$$

  </div>
</div>

::right::

<TerminalBlock label="train_step.py" tag="Hybrid bf16 Autocast" accent="green">

```python
model.train()
# Keep BatchNorm2d weights & running stats frozen
freeze_batchnorm(model)

optimizer.zero_grad()
with torch.autocast(
    device_type=device.type,
    dtype=torch.bfloat16,
):
    logits = model(images)  # [64, 40, 18710]

log_probs = (
    logits.float()
    .log_softmax(dim=-1)
    .permute(1, 0, 2)
)
loss = criterion(
    log_probs, targets, input_lengths, target_lengths
)

loss.backward()
torch.nn.utils.clip_grad_norm_(
    trainable_params, max_norm=5.0
)
optimizer.step()
```

</TerminalBlock>

<!--
Forward pass runs in bfloat16 autocast for TPU MXU throughput, while log_softmax and CTC loss stay in float32 for numerical stability.
-->

---
layout: default-dark
eyebrow: 04 · Hyperparameters
title: "CTC Fine-Tuning Recipe: Optimization, Augmentation & Checkpointing"
subtitle: Four disciplined guardrails for stable small-dataset OCR adaptation
---

<div class="grid grid-cols-4 gap-5 mt-5 h-[370px]">
  <FeatureCard index="01." title="Augmentation" badge="Photometric Only" accent="sky">
    <ul class="space-y-2 text-[12px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
      <li>Mild photometric perturbations to prevent overfitting to scanner illumination.</li>
      <li>Brightness &amp; contrast factors sampled from <code class="text-white">U(0.9, 1.1)</code>.</li>
      <li><strong class="text-[#F28B82]">Zero geometric augmentations</strong> (no affine shearing) to preserve stroke geometry.</li>
    </ul>
  </FeatureCard>
  <FeatureCard index="02." title="Optimization" badge="AdamW Setup" accent="amber">
    <ul class="space-y-2 text-[12px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#FDD663]">
      <li>Decoupled weight decay: <code class="text-[#FDD663]">1e-5</code></li>
      <li>Base learning rate: <code class="text-[#FDD663]">5e-6</code></li>
      <li>Global norm gradient clipping (<code class="text-white">max_norm=5.0</code>) applied for stability.</li>
    </ul>
  </FeatureCard>
  <FeatureCard index="03." title="State Isolation" badge="Frozen BatchNorm" accent="green">
    <ul class="space-y-2 text-[12px] text-[#9AA0A6] pl-4 m-0 list-disc marker:text-[#81C995]">
      <li><strong class="text-[#81C995]">Trainable:</strong> PPLCNetV4 trunk, LightSVTR neck, and CTC head (<code class="text-white">nn.Parameter</code>).</li>
      <li><strong class="text-[#F28B82]">Strictly Frozen:</strong> Folded BatchNorm running stats to protect learned features from small minibatches.</li>
    </ul>
  </FeatureCard>
  <FeatureCard index="04." title="Stopping" badge="Epoch 14 Best" accent="sky" highlight>
    <ul class="space-y-2 text-[12px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
      <li>Decoupled from test set evaluation.</li>
      <li>Driven by corpus CER on validation set.</li>
      <li>Patience: 3 epochs | Min delta: <code class="text-white">0.001</code></li>
      <li class="text-[#8AB4F8] font-medium">Optimal checkpoint yielded at Epoch 14.</li>
    </ul>
  </FeatureCard>
</div>

<!--
Freezing BatchNorm and avoiding geometric distortion are crucial when adapting pretrained OCR models on ~3.8k prescription crops.
-->
---
layout: media-frame
eyebrow: 04 · Throughput Benchmark
title: Fine-tuning Speed
subtitle: Per-epoch latency (batch size 64) and total 40-epoch runtime across M4 Pro CPU, MPS, Colab TPU v5e-1, and TPU VM v6e-1
image: /assets/images/fig3_backend_speedup.png
lightBg: true
---

<!--
Colab TPU v5e-1 hits 6.75 min (6.5x faster than M4 Pro MPS); TPU VM v6e-1 finishes 40 epochs in 4.16 min (10.6x faster, ~946.8x vs CPU fp32).
-->
---
layout: media-frame
eyebrow: 04 · Convergence
title: Fine-tuning Progress
subtitle: Validation CER and Normalized Exact Match curves across backends vs. zero-shot baseline
image: /assets/images/fig4_finetuning_convergence.png
lightBg: true
---

<!--
All three accelerated backends converge cleanly to ~11-12% validation CER and ~61-63% validation Normalized Exact Match.
-->
---
layout: media-frame
eyebrow: 04 · Split Generalization
title: "Fine-Tuning Performance: Final CER and Normalized Exact Match"
subtitle: Across Train (n=3,794), Validation (n=669), and Held-Out Test (n=1,115) splits
image: /assets/images/fig5_split_generalization.png
lightBg: true
---

<!--
Fine-tuning consistently beats the zero-shot baseline across every split, with strongest gains on held-out test exact match.
-->
---
layout: default-dark
eyebrow: 04 · Final Test Results
title: "Empirical Results: Pretrained Baseline vs. Fine-Tuned Performance"
subtitle: Evaluation on 1,115 held-out RxHandBD test crops using zero-shot baseline vs. CTC fine-tuned model (v5e-1 hybrid)
---

<div class="flex flex-col gap-5 h-full">
  <!-- 4 KPI tiles (zero violet: sky / green / amber) -->
  <div class="grid grid-cols-4 gap-4 flex-shrink-0">
    <MetricTile label="Character Error Rate (CER)" value="25.47%" delta="−9.01% vs zero-shot (34.48%)" accent="sky" />
    <MetricTile label="Raw Exact Match" value="37.58%" delta="+9.42% abs gain" accent="green" />
    <MetricTile label="Norm. Exact Match" value="46.91%" delta="+14.26% abs gain" accent="amber" />
    <MetricTile label="CPU Latency" value="52.59 ms" delta="19.01 img/sec (bs=32)" accent="sky" />
  </div>
  <!-- Clean dark comparison table -->
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] overflow-hidden flex-1 flex flex-col justify-between">
    <table class="deck-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Deployment / Footprint</th>
          <th class="text-right">Raw EM</th>
          <th class="text-right">Norm EM</th>
          <th class="text-right">CER ↓</th>
          <th class="text-right">Word Acc (1−WER) ↑</th>
          <th class="text-right">Latency / Crop</th>
          <th class="text-right">Throughput (N=1,115)</th>
        </tr>
      </thead>
      <tbody class="tabular-nums">
        <tr>
          <td class="font-medium text-white whitespace-nowrap">PP-OCRv6 Zero-Shot</td>
          <td class="text-[#9AA0A6] whitespace-nowrap">Local M4 Pro MPS (34.5M)</td>
          <td class="text-right font-mono whitespace-nowrap">28.16%</td>
          <td class="text-right font-mono whitespace-nowrap">32.65%</td>
          <td class="text-right font-mono whitespace-nowrap">34.48%</td>
          <td class="text-right font-mono whitespace-nowrap">28.94%</td>
          <td class="text-right font-mono whitespace-nowrap">6.67 ms</td>
          <td class="text-right font-mono whitespace-nowrap">150.0 img/s (7.43 s)</td>
        </tr>
        <tr>
          <td class="font-medium text-white whitespace-nowrap">Gemini-3.8-Flash Zero-Shot</td>
          <td class="text-[#9AA0A6] whitespace-nowrap">Cloud API (12 workers)</td>
          <td class="text-right font-mono text-white font-semibold whitespace-nowrap">37.85%</td>
          <td class="text-right font-mono whitespace-nowrap">43.77%</td>
          <td class="text-right font-mono text-[#F28B82] whitespace-nowrap">42.10%¹</td>
          <td class="text-right font-mono whitespace-nowrap">21.26%¹</td>
          <td class="text-right font-mono whitespace-nowrap">11,798.9 ms <span class="text-[#9AA0A6]">(p50 13.2s)</span></td>
          <td class="text-right font-mono whitespace-nowrap">1.01 img/s (1,104.9 s)</td>
        </tr>
        <tr class="highlight-row">
          <td class="font-semibold text-[#8AB4F8] whitespace-nowrap">PP-OCRv6 Fine-Tuned (v5e-1)</td>
          <td class="text-[#E8EAED] whitespace-nowrap">Local M4 Pro MPS (34.5M)</td>
          <td class="text-right font-mono text-white whitespace-nowrap">37.58%</td>
          <td class="text-right font-mono text-[#81C995] font-semibold whitespace-nowrap">46.91%</td>
          <td class="text-right font-mono text-[#81C995] font-semibold whitespace-nowrap">25.47%</td>
          <td class="text-right font-mono text-[#81C995] font-semibold whitespace-nowrap">42.36%</td>
          <td class="text-right font-mono text-white whitespace-nowrap">6.91 ms</td>
          <td class="text-right font-mono text-white whitespace-nowrap">144.8 img/s (7.70 s)</td>
        </tr>
      </tbody>
    </table>
    <div class="px-4 py-3 bg-[#0B0D0F] border-t border-[#282C34] text-[11px] leading-[1.45] text-[#9AA0A6]">
      Table 7: Post-training payoff on the Held-Out Test Set (N = 1,115) compared against zero-shot baselines.
      ¹ Includes one hard crop (<em class="text-[#9AA0A6]">Naproxen</em>) where <code class="text-[#9AA0A6]">gemini-3.8-flash</code> entered an unbounded reasoning loop even at <code class="text-[#9AA0A6]">max_output_tokens=8192</code>.
    </div>
  </div>
</div>

<!--
A 34.5M fine-tuned PP-OCRv6 model beats both its zero-shot baseline and Gemini-3.8-Flash zero-shot on Norm EM (46.91%), CER (25.47%), and Word Acc (42.36%), while running ~1,700x faster per crop locally.
-->