---
layout: split-two
eyebrow: Summary
title: Conclusion
ratio: 48-52
---

<div class="space-y-4 h-full flex flex-col justify-center">
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#8AB4F8] p-5">
    <div class="text-[18px] font-semibold text-[#8AB4F8] mb-2.5">Engineering Lessons</div>
    <p class="text-[13.5px] leading-[1.55] text-[#E8EAED] m-0 mb-3">
      The successful mapping and strict numerical parity verification of all <strong class="text-white">161 parameter tensors</strong> demonstrate that production-grade OCR inference can be rigorously ported to PyTorch and compatible with TPU.
    </p>
    <p class="text-[13.5px] leading-[1.55] text-[#E8EAED] m-0">
      Domain fine-tuning achieved a substantial gain, reducing Character Error Rate by <strong class="text-[#81C995]">9.01 percentage points</strong> (34.48% → 25.47% on held-out test).
    </p>
  </div>
  <div class="rounded-[14px] bg-[#1A1111] border border-[#F28B82]/35 border-t-2 border-t-[#F28B82] p-5">
    <div class="text-[16px] font-semibold text-[#F28B82] mb-1">Clinical Limitations</div>
    <div class="font-mono text-[38px] font-semibold text-[#F28B82] leading-none tabular-nums my-2">~57%</div>
    <div class="text-[13px] font-semibold text-white mb-2">Word Error Rate (WER)</div>
    <p class="text-[12.5px] leading-[1.5] text-[#E8EAED] m-0">
      In a medical context, character substitutions can critically alter drug names and dosages — emphasizing that this recognizer remains a <strong class="text-white">research benchmark</strong>, not an autonomous clinical system.
    </p>
  </div>
</div>

<template #right>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-6 h-full flex flex-col justify-between">
    <div>
      <div class="flex items-center justify-between mb-3">
        <h3 class="text-[24px] font-semibold text-white m-0 tracking-[-0.02em]">OCRtorch</h3>
        <div class="flex items-center gap-1.5">
          <StageBadge tone="amber">PyTorch 2.10+</StageBadge>
          <StageBadge tone="green">40/40 Parity</StageBadge>
          <StageBadge tone="sky">TorchTPU</StageBadge>
        </div>
      </div>
      <p class="text-[13px] leading-[1.52] text-[#9AA0A6] mb-4 m-0">
        Modular PyTorch implementation of <strong class="text-white">PP-OCRv6</strong> (<code class="text-[#8AB4F8]">PP_OCRv6MediumRec</code>) with verified parity against Paddle reference weights, reproducible preprocessing, CTC fine-tuning with early stopping, and static-shape execution across CPU, Apple Silicon MPS, and Cloud TPUs.
      </p>
      <div class="font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#9AA0A6] mb-2.5">Key Capabilities</div>
      <ul class="space-y-2.5 text-[12.5px] leading-[1.48] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
        <li><strong class="text-white">Exact reference parity:</strong> Aligns tensor layouts, asymmetric even-kernel padding, valid-window pooling, and epsilons across 16 intermediate stages.</li>
        <li><strong class="text-white">Multi-backend training:</strong> Same PyTorch model and loop on CPU, MPS (CPU fallback for <code>nn.CTCLoss</code>), and Cloud TPUs (<code>torch.device("tpu")</code>).</li>
        <li><strong class="text-white">Static-shape pipeline:</strong> Pads batches to <code>[B, 3, 48, 320]</code> with <code>input_lengths = 40</code> for XLA and <code>torch.compile</code> compatibility.</li>
        <li><strong class="text-white">CLI tooling:</strong> <code>ocrtorch-convert</code>, <code>ocrtorch-train</code>, <code>ocrtorch-evaluate</code>, and Colab TPU orchestration.</li>
      </ul>
    </div>
    <div class="mt-5 pt-4 border-t border-[#282C34] flex items-center justify-between">
      <a href="https://github.com/ghif/ocrtorch" target="_blank" rel="noopener" class="font-mono text-[15px] font-medium text-[#8AB4F8]">
        github.com/ghif/ocrtorch ↗
      </a>
      <span class="font-mono text-[11px] text-[#9AA0A6]">Open Source · Python 3.11+</span>
    </div>
  </div>
</template>

<!--
Takeaway: Native TorchTPU brings massive training speedups and strict parity, while 57.64% WER reminds us clinical safety still requires human-in-the-loop and lexical grounding.
-->
---
layout: closing
---

<div class="flex items-center gap-3">
  <span class="w-8 h-8 rounded-[8px] bg-[#111315] border border-[#282C34] flex items-center justify-center font-mono text-[12px] text-[#8AB4F8]">@</span>
  <a href="mailto:mghifary@gmail.com" class="text-[#E8EAED] border-[#3C4043] hover:text-[#8AB4F8]">mghifary@gmail.com</a>
</div>

<div class="flex items-center gap-3">
  <span class="w-8 h-8 rounded-[8px] bg-[#111315] border border-[#282C34] flex items-center justify-center font-mono text-[11px] text-[#8AB4F8]">in</span>
  <a href="https://www.linkedin.com/in/muhammad-ghifary-75056722/" target="_blank" rel="noopener" class="text-[#E8EAED] border-[#3C4043] hover:text-[#8AB4F8]">linkedin.com/in/muhammad-ghifary-75056722</a>
</div>

<div class="flex items-center gap-3">
  <span class="w-8 h-8 rounded-[8px] bg-[#111315] border border-[#282C34] flex items-center justify-center font-mono text-[11px] text-[#8AB4F8]">X</span>
  <a href="https://x.com/MuhammadGhifary" target="_blank" rel="noopener" class="text-[#E8EAED] border-[#3C4043] hover:text-[#8AB4F8]">@MuhammadGhifary</a>
</div>

<!--
Thank you! Happy to take questions about TorchTPU, PP-OCRv6 parity, or clinical handwriting benchmarks.
-->