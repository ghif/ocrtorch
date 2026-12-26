---
layout: default-dark
eyebrow: Summary
title: Conclusion
---

<div class="flex flex-col gap-4 h-full">
  <!-- Core Thesis Banner -->
  <div class="rounded-[14px] bg-[#11151B] border border-[#4285F4]/45 border-l-4 border-l-[#4285F4] px-5 py-3.5 flex items-center justify-between gap-6 flex-shrink-0">
    <div>
      <div class="font-mono text-[10px] uppercase tracking-[0.14em] text-[#8AB4F8] font-semibold mb-1">Key Takeaway · Smaller Is Better</div>
      <div class="text-[14.5px] leading-[1.4] text-white font-medium">
        Smaller, specialist models still matter — in focused settings, a fine-tuned compact model can run <span class="text-[#81C995] font-semibold">faster and more accurately</span> than general frontier models.
      </div>
    </div>
    <div class="flex items-center gap-3 flex-shrink-0 font-mono text-[11px] tabular-nums">
      <div class="rounded-[10px] bg-[#0B0D0F] border border-[#282C34] px-3 py-1.5 text-center">
        <div class="text-[#8AB4F8] font-bold text-[14px] leading-tight">25.47%</div>
        <div class="text-[#9AA0A6] text-[9.5px]">CER vs 42.10%</div>
      </div>
      <div class="rounded-[10px] bg-[#0B0D0F] border border-[#282C34] px-3 py-1.5 text-center">
        <div class="text-[#81C995] font-bold text-[14px] leading-tight">46.91%</div>
        <div class="text-[#9AA0A6] text-[9.5px]">Norm EM vs 43.77%</div>
      </div>
      <div class="rounded-[10px] bg-[#0B0D0F] border border-[#282C34] px-3 py-1.5 text-center">
        <div class="text-[#FDD663] font-bold text-[14px] leading-tight">~1,700×</div>
        <div class="text-[#9AA0A6] text-[9.5px]">faster per crop</div>
      </div>
    </div>
  </div>
  <!-- Two-Column Summary -->
  <div class="grid grid-cols-[48fr_52fr] gap-5 flex-1 min-h-0">
    <div class="flex flex-col gap-3.5 min-h-0">
      <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#8AB4F8] p-4 flex-1 flex flex-col justify-center">
        <div class="text-[16px] font-semibold text-[#8AB4F8] mb-2">Engineering Lessons</div>
        <p class="text-[12.5px] leading-[1.5] text-[#E8EAED] m-0 mb-2">
          Strict numerical parity across all <strong class="text-white">161 parameter tensors</strong> shows production OCR can be rigorously ported to PyTorch and trained on TPU.
        </p>
        <p class="text-[12.5px] leading-[1.5] text-[#E8EAED] m-0">
          Domain fine-tuning lowered Character Error Rate by <strong class="text-[#81C995]">9.01 points</strong> (34.48% → 25.47% on held-out test).
        </p>
      </div>
      <div class="rounded-[14px] bg-[#1A1111] border border-[#F28B82]/35 border-t-2 border-t-[#F28B82] p-4 flex-1 flex flex-col justify-center">
        <div class="flex items-baseline justify-between mb-1">
          <div class="text-[15px] font-semibold text-[#F28B82]">Clinical Limitations</div>
          <div class="font-mono text-[26px] font-semibold text-[#F28B82] leading-none tabular-nums">~57% <span class="text-[11px] font-medium text-white">WER</span></div>
        </div>
        <p class="text-[12px] leading-[1.48] text-[#E8EAED] m-0 mt-1.5">
          In a medical context, character substitutions can critically alter drug names and dosages — emphasizing that this recognizer remains a <strong class="text-white">research benchmark</strong>, not an autonomous clinical system.
        </p>
      </div>
    </div>
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5 flex flex-col justify-between min-h-0">
      <div>
        <div class="flex items-center justify-between mb-2.5">
          <h3 class="text-[21px] font-semibold text-white m-0 tracking-[-0.02em]">OCRtorch</h3>
          <div class="flex items-center gap-1.5">
            <StageBadge tone="amber">PyTorch 2.10+</StageBadge>
            <StageBadge tone="green">40/40 Parity</StageBadge>
            <StageBadge tone="sky">TorchTPU</StageBadge>
          </div>
        </div>
        <p class="text-[12px] leading-[1.48] text-[#9AA0A6] mb-3 m-0">
          Modular PyTorch implementation of <strong class="text-white">PP-OCRv6</strong> (<code class="text-[#8AB4F8]">PP_OCRv6MediumRec</code>) with verified parity against Paddle reference weights, CTC fine-tuning with early stopping, and static-shape execution across CPU, MPS, and Cloud TPUs.
        </p>
        <div class="font-mono text-[10px] uppercase tracking-[0.14em] text-[#9AA0A6] mb-2">Key Capabilities</div>
        <ul class="space-y-2 text-[12px] leading-[1.45] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
          <li><strong class="text-white">Exact reference parity:</strong> Aligns layouts, asymmetric padding, pooling, and epsilons across 16 stages.</li>
          <li><strong class="text-white">Multi-backend training:</strong> Same loop on CPU, MPS (CPU fallback for <code>nn.CTCLoss</code>), and TPUs (<code>torch.device("tpu")</code>).</li>
          <li><strong class="text-white">Static-shape pipeline:</strong> Pads batches to <code>[B, 3, 48, 320]</code> with <code>input_lengths = 40</code> for XLA &amp; <code>torch.compile</code>.</li>
          <li><strong class="text-white">CLI tooling:</strong> <code>ocrtorch-convert</code>, <code>ocrtorch-train</code>, <code>ocrtorch-evaluate</code>, and Colab TPU helpers.</li>
        </ul>
      </div>
      <div class="mt-3 pt-3 border-t border-[#282C34] flex items-center justify-between">
        <a href="https://github.com/ghif/ocrtorch" target="_blank" rel="noopener" class="font-mono text-[14px] font-medium text-[#8AB4F8]">
          github.com/ghif/ocrtorch ↗
        </a>
        <span class="font-mono text-[11px] text-[#9AA0A6]">Open Source · Python 3.11+</span>
      </div>
    </div>
  </div>
</div>

<!--
Core takeaway: Smaller, specialist models still matter — a fine-tuned 34.5M model beats Gemini-3.8-Flash zero-shot on CER and Norm EM at ~1,700× lower latency locally. Native TorchTPU delivers strict parity and massive training speedups, while ~57% WER reminds us clinical safety still requires human-in-the-loop and lexical grounding.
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