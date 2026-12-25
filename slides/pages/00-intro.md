---
layout: hero-cover
event: DevFest Bali 2026
date: Nov 2026
author: Muhammad Ghifary, Ph.D.
role: Google Developer Expert AI/ML
---

Smaller Is Better: Unleashing TorchTPU<br />for Fast, Compact OCR Fine-Tuning

<!--
Welcome everyone to DevFest Bali 2026! Today we walk through running native PyTorch on Cloud TPUs via TorchTPU, applied to efficient clinical handwriting OCR fine-tuning.
-->
---
layout: split-two
eyebrow: Speaker
title: About Me
ratio: 45-55
---

<div class="space-y-4">
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5">
    <div class="font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#8AB4F8] mb-2">Current Role</div>
    <ul class="space-y-1.5 text-[14px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
      <li>Technology Strategy &amp; Transformation — <strong>Bit.Health</strong></li>
      <li>AI Technical Architecture &amp; Readiness Specialist — <strong>OUCRU</strong></li>
    </ul>
  </div>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5">
    <div class="font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#81C995] mb-2">Past Experience</div>
    <ul class="space-y-1.5 text-[14px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#81C995]">
      <li>CTO — INA Digital Edu / GovTech Edu</li>
      <li>Senior Vice President — Bank Rakyat Indonesia</li>
      <li>Head of AI — Bukalapak</li>
      <li>AI Research Scientist / Engineer — Weta Digital</li>
    </ul>
  </div>
  <!-- <div class="rounded-[14px] bg-[#111315] border border-[#282C34] p-5">
    <div class="font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#FDD663] mb-2">Education</div>
    <ul class="space-y-1.5 text-[14px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#FDD663]">
      <li>Ph.D. — Victoria University of Wellington, NZ</li>
      <li>Undergraduate, Master — ITB</li>
    </ul>
  </div> -->
</div>

<template #right>
  <div class="h-full flex items-center justify-center rounded-[14px] bg-[#0B0D0F] border border-[#282C34] p-2 overflow-hidden">
    <img src="/assets/images/about-me-cards.png" alt="IMDb credits and US11410370B1 patent" class="max-h-full max-w-full object-contain rounded-[6px]" />
  </div>
</template>

<!--
Brief background spanning visual effects R&D at Weta Digital, industry leadership at Bukalapak/BRI/GovTech Edu, and current work in healthcare AI.
-->
---
layout: media-frame
hideHeader: true
video: /assets/video/fdls_v2.mp4
poster: /assets/images/fdls-paper.png
---

<!--
Prior applied deep learning work at Weta Digital / Unity on controllable and retargetable facial performance animation.
-->
---
layout: default-dark
eyebrow: Agenda
title: Overview
---

<div class="grid grid-cols-4 gap-8 mt-14">
  <SectionIndex index="01" title="Why Go Efficient?" caption="Smaller still matters in an era of massive reasoning models" accent="blue" />
  <SectionIndex index="02" title="TorchTPU" caption="Modern native PyTorch framework for AI makers on Cloud TPUs" accent="green" />
  <SectionIndex index="03" title="Efficient Modern OCR" caption="Strong clinical OCR through compact visual-sequence architecture" accent="yellow" />
  <SectionIndex index="04" title="Finetuning Strategy" caption="Strict parity, CTC recipe, and multi-backend speedup benchmarks" accent="red" />
</div>

<!--
Four parts: why efficiency still matters, TorchTPU ecosystem, modern specialized OCR, and end-to-end fine-tuning results.
-->