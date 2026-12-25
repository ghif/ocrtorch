---
layout: section-divider
index: '01'
accent: sky
---

Why Go Efficient?

<!--
Section 01: Despite ever-stronger frontier LLMs and LRMs, efficiency drives real-world deployment.
-->
---
layout: default-dark
eyebrow: 01 · Frontier Landscape
title: AI Foundation Models are Getting More Powerful
subtitle: From LLM to Large Reasoning Models (LRM)
source: https://artificialanalysis.ai/leaderboards/models
---

<div class="grid grid-cols-2 gap-5 h-full items-stretch">
  <div class="rounded-[14px] bg-white border border-[#282C34] p-2 flex items-center justify-center overflow-hidden min-h-0">
    <img src="/assets/images/left-leaderboard.png" alt="Frontier leaderboard (left)" class="max-w-full max-h-full object-contain rounded-[6px]" />
  </div>
  <div class="rounded-[14px] bg-white border border-[#282C34] p-2 flex items-center justify-center overflow-hidden min-h-0">
    <img src="/assets/images/right-leaderboard.png" alt="Frontier leaderboard (right)" class="max-w-full max-h-full object-contain rounded-[6px]" />
  </div>
</div>

<!--
Frontier intelligence scores continue climbing steeply across both proprietary and open-weight reasoning models.
-->
---
layout: media-frame
eyebrow: 01 · Systems Shift
title: Era of Agentic AI
subtitle: Shifting from building model / agent brain to agent harness — anything beyond the model that turns it into a working AI agent
image: /assets/images/agentic-ai.png
lightBg: true
---

<!--
In agentic systems, the model sits inside a harness of memory, tools, planning, and environment loops — multiplying call counts and latency pressure.
-->
---
layout: media-frame
eyebrow: 01 · Efficiency Frontier
title: Faster, Better, Cheaper Foundation Models
subtitle: Artificial Analysis Intelligence Index vs. Cost per Task (log scale)
image: /assets/images/intelligence-vs-cost.png
lightBg: true
---

<!--
The Pareto frontier is shifting rapidly toward dramatically lower cost per task at equal or higher intelligence.
-->
---
layout: default-dark
eyebrow: 01 · Motivation
title: Why do we need efficient AI solutions?
subtitle: Three practical constraints pushing teams toward specialized, compute-efficient models
---

<div class="grid grid-cols-3 gap-6 mt-6 h-[340px]">
  <FeatureCard index="01." title="Cost" accent="sky">
    <template #icon>
      <span class="w-8 h-8 rounded-[8px] bg-[#8AB4F8]/12 border border-[#8AB4F8]/25 flex items-center justify-center text-[#8AB4F8] font-mono text-[15px] font-semibold">$</span>
    </template>
    <p>High computational demands drive exponential infrastructure expenses during both training and inference.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-2 border-t border-[#282C34]">Every extra millisecond or token scales directly with clinical volume.</p>
  </FeatureCard>
  <FeatureCard index="02." title="Latency" accent="green">
    <template #icon>
      <span class="w-8 h-8 rounded-[8px] bg-[#81C995]/12 border border-[#81C995]/25 flex items-center justify-center text-[#81C995] font-mono text-[14px]">⚡</span>
    </template>
    <p>Real-time applications demand ultra-low response times that unoptimized large models cannot sustain.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-2 border-t border-[#282C34]">Point-of-care workflows expect tens of milliseconds, not multi-second waits.</p>
  </FeatureCard>
  <FeatureCard index="03." title="Chip Scarcity" accent="amber">
    <template #icon>
      <span class="w-8 h-8 rounded-[8px] bg-[#FDD663]/12 border border-[#FDD663]/25 flex items-center justify-center text-[#FDD663] font-mono text-[13px]">#</span>
    </template>
    <p>GPU, TPU, and memory shortages across industries constrain access to frontier clusters.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-2 border-t border-[#282C34]">CPU and commodity accelerator shortages are emerging as well.</p>
  </FeatureCard>
</div>

<!--
Cost, latency, and hardware scarcity make efficiency a first-order engineering requirement rather than a nice-to-have.
-->
---
layout: media-frame
eyebrow: 01 · Specialization
title: Back to “small” world
subtitle: Specialist Decision Models vs. Generative LLMs
image: /assets/images/small-world-models.png
---

<!--
Task-specific models can deliver dramatic savings in cost and latency when you don't need open-ended autoregressive generation.
-->