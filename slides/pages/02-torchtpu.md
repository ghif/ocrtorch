---
layout: section-divider
index: '02'
accent: green
---

TorchTPU

<!--
Section 02: Native PyTorch on Google Cloud TPUs — architecture, ecosystem, and getting started.
-->
---
layout: default-dark
eyebrow: 02 · Talent Roles
title: 3 Archetypes of Modern AI Talents
subtitle: Where model customization and fine-tuning sit in today's AI engineering stack
---

<div class="grid grid-cols-3 gap-6 mt-5 h-[360px]">
  <FeatureCard index="01 · User" title="AI Taker" accent="neutral">
    <p>Use publicly available AI models and solutions, with little or no customization.</p>
    <div class="pt-3 mt-3 border-t border-[#282C34]">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#9AA0A6] mb-2">Examples</div>
      <ul class="space-y-1.5 text-[12.5px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#5F6368]">
        <li>Sales experts, auditors, lawyers using Gemini</li>
        <li>Software engineers using Gemini Code Assist</li>
      </ul>
    </div>
  </FeatureCard>
  <FeatureCard index="02 · Adopter" title="AI Shaper" accent="sky">
    <p>Build products or solutions using AI models to address specific use cases.</p>
    <div class="pt-3 mt-3 border-t border-[#282C34]">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#9AA0A6] mb-2">Examples</div>
      <ul class="space-y-1.5 text-[12.5px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
        <li>Tech teams conducting context engineering</li>
        <li>Designing and implementing an agentic system</li>
      </ul>
    </div>
  </FeatureCard>
  <FeatureCard index="03 · Creator" title="AI Maker" badge="Key Focus" accent="green" highlight>
    <p class="text-[#E8EAED]">Model Builder: Develop, fine-tune, and post-train AI foundation models for both general- and special-purpose needs.</p>
    <div class="pt-3 mt-3 border-t border-[#81C995]/25">
      <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#81C995] mb-2">Examples</div>
      <ul class="space-y-1.5 text-[12.5px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#81C995]">
        <li>OpenAI builds GPT</li>
        <li>Google builds Gemini</li>
        <li>Alibaba Cloud builds Qwen</li>
      </ul>
    </div>
  </FeatureCard>
</div>

<!--
This talk focuses on the AI Maker archetype — engineers who fine-tune and post-train models directly.
-->
---
layout: media-frame
eyebrow: 02 · Maker Toolkit
title: Tools for AI Maker
subtitle: Frameworks and accelerators from Theano &amp; Caffe to PyTorch, JAX, MLX, GPU, and TPU
image: /assets/images/tools-ai-maker.png
---

<!--
Modern AI makers combine ergonomic frameworks like PyTorch and JAX with specialized matrix accelerators.
-->
---
layout: default-dark
eyebrow: 02 · Hardware
title: Tensor Processing Units (TPUs)
subtitle: Google's custom-developed ASICs from v1 (2015) to Ironwood v7 (2025)
---

<div class="flex flex-col gap-4 h-full">
  <div class="flex-1 min-h-0 rounded-[14px] bg-white border border-[#282C34] p-2 flex items-center justify-center overflow-hidden">
    <img src="/assets/images/tpu-evolution.png" alt="Google TPU evolution 2015 to 2025" class="max-w-full max-h-full object-contain" />
  </div>
  <div class="grid grid-cols-2 gap-5 flex-shrink-0">
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#8AB4F8] p-4">
      <div class="font-mono text-[11px] uppercase tracking-[0.12em] text-[#8AB4F8] mb-1.5">Google's custom-developed ASICs designed to</div>
      <ul class="space-y-1 text-[12.5px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#8AB4F8]">
        <li>Accelerate ML workloads architected around deep learning primitives</li>
        <li>Prioritize high-throughput matrix multiplications and low-latency interconnects</li>
      </ul>
    </div>
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#81C995] p-4">
      <div class="font-mono text-[11px] uppercase tracking-[0.12em] text-[#81C995] mb-1.5">Key Architectural Pillars</div>
      <ul class="space-y-1 text-[12.5px] text-[#E8EAED] pl-4 m-0 list-disc marker:text-[#81C995]">
        <li><strong>Systolic Array &amp; MXU:</strong> Minimize memory access during matrix multiplications</li>
        <li><strong>Optical Circuit Switching (OCS):</strong> Starting with TPU v4, dynamically reconfigure 3D Torus topology around faults</li>
      </ul>
    </div>
  </div>
</div>

<!--
TPUs evolved from inference-only v1 ASICs into massive Ironwood v7 pods interconnected via optical circuit switching.
-->
---
layout: media-frame
eyebrow: 02 · Architecture
title: GPU vs TPU
subtitle: Many small general-purpose calculators vs. few large specialized matrix engines
image: /assets/images/gpu-vs-tpu-arch.png
---

<!--
Structural comparison: GPUs pack many SMs with CUDA/Tensor cores; TPUs pair giant MXU systolic arrays with large on-chip VMEM and direct ICI links.
-->
---
layout: media-frame
eyebrow: 02 · Analogy
title: GPU vs TPU — The Bali Warung Analogy
subtitle: "Warung A: Pasar Malam Nasi Campur (GPU) vs. Warung B: Sate Lilit Factory (TPU)"
image: /assets/images/gpu-vs-tpu-bali.png
---

<!--
GPUs excel at diverse parallel tasks like a bustling Balinese Pasar Malam; TPUs excel at massive uniform matrix multiplications like a synchronized Sate Lilit assembly line.
-->
---
layout: media-frame
eyebrow: 02 · Ecosystem
title: PyTorch Ecosystem
image: /assets/images/pytorch-ecosystem.png
source: https://landscape.pytorch.org/?group=pytorch-ecosystem&view-mode=grid
lightBg: true
---

<!--
PyTorch dominates open-source research and production tooling, which is why native TPU support unlocks massive leverage.
-->
---
layout: media-frame
eyebrow: 02 · Announcement
title: "TorchTPU is now open source: Run native PyTorch on TPUs"
image: /assets/images/torchtpu-blog.png
lightBg: true
---

<!--
TorchTPU makes Google Cloud TPUs a first-class native PyTorch backend alongside CUDA and CPU.
-->
---
layout: default-dark
eyebrow: 02 · Open-Source Stack
title: The Open-Source PyTorch on TPU Stack
subtitle: Four foundational launches powering native PyTorch development, serving, training, and autonomous engineering on TPUs
---

<div class="grid grid-cols-4 gap-5 mt-5 h-[360px]">
  <FeatureCard index="01" title="Native Foundation" badge="TorchTPU" accent="sky">
    <p>Native <code>torch.device("tpu")</code> support with Deferred / Fuse eager execution, <code>torch.compile</code>, and Pallas ops.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-3 mt-auto border-t border-[#282C34]">Single-codebase portability across CPU, MPS, CUDA, and TPU.</p>
  </FeatureCard>
  <FeatureCard index="02" title="Inference & Serving" badge="vLLM & SGLang" accent="green">
    <p>Native PyTorch engines with TPU sync, zero-copy KV transfer, and <code>llm-d</code> / <code>t0</code> routing.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-3 mt-auto border-t border-[#282C34]">High-throughput serving with familiar open-source stacks.</p>
  </FeatureCard>
  <FeatureCard index="03" title="Pre- & Post-Training" badge="TorchTitan + VeRL" accent="amber">
    <p>Simple FSDP, full-step Graph Trainer, Pallas kernels, and up to 8,192-chip scaling.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-3 mt-auto border-t border-[#282C34]">Production distributed training without rewriting models in JAX.</p>
  </FeatureCard>
  <FeatureCard index="04" title="Autonomous Developer UX" badge="TPU Agent Suite" accent="sky">
    <p>Multi-harness agents for model onboarding, Pallas kernels, and XProf tuning.</p>
    <p class="text-[#9AA0A6] text-[12px] pt-3 mt-auto border-t border-[#282C34]">Accelerated profiling and migration workflows.</p>
  </FeatureCard>
</div>

<!--
TorchTPU isn't just a device plugin — it brings the full serving, training, and developer tooling stack.
-->
---
layout: split-two
eyebrow: 02 · Developer Experience
title: "Usability & Ecosystem: Seamless Migration to TPU"
subtitle: Minimal code diff from standard GPU PyTorch to native TorchTPU
ratio: 60-40
---

<CodeCompare>
<template #left>
<TerminalBlock label="Before · GPU Standard" tag="CUDA / NCCL" accent="amber">

```python
import torch
import torch.distributed as dist

device = torch.device("cuda")
dist.init_process_group(
  backend="nccl"
)
model = model.to(device)
x = x.to(device)
```

</TerminalBlock>
</template>
<template #right>
<TerminalBlock label="Now · With TorchTPU" tag="Autoloaded" accent="green">

```python
import torch
import torch.distributed as dist

device = torch.device("tpu")
dist.init_process_group(
  backend="tpu_dist"
)
model = model.to(device)
x = x.to(device)
```

</TerminalBlock>
</template>
<template #footer>
  <div class="space-y-3">
    <div class="rounded-[14px] bg-[#111315] border border-[#282C34] px-4 py-3 text-[12.5px] text-[#9AA0A6]">
      <span class="text-[#81C995] font-mono mr-2">✓</span>
      Or hardware-agnostic via <code class="text-white">torch.accelerator.current_accelerator()</code> &amp; HF Transformers v5 <code class="text-white">device_map="tpu"</code>.
    </div>
    <div class="rounded-[14px] bg-[#111315] border border-[#81C995]/30 px-4 py-3 text-[12.5px] text-[#E8EAED]">
      <span class="text-[#81C995] font-mono mr-2">✓</span>
      Pure-PyTorch <strong>MuseGlimmer 30B</strong> runs out-of-box at <strong>59% MFU</strong> (25.7K TPS prefill) on 1 TPU v7 chip.
    </div>
  </div>
</template>
</CodeCompare>

<template #right>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 border-t-[#8AB4F8] p-5 h-full flex flex-col justify-between">
    <div>
      <div class="font-mono text-[10.5px] uppercase tracking-[0.14em] text-[#8AB4F8] mb-2">Hugging Face Corpus Validation</div>
      <div class="text-[11.5px] text-[#9AA0A6] mb-4">Validated on TPU v5e / v6e / v7x</div>
    </div>
    <div class="space-y-4">
      <div>
        <div class="font-mono text-[30px] font-semibold text-white tabular-nums leading-none">4,917</div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-1">Models tested across 500+ distinct architecture families (LLMs, Vision, Audio, Diffusion)</div>
      </div>
      <div class="h-[1px] bg-[#282C34]" />
      <div>
        <div class="font-mono text-[28px] font-semibold text-[#81C995] tabular-nums leading-none">98%</div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-1">Tier-1 pass rate · 4,821 / 4,917 top-downloaded models run out of the box without crash</div>
      </div>
      <div class="h-[1px] bg-[#282C34]" />
      <div>
        <div class="font-mono text-[28px] font-semibold text-[#8AB4F8] tabular-nums leading-none">97%</div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-1">Numerical parity · 638 / 657 families match GPU perplexity (MSE); 95% SymInt dynamic pass rate</div>
      </div>
    </div>
    <div class="text-[11px] text-[#9AA0A6] pt-3 border-t border-[#282C34] mt-4">
      Validated families: Qwen, DeepSeek, Gemma, Llama, Mistral, FLUX, Whisper, Wav2Vec2, DinoV2, SigLIP, CLIP, ViT, BERT, T5.
    </div>
  </div>
</template>
<!--
The migration surface is literally changing "cuda"/"nccl" to "tpu"/"tpu_dist", backed by 98% pass rate across 4,917 Hugging Face models.
-->
---
layout: media-frame
eyebrow: 02 · Teaching Resources
title: Basic Deep Learning with PyTorch
image: /assets/images/if5281-repo.png
source: https://github.com/ghif/IF5281/tree/main/2024
lightBg: true
---

<!--
Course materials for hands-on PyTorch foundations at github.com/ghif/IF5281.
-->
---
layout: split-two
eyebrow: 02 · Hands-On Setup
title: Accessing TPU — Colab or TPU VM
subtitle: Two practical paths to spin up Cloud TPUs for TorchTPU training
ratio: 48-52
---

<TerminalBlock label="Colab CLI" tag="Quick Experiments" accent="sky">

```bash
colab new --session train-example --tpu v5e1

colab install --session train-example \
  gdown \
  jax==0.11.1 \
  jaxlib==0.11.1 \
  flax==0.12.9 \
  optax==0.2.8 \
  orbax-checkpoint==0.12.4

colab restart-kernel --session train-example

colab exec --session train-example \
  --file train_example.py \
  --timeout 1800

colab stop --session train-example
```

</TerminalBlock>

<template #right>
  <TerminalBlock label="TPU VM · gcloud" tag="Longer / Spot Jobs" accent="green">

```bash
gcloud compute instances create tpu-v6e-1-rnd \
  --zone=europe-west4-a \
  --machine-type=ct6e-standard-1t \
  --provisioning-model=FLEX_START \
  --request-valid-for-duration=2h \
  --max-run-duration=120h \
  --instance-termination-action=DELETE \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --maintenance-policy=TERMINATE \
  --disk=name=my-data-disk,device-name=data-disk,mode=rw,boot=no \
  --scopes=cloud-platform \
  --metadata-from-file=startup-script=startup.sh
```

  </TerminalBlock>
</template>

<!--
Use Colab CLI for fast reproducible v5e-1 runs, or Flex-Start TPU VMs via gcloud for dedicated v6e-1 jobs.
-->