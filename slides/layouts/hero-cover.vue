<script setup lang="ts">
defineProps<{
  event?: string
  date?: string
  author?: string
  role?: string
}>()
</script>

<template>
  <div class="relative bg-black text-white h-full w-full overflow-hidden flex flex-col justify-between px-16 py-12 font-sans">
    <!-- Subtle Google I/O / DevFest dot-matrix texture -->
    <div class="pointer-events-none absolute inset-0 opacity-[0.14]"
         style="background-image: radial-gradient(#3C4043 1px, transparent 1px); background-size: 36px 36px;" />

    <!-- Subtle radial blue depth glow -->
    <div class="pointer-events-none absolute -top-40 -right-24 w-[560px] h-[560px] rounded-full opacity-[0.09]"
         style="background: radial-gradient(circle, #4285F4 0%, transparent 70%);" />

    <!-- Left-edge vertical 4-color Google signature rail -->
    <div class="pointer-events-none google-bar-vertical absolute left-0 top-1/2 -translate-y-1/2 h-44 rounded-r-full" />

    <!-- Vertical date rail -->
    <div class="absolute left-6 bottom-12 text-[10px] font-mono tracking-[0.22em] uppercase text-[#5F6368]"
         style="writing-mode: vertical-rl; transform: rotate(180deg);">
      {{ date || 'Nov 2026' }}
    </div>

    <!-- Top row: DevFest event pill with 4 Google dots -->
    <div class="relative z-10 flex items-center justify-end">
      <div v-if="event" class="inline-flex items-center gap-2.5 px-4 py-1.5 rounded-full bg-[#111315] border border-[#282C34] text-[12.5px] font-medium text-[#E8EAED]">
        <span class="inline-flex items-center gap-1">
          <span class="w-1.5 h-1.5 rounded-full bg-[#4285F4]" />
          <span class="w-1.5 h-1.5 rounded-full bg-[#EA4335]" />
          <span class="w-1.5 h-1.5 rounded-full bg-[#FBBC04]" />
          <span class="w-1.5 h-1.5 rounded-full bg-[#34A853]" />
        </span>
        <span>{{ event }}</span>
      </div>
    </div>

    <!-- Center hero title -->
    <div class="relative z-10 max-w-[1000px] my-auto">
      <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#8AB4F8]/10 border border-[#8AB4F8]/25 font-mono text-[10.5px] uppercase tracking-[0.16em] text-[#8AB4F8] mb-6">
        Technical Talk · PyTorch &amp; Cloud TPU
      </div>
      <h1 class="text-[48px] leading-[1.08] font-bold tracking-[-0.03em] text-white m-0">
        <slot />
      </h1>
      <div class="google-bar w-56 mt-8"><span /><span /><span /><span /></div>
    </div>

    <!-- Bottom author block -->
    <div class="relative z-10 flex items-end justify-between border-t border-[#282C34] pt-6">
      <div class="text-[12px] font-mono text-[#9AA0A6] tracking-[0.03em]">
        PP-OCRv6 · RxHandBD · TorchTPU v5e-1 / v6e-1
      </div>
      <div class="text-right">
        <div class="text-[17px] font-semibold text-white tracking-[-0.01em]">
          {{ author || 'Muhammad Ghifary, Ph.D.' }}
        </div>
        <div class="text-[12.5px] text-[#9AA0A6] mt-0.5">
          {{ role || 'Google Developer Expert AI/ML' }}
        </div>
      </div>
    </div>
  </div>
</template>
