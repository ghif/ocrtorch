<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  index: string
  accent?: 'sky' | 'green' | 'amber' | 'rose' | 'blue' | 'yellow' | 'red'
}>()

const toneColor = computed(() => {
  switch (props.accent) {
    case 'green': return '#81C995'
    case 'amber':
    case 'yellow': return '#FDD663'
    case 'rose':
    case 'red': return '#F28B82'
    default: return '#8AB4F8'
  }
})

const glowColor = computed(() => {
  switch (props.accent) {
    case 'green': return '#34A853'
    case 'amber':
    case 'yellow': return '#FBBC04'
    case 'rose':
    case 'red': return '#EA4335'
    default: return '#4285F4'
  }
})
</script>

<template>
  <div class="relative bg-black text-white h-full w-full flex flex-col justify-between px-16 py-14 font-sans overflow-hidden">
    <!-- Subtle dot texture -->
    <div class="pointer-events-none absolute inset-0 opacity-[0.1]"
         style="background-image: radial-gradient(#3C4043 1px, transparent 1px); background-size: 40px 40px;" />

    <!-- Subtle tinted corner glow -->
    <div class="pointer-events-none absolute -right-28 -top-28 w-[520px] h-[520px] rounded-full opacity-[0.1]"
         :style="{ background: `radial-gradient(circle, ${glowColor} 0%, transparent 70%)` }" />

    <!-- Top row -->
    <div class="relative z-10 flex items-start justify-between">
      <div class="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#111315] border border-[#282C34] font-mono text-[10.5px] uppercase tracking-[0.16em] text-[#9AA0A6]">
        <span class="w-1.5 h-1.5 rounded-full" :style="{ backgroundColor: glowColor }" />
        Section {{ index }}
      </div>
      <div class="font-mono text-[112px] leading-none font-bold tracking-[-0.04em] tabular-nums opacity-95"
           :style="{ color: toneColor }">
        {{ index }}
      </div>
    </div>

    <!-- Bottom-left section title -->
    <div class="relative z-10 max-w-[940px] pb-8">
      <h1 class="text-[56px] leading-[1.06] font-bold tracking-[-0.03em] text-white m-0">
        <slot />
      </h1>
      <div class="mt-8 flex items-center gap-3">
        <div class="h-[3px] w-32 rounded-full" :style="{ backgroundColor: glowColor }" />
        <div class="google-bar w-20 opacity-80"><span /><span /><span /><span /></div>
      </div>
    </div>
  </div>
</template>
