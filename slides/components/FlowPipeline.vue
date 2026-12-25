<script setup lang="ts">
interface Step {
  index: string
  title: string
  desc: string
  detail?: string
  badge?: string
  accent?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'rose' | 'red'
}
defineProps<{ steps: Step[] }>()

const accentCore = (a?: string) => {
  switch (a) {
    case 'green': return 'border-t-[#34A853]'
    case 'amber':
    case 'yellow': return 'border-t-[#FBBC04]'
    case 'rose':
    case 'red': return 'border-t-[#EA4335]'
    default: return 'border-t-[#4285F4]'
  }
}

const accentText = (a?: string) => {
  switch (a) {
    case 'green': return 'text-[#81C995]'
    case 'amber':
    case 'yellow': return 'text-[#FDD663]'
    case 'rose':
    case 'red': return 'text-[#F28B82]'
    default: return 'text-[#8AB4F8]'
  }
}
</script>

<template>
  <div class="grid grid-cols-4 gap-4 items-stretch h-full py-2">
    <div v-for="(s, i) in steps" :key="s.index" class="relative flex flex-col">
      <div
        class="rounded-[14px] border border-t-2 p-5 flex flex-col flex-1 hover-m3"
        :class="[
          s.badge ? 'bg-[#15181D] border-[#FBBC04]/45 border-t-[#FBBC04]' : 'bg-[#111315] border-[#282C34]',
          !s.badge ? accentCore(s.accent) : '',
        ]"
      >
        <div class="flex items-center justify-between mb-4">
          <span class="font-mono text-[22px] font-bold tabular-nums"
                :class="s.badge ? 'text-[#FDD663]' : accentText(s.accent)">
            {{ s.index }}
          </span>
          <span v-if="s.badge" class="font-mono text-[9px] uppercase tracking-[0.1em] px-2.5 py-0.5 rounded-full bg-[#FBBC04]/15 text-[#FDD663] border border-[#FBBC04]/35 font-semibold">
            {{ s.badge }}
          </span>
        </div>
        <h3 class="text-[17px] leading-[1.2] font-semibold text-white mb-2.5 m-0">
          {{ s.title }}
        </h3>
        <p class="text-[12.5px] leading-[1.5] text-[#9AA0A6] m-0">
          {{ s.desc }}
        </p>
        <p v-if="s.detail" class="text-[12px] leading-[1.45] text-[#5F6368] mt-3 pt-3 border-t border-[#282C34] m-0">
          {{ s.detail }}
        </p>
      </div>
      <!-- Connector arrow -->
      <div v-if="i < steps.length - 1"
           class="pointer-events-none absolute -right-[13px] top-1/2 -translate-y-1/2 z-10 w-6 h-6 rounded-full bg-black border border-[#3C4043] flex items-center justify-center text-[#9AA0A6] text-[11px]">
        →
      </div>
    </div>
  </div>
</template>
