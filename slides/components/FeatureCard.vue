<script setup lang="ts">
defineProps<{
  index?: string
  title: string
  badge?: string
  accent?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'rose' | 'red' | 'neutral'
  highlight?: boolean
}>()

const topBorder = (accent?: string) => {
  switch (accent) {
    case 'sky':
    case 'blue': return 'border-t-[#4285F4]'
    case 'green': return 'border-t-[#34A853]'
    case 'amber':
    case 'yellow': return 'border-t-[#FBBC04]'
    case 'rose':
    case 'red': return 'border-t-[#EA4335]'
    default: return 'border-t-[#3C4043]'
  }
}

const textTone = (accent?: string) => {
  switch (accent) {
    case 'green': return 'text-[#81C995]'
    case 'amber':
    case 'yellow': return 'text-[#FDD663]'
    case 'rose':
    case 'red': return 'text-[#F28B82]'
    case 'neutral': return 'text-[#9AA0A6]'
    default: return 'text-[#8AB4F8]'
  }
}

const badgeTone = (accent?: string) => {
  switch (accent) {
    case 'green': return 'bg-[#34A853]/15 text-[#81C995] border-[#34A853]/35'
    case 'amber':
    case 'yellow': return 'bg-[#FBBC04]/12 text-[#FDD663] border-[#FBBC04]/35'
    case 'rose':
    case 'red': return 'bg-[#EA4335]/15 text-[#F28B82] border-[#EA4335]/35'
    case 'neutral': return 'bg-[#1E2228] text-[#9AA0A6] border-[#3C4043]'
    default: return 'bg-[#4285F4]/15 text-[#8AB4F8] border-[#4285F4]/35'
  }
}
</script>

<template>
  <div
    class="rounded-[14px] border border-t-2 p-5 flex flex-col h-full hover-m3"
    :class="[
      highlight ? 'bg-[#15181D] border-[#4285F4]/45' : 'bg-[#111315] border-[#282C34]',
      topBorder(accent),
    ]"
  >
    <div class="flex items-center justify-between gap-2 mb-3">
      <div class="flex items-center gap-2">
        <slot name="icon" />
        <span v-if="index" class="font-mono text-[12px] font-semibold tracking-[0.06em]" :class="textTone(accent)">
          {{ index }}
        </span>
      </div>
      <span v-if="badge" class="font-mono text-[9.5px] uppercase tracking-[0.1em] px-2.5 py-0.5 rounded-full border font-semibold"
            :class="badgeTone(accent)">
        {{ badge }}
      </span>
    </div>

    <h3 class="text-[17px] leading-[1.25] font-semibold text-white tracking-[-0.015em] mb-2.5 m-0">
      {{ title }}
    </h3>

    <div class="text-[13px] leading-[1.52] text-[#9AA0A6] flex-1 space-y-2">
      <slot />
    </div>
  </div>
</template>
