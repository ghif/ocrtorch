<script setup lang="ts">
defineProps<{
  label: string
  value: string
  delta?: string
  accent?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'rose' | 'red' | 'neutral'
}>()
</script>

<template>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 p-4 flex flex-col justify-between hover-m3"
       :class="{
         'border-t-[#4285F4]': !accent || accent === 'sky' || accent === 'blue',
         'border-t-[#34A853]': accent === 'green',
         'border-t-[#FBBC04]': accent === 'amber' || accent === 'yellow',
         'border-t-[#EA4335]': accent === 'rose' || accent === 'red',
         'border-t-[#3C4043]': accent === 'neutral',
       }">
    <div class="text-[10.5px] font-semibold uppercase tracking-[0.09em] text-[#9AA0A6] mb-1.5">
      {{ label }}
    </div>
    <div class="font-mono text-[28px] leading-[1.1] font-semibold tabular-nums tracking-[-0.025em]"
         :class="{
           'text-[#8AB4F8]': !accent || accent === 'sky' || accent === 'blue',
           'text-[#81C995]': accent === 'green',
           'text-[#FDD663]': accent === 'amber' || accent === 'yellow',
           'text-[#F28B82]': accent === 'rose' || accent === 'red',
           'text-white': accent === 'neutral',
         }">
      {{ value }}
    </div>
    <div v-if="delta" class="mt-1.5 font-mono text-[11px] text-[#9AA0A6] tabular-nums">
      {{ delta }}
    </div>
  </div>
</template>
