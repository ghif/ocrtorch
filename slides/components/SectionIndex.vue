<script setup lang="ts">
defineProps<{
  index: string
  title: string
  caption: string
  accent?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'rose' | 'red'
}>()
</script>

<template>
  <div class="rounded-[14px] bg-[#111315] border border-[#282C34] border-t-2 p-6 flex flex-col hover-m3"
       :class="{
         'border-t-[#4285F4]': !accent || accent === 'sky' || accent === 'blue',
         'border-t-[#34A853]': accent === 'green',
         'border-t-[#FBBC04]': accent === 'amber' || accent === 'yellow',
         'border-t-[#EA4335]': accent === 'rose' || accent === 'red',
       }">
    <div class="font-mono text-[36px] font-bold leading-none tabular-nums mb-5"
         :class="{
           'text-[#8AB4F8]': !accent || accent === 'sky' || accent === 'blue',
           'text-[#81C995]': accent === 'green',
           'text-[#FDD663]': accent === 'amber' || accent === 'yellow',
           'text-[#F28B82]': accent === 'rose' || accent === 'red',
         }">
      {{ index }}
    </div>
    <h3 class="text-[20px] leading-[1.2] font-semibold text-white tracking-[-0.015em] mb-3 m-0">
      {{ title }}
    </h3>
    <p class="text-[13.5px] leading-[1.5] text-[#9AA0A6] m-0">
      {{ caption }}
    </p>
  </div>
</template>
