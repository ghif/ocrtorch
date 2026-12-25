<script setup lang="ts">
defineProps<{
  label: string
  tag?: string
  accent?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'red'
}>()
</script>

<template>
  <div class="rounded-[14px] bg-[#0B0D0F] border border-[#282C34] overflow-hidden flex flex-col h-full">
    <div class="flex items-center justify-between px-4 py-2.5 bg-[#171A1E] border-b border-[#282C34] flex-shrink-0">
      <div class="flex items-center gap-2">
        <span class="w-2 h-2 rounded-full"
              :class="{
                'bg-[#4285F4]': !accent || accent === 'sky' || accent === 'blue',
                'bg-[#34A853]': accent === 'green',
                'bg-[#FBBC04]': accent === 'amber' || accent === 'yellow',
                'bg-[#EA4335]': accent === 'red',
              }" />
        <span class="font-mono text-[11px] font-medium text-[#E8EAED]">{{ label }}</span>
      </div>
      <span v-if="tag" class="font-mono text-[10px] uppercase tracking-[0.08em] text-[#9AA0A6]">
        {{ tag }}
      </span>
    </div>
    <div class="terminal-code p-4 text-[11.5px] leading-[1.58] font-mono text-[#E8EAED] overflow-auto flex-1">
      <slot />
    </div>
  </div>
</template>
