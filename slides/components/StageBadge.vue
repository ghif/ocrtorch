<script setup lang="ts">
defineProps<{
  tone?: 'sky' | 'blue' | 'green' | 'amber' | 'yellow' | 'rose' | 'red'
}>()
</script>

<template>
  <span class="inline-flex items-center px-2.5 py-0.5 rounded-full font-mono text-[10px] font-semibold uppercase tracking-[0.08em] border whitespace-nowrap"
        :class="{
          'bg-[#4285F4]/15 text-[#8AB4F8] border-[#4285F4]/35': !tone || tone === 'sky' || tone === 'blue',
          'bg-[#34A853]/15 text-[#81C995] border-[#34A853]/35': tone === 'green',
          'bg-[#FBBC04]/12 text-[#FDD663] border-[#FBBC04]/35': tone === 'amber' || tone === 'yellow',
          'bg-[#EA4335]/15 text-[#F28B82] border-[#EA4335]/35': tone === 'rose' || tone === 'red',
        }">
    <slot />
  </span>
</template>
