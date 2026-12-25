<script setup lang="ts">
import { useSlideContext } from '@slidev/client'
import { computed } from 'vue'

const props = defineProps<{
  eyebrow?: string
  title?: string
  subtitle?: string
  ratio?: '50-50' | '45-55' | '55-45' | '40-60' | '60-40'
}>()

const { $frontmatter, $slidev } = useSlideContext()
const heading = computed(() => props.title || ($frontmatter as any)?.title || '')
const sub = computed(() => props.subtitle || ($frontmatter as any)?.subtitle || '')
const eye = computed(() => props.eyebrow || ($frontmatter as any)?.eyebrow || '')
const gridRatio = computed(() => props.ratio || ($frontmatter as any)?.ratio || '50-50')
const progressPct = computed(() => {
  const cur = $slidev?.nav?.currentPage || 1
  const tot = $slidev?.nav?.total || 1
  return `${Math.min(100, Math.max(0, (cur / tot) * 100))}%`
})
</script>

<template>
  <div class="bg-black text-[#E8EAED] h-full w-full flex flex-col px-14 pt-8 pb-6 font-sans relative overflow-hidden">
    <header v-if="heading" class="mb-4 pb-3.5 border-b border-[#282C34] flex-shrink-0">
      <div v-if="eye" class="inline-flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-[#8AB4F8] mb-1.5">
        <span class="w-1.5 h-1.5 rounded-full bg-[#4285F4]" />
        {{ eye }}
      </div>
      <h2 class="text-[26px] leading-[1.15] font-bold tracking-[-0.025em] text-white m-0">
        {{ heading }}
      </h2>
      <p v-if="sub" class="text-[13px] leading-[1.4] text-[#9AA0A6] mt-1 m-0">
        {{ sub }}
      </p>
    </header>

    <main class="flex-1 min-h-0 grid gap-6 items-stretch"
          :style="{
            gridTemplateColumns:
              gridRatio === '45-55' ? '45fr 55fr' :
              gridRatio === '55-45' ? '55fr 45fr' :
              gridRatio === '40-60' ? '40fr 60fr' :
              gridRatio === '60-40' ? '60fr 40fr' : '1fr 1fr'
          }">
      <div class="min-w-0 min-h-0 flex flex-col justify-center">
        <slot />
      </div>
      <div class="min-w-0 min-h-0 flex flex-col justify-center">
        <slot name="right" />
      </div>
    </main>

    <footer class="mt-3 pt-2 flex items-center justify-between text-[10.5px] font-mono text-[#5F6368] flex-shrink-0">
      <span class="inline-flex items-center gap-2">
        <span class="inline-flex items-center gap-0.5">
          <span class="w-1 h-1 rounded-full bg-[#4285F4]" />
          <span class="w-1 h-1 rounded-full bg-[#EA4335]" />
          <span class="w-1 h-1 rounded-full bg-[#FBBC04]" />
          <span class="w-1 h-1 rounded-full bg-[#34A853]" />
        </span>
        TorchTPU Unleashed · DevFest Bali 2026
      </span>
      <span class="tabular-nums text-[#9AA0A6]">{{ $slidev.nav.currentPage }} / {{ $slidev.nav.total }}</span>
    </footer>

    <div class="pointer-events-none absolute bottom-0 left-0 right-0 h-[2px] bg-[#171A1E]">
      <div class="h-full bg-[#4285F4] transition-all duration-300" :style="{ width: progressPct }" />
    </div>
  </div>
</template>
