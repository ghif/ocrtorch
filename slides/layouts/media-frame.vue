<script setup lang="ts">
import { useSlideContext } from '@slidev/client'
import { computed } from 'vue'

const props = defineProps<{
  eyebrow?: string
  title?: string
  subtitle?: string
  image?: string
  video?: string
  poster?: string
  source?: string
  lightBg?: boolean
  fit?: 'contain' | 'cover'
  hideHeader?: boolean
}>()

const { $frontmatter, $slidev } = useSlideContext()
const showHeader = computed(() => !props.hideHeader && !($frontmatter as any)?.hideHeader)
const heading = computed(() => props.title || ($frontmatter as any)?.title || '')
const sub = computed(() => props.subtitle || ($frontmatter as any)?.subtitle || '')
const eye = computed(() => props.eyebrow || ($frontmatter as any)?.eyebrow || '')
const src = computed(() => props.source || ($frontmatter as any)?.source || '')
const withBase = (p?: string) => {
  if (!p || /^https?:\/\//.test(p)) return p || ''
  const base = import.meta.env.BASE_URL || '/'
  if (base !== '/' && p.startsWith(base)) return p
  return `${base.replace(/\/$/, '')}/${p.replace(/^\//, '')}`
}

const vid = computed(() => withBase(props.video || ($frontmatter as any)?.video))
const vidPoster = computed(() => withBase(props.poster || ($frontmatter as any)?.poster))
const img = computed(() => withBase(props.image || ($frontmatter as any)?.image))
const progressPct = computed(() => {
  const cur = $slidev?.nav?.currentPage || 1
  const tot = $slidev?.nav?.total || 1
  return `${Math.min(100, Math.max(0, (cur / tot) * 100))}%`
})
</script>

<template>
  <div class="bg-black text-[#E8EAED] h-full w-full flex flex-col px-14 pt-8 pb-6 font-sans relative overflow-hidden">
    <header v-if="showHeader && heading" class="mb-4 pb-3 border-b border-[#282C34] flex-shrink-0 flex items-end justify-between gap-6">
      <div>
        <div v-if="eye" class="inline-flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.14em] text-[#8AB4F8] mb-1.5">
          <span class="w-1.5 h-1.5 rounded-full bg-[#4285F4]" />
          {{ eye }}
        </div>
        <h2 class="text-[25px] leading-[1.15] font-bold tracking-[-0.025em] text-white m-0">
          {{ heading }}
        </h2>
        <p v-if="sub" class="text-[13px] leading-[1.4] text-[#9AA0A6] mt-1 m-0">
          {{ sub }}
        </p>
      </div>
      <div v-if="src" class="text-[11px] font-mono text-[#9AA0A6] whitespace-nowrap pb-0.5">
        <a :href="src" target="_blank" rel="noopener">{{ src.replace(/^https?:\/\//, '') }}</a>
      </div>
    </header>

    <main class="flex-1 min-h-0 flex items-center justify-center">
      <div class="w-full h-full rounded-[14px] border border-[#282C34] overflow-hidden flex items-center justify-center"
           :class="lightBg ? 'bg-white p-2' : 'bg-[#0B0D0F] p-1.5'">
        <video v-if="vid"
               :src="vid"
               :poster="vidPoster"
               controls
               playsinline
               preload="metadata"
               class="max-w-full max-h-full w-full h-full rounded-[8px] object-contain bg-black" />
        <img v-else-if="img"
             :src="img"
             :alt="heading || 'Slide visual'"
             class="max-w-full max-h-full rounded-[8px]"
             :class="fit === 'cover' ? 'w-full h-full object-cover' : 'object-contain'" />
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
