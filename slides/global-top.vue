<script setup lang="ts">
import { useNav } from '@slidev/client'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

const { slides, currentPage, go, total } = useNav()
const open = ref(false)

interface NavItem {
  no: number
  title: string
  section: string
}

const sectionFor = (no: number) => {
  if (no <= 4) return 'Intro & Overview'
  if (no <= 10) return '01 · Why Go Efficient?'
  if (no <= 22) return '02 · TorchTPU'
  if (no <= 30) return '03 · Efficient Modern OCR'
  if (no <= 40) return '04 · Finetuning Strategy'
  return 'Outro'
}

const fallbackTitles: Record<number, string> = {
  1: 'Smaller Is Better (Cover)',
  2: 'About Me',
  3: 'FDLS Demo Video',
  4: 'Overview',
  5: 'Section 01 · Why Go Efficient?',
  11: 'Section 02 · TorchTPU',
  23: 'Section 03 · Efficient Modern OCR',
  31: 'Section 04 · Finetuning Strategy',
  42: 'Thank you',
}

const items = computed<NavItem[]>(() =>
  slides.value.map((s: any, idx: number) => {
    const no = s.no ?? idx + 1
    const fmTitle = s.meta?.slide?.frontmatter?.title
    const slideTitle = s.meta?.slide?.title
    const title = fallbackTitles[no] || fmTitle || slideTitle || `Slide ${no}`
    return {
      no,
      title,
      section: sectionFor(no),
    }
  }),
)

const grouped = computed(() => {
  const map = new Map<string, NavItem[]>()
  for (const item of items.value) {
    if (!map.has(item.section)) map.set(item.section, [])
    map.get(item.section)!.push(item)
  }
  return Array.from(map.entries()).map(([label, list]) => ({ label, list }))
})

const jumpTo = (no: number) => {
  go(no)
  open.value = false
}

const onKeydown = (e: KeyboardEvent) => {
  if (e.key === 'Escape' && open.value) open.value = false
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onBeforeUnmount(() => window.removeEventListener('keydown', onKeydown))
</script>

<template>
  <div class="pointer-events-none fixed inset-0 z-50 print:hidden">
    <!-- Small top-right navigator button -->
    <button
      type="button"
      aria-label="Open slide navigator"
      title="Slide navigator"
      class="pointer-events-auto fixed top-3.5 right-4 inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-full bg-[#111315]/85 backdrop-blur-md border border-[#282C34] text-[#9AA0A6] hover:text-white hover:border-[#3C4043] hover:bg-[#171A1E] transition-all duration-150 cursor-pointer shadow-sm"
      @click="open = !open"
    >
      <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round">
        <path d="M2.5 4h11M2.5 8h11M2.5 12h7" />
      </svg>
      <span class="font-mono text-[10.5px] tabular-nums leading-none">{{ currentPage }}/{{ total }}</span>
    </button>

    <!-- Backdrop -->
    <div
      v-if="open"
      class="pointer-events-auto fixed inset-0 bg-black/55 backdrop-blur-[2px]"
      @click="open = false"
    />

    <!-- Slide-out drawer -->
    <aside
      v-if="open"
      class="pointer-events-auto fixed top-0 right-0 bottom-0 w-[320px] bg-[#0B0D0F] border-l border-[#282C34] flex flex-col shadow-2xl font-sans"
    >
      <div class="flex items-center justify-between px-4 py-3.5 border-b border-[#282C34] flex-shrink-0">
        <div>
          <div class="font-mono text-[10px] uppercase tracking-[0.14em] text-[#8AB4F8]">Slide Navigator</div>
          <div class="text-[12px] text-[#9AA0A6] mt-0.5 tabular-nums">{{ currentPage }} of {{ total }} slides</div>
        </div>
        <button
          type="button"
          aria-label="Close slide navigator"
          class="w-7 h-7 rounded-full bg-[#171A1E] border border-[#282C34] text-[#9AA0A6] hover:text-white hover:border-[#3C4043] flex items-center justify-center cursor-pointer transition-colors"
          @click="open = false"
        >
          ✕
        </button>
      </div>

      <div class="flex-1 overflow-y-auto px-3 py-3 space-y-4">
        <div v-for="group in grouped" :key="group.label">
          <div class="font-mono text-[10px] uppercase tracking-[0.12em] text-[#5F6368] px-2 mb-1.5">
            {{ group.label }}
          </div>
          <div class="space-y-0.5">
            <button
              v-for="item in group.list"
              :key="item.no"
              type="button"
              class="w-full text-left flex items-start gap-2.5 px-2.5 py-1.5 rounded-[8px] transition-colors cursor-pointer border-0"
              :class="item.no === currentPage
                ? 'bg-[#4285F4]/15 text-white'
                : 'bg-transparent text-[#9AA0A6] hover:bg-[#171A1E] hover:text-[#E8EAED]'"
              @click="jumpTo(item.no)"
            >
              <span
                class="font-mono text-[10.5px] tabular-nums w-5 flex-shrink-0 pt-0.5"
                :class="item.no === currentPage ? 'text-[#8AB4F8] font-semibold' : 'text-[#5F6368]'"
              >
                {{ String(item.no).padStart(2, '0') }}
              </span>
              <span class="text-[12px] leading-[1.35] truncate">{{ item.title }}</span>
            </button>
          </div>
        </div>
      </div>

      <div class="px-4 py-2.5 border-t border-[#282C34] flex items-center justify-between text-[10px] font-mono text-[#5F6368] flex-shrink-0">
        <span>Esc to close</span>
        <span class="inline-flex items-center gap-0.5">
          <span class="w-1 h-1 rounded-full bg-[#4285F4]" />
          <span class="w-1 h-1 rounded-full bg-[#EA4335]" />
          <span class="w-1 h-1 rounded-full bg-[#FBBC04]" />
          <span class="w-1 h-1 rounded-full bg-[#34A853]" />
        </span>
      </div>
    </aside>
  </div>
</template>
