<template>
  <div class="relative bg-black text-white h-full w-full flex flex-col justify-between px-16 py-14 font-sans overflow-hidden">
    <!-- Subtle dot texture -->
    <div class="pointer-events-none absolute inset-0 opacity-[0.12]"
         style="background-image: radial-gradient(#3C4043 1px, transparent 1px); background-size: 36px 36px;" />

    <!-- Right-edge 4-color Google vertical bar -->
    <div class="pointer-events-none google-bar-vertical absolute right-0 top-0 bottom-0" />

    <div class="relative z-10 inline-flex items-center gap-2.5 self-start px-3.5 py-1.5 rounded-full bg-[#111315] border border-[#282C34] font-mono text-[11px] uppercase tracking-[0.16em] text-[#9AA0A6]">
      <span class="inline-flex items-center gap-1">
        <span class="w-1.5 h-1.5 rounded-full bg-[#4285F4]" />
        <span class="w-1.5 h-1.5 rounded-full bg-[#EA4335]" />
        <span class="w-1.5 h-1.5 rounded-full bg-[#FBBC04]" />
        <span class="w-1.5 h-1.5 rounded-full bg-[#34A853]" />
      </span>
      DevFest Bali 2026
    </div>

    <div class="relative z-10 max-w-[780px]">
      <h1 class="text-[68px] leading-[1.04] font-bold tracking-[-0.035em] text-white m-0">
        Thank you
      </h1>
      <div class="google-bar w-44 mt-6"><span /><span /><span /><span /></div>
      <p class="mt-6 text-[18px] text-[#9AA0A6] m-0">
        Want to discuss further?
      </p>
      <div class="mt-8 space-y-3 text-[15px]">
        <slot />
      </div>
    </div>

    <div class="relative z-10 flex items-center justify-between text-[11px] font-mono text-[#5F6368] border-t border-[#282C34] pt-5">
      <span>Muhammad Ghifary, Ph.D. · Google Developer Expert AI/ML</span>
      <span class="text-[#8AB4F8]">github.com/ghif/ocrtorch</span>
    </div>
  </div>
</template>
