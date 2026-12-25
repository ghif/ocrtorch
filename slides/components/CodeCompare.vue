<template>
  <div class="space-y-4">
    <div class="grid grid-cols-2 gap-4 items-stretch">
      <slot name="left" />
      <slot name="right" />
    </div>
    <slot name="footer" />
  </div>
</template>
