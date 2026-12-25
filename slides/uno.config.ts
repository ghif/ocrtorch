import { defineConfig } from 'unocss'

export default defineConfig({
  theme: {
    colors: {
      canvas: '#000000',
      'surface-1': '#111315',
      'surface-2': '#171A1E',
      'surface-3': '#1E2228',
      outline: '#3C4043',
      'outline-var': '#282C34',
      ink: '#FFFFFF',
      'ink-body': '#E8EAED',
      'ink-muted': '#9AA0A6',
      'ink-subtle': '#5F6368',
      'g-blue-core': '#4285F4',
      'g-blue': '#8AB4F8',
      'g-red-core': '#EA4335',
      'g-red': '#F28B82',
      'g-yellow-core': '#FBBC04',
      'g-yellow': '#FDD663',
      'g-green-core': '#34A853',
      'g-green': '#81C995',
    },
    fontFamily: {
      sans: '"Plus Jakarta Sans", "Inter", system-ui, -apple-system, sans-serif',
      mono: '"JetBrains Mono", ui-monospace, SFMono-Regular, monospace',
    },
  },
  shortcuts: {
    'card-m3': 'bg-[#111315] border border-[#282C34] rounded-[14px] transition-colors duration-200',
    'card-m3-high': 'bg-[#171A1E] border border-[#3C4043] rounded-[14px]',
    'tabular': 'font-mono [font-variant-numeric:tabular-nums]',
    'hairline-rule': 'h-[1px] bg-[#282C34] w-full',
  },
})
