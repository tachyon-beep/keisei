<svg viewBox="0 0 420 226" aria-hidden="true" focusable="false">
  <defs>
    <pattern id="about-squares" width="46" height="50" patternUnits="userSpaceOnUse">
      <path d="M46 0H0V50" fill="none" stroke="var(--accent-gold)" stroke-width="1.2" />
    </pattern>
    <radialGradient id="about-fade">
      <stop offset="35%" stop-color="white"/>
      <stop offset="100%" stop-color="white" stop-opacity="0"/>
    </radialGradient>
    <mask id="about-board-mask"><ellipse cx="210" cy="113" rx="210" ry="113" fill="url(#about-fade)" /></mask>
    <linearGradient id="about-maple" x2=".9" y2="1">
      <stop stop-color="#f6dba4"/><stop offset=".46" stop-color="#eac387"/><stop offset="1" stop-color="#cca065"/>
    </linearGradient>
    <pattern id="about-grain" width="24" height="160" patternUnits="userSpaceOnUse">
      <path d="M2 0Q9 60 2 160M8 0Q12 100 8 160M13 0Q23 80 13 160M21 0Q24 68 21 160" stroke="#835021" stroke-width=".8" opacity=".16" fill="none"/>
    </pattern>
    <path id="about-koma" d="M0 -78 49 -58 66 70H-66L-49 -58Z" stroke-linejoin="round" />
    <g id="about-wood">
      <use href="#about-koma" transform="translate(5 14)" fill="#170e05" opacity=".3" />
      <use href="#about-koma" transform="translate(0 8)" fill="#855325" stroke="#623a17" stroke-width="3" />
      <use href="#about-koma" fill="url(#about-maple)" stroke="#f7d194" stroke-width="2" />
      <use href="#about-koma" fill="url(#about-grain)" />
      <use href="#about-koma" transform="scale(.93)" fill="none" stroke="#a57945" opacity=".7" />
    </g>
  </defs>
  <g mask="url(#about-board-mask)">
    <rect width="420" height="226" fill="url(#about-squares)" opacity=".64" />
    <circle cx="230" cy="100" r="3" fill="var(--accent-gold)" />
  </g>
  <g transform="translate(264 115) rotate(16) scale(.81)">
    <use href="#about-wood" />
    <text y="-2">歩</text><text y="55">兵</text>
  </g>
  <g transform="translate(156 105) rotate(-13)">
    <use href="#about-wood" />
    <text y="-2">王</text><text y="55">将</text>
  </g>
</svg>

<style>
  svg { display: block; width: 100%; max-width: 420px; justify-self: end; }
  text { font: 600 56px 'Yu Mincho', 'Noto Serif CJK JP', 'Hiragino Mincho ProN', serif; text-anchor: middle; fill: #2e1b0c; }
</style>
