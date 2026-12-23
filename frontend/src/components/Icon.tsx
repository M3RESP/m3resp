// Small line icons: a 20 × 20 grid, round line ends, stroke width 1.6,
// drawn in the text colour of the parent.

const ICON_PATHS = {
  alert: 'M10 5v6M10 14.5v.5',
  check: 'M5 10.5l3 3 7-7',
  chevronDown: 'M5.5 8l4.5 4.5L14.5 8',
  chevronLeft: 'M12 4.5L6.5 10l5.5 5.5',
  chevronRight: 'M8 4.5l5.5 5.5L8 15.5',
  close: 'M6 6l8 8M14 6l-8 8',
  folder: 'M3 6v9a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8a1 1 0 0 0-1-1H9.5L8 5H4a1 1 0 0 0-1 1z',
  help: 'M10 3a7 7 0 1 0 0 14a7 7 0 1 0 0-14M8 8.2a2 2 0 1 1 2.7 1.9c-.5.2-.7.6-.7 1.1v.4M10 14v.1',
  lock: 'M6.5 9V6.8a3.5 3.5 0 0 1 7 0V9M5 9h10v8H5z',
  menu: 'M4 5.5h12M4 10h12M4 14.5h12',
  minus: 'M4.5 10h11',
  moon: 'M15.5 12.5A6 6 0 0 1 7.5 4.5a6 6 0 1 0 8 8z',
  plus: 'M10 4.5v11M4.5 10h11',
  redo: 'M15.5 8H8a4 4 0 0 0 0 8h3M12.5 4.5L16 8l-3.5 3.5',
  reset: 'M4.5 10a5.5 5.5 0 1 0 1.7-4M4.5 4.5V8H8',
  save: 'M10 3.5v8.5M6.5 8.5L10 12l3.5-3.5M4 15.5h12',
  undo: 'M4.5 8H12a4 4 0 0 1 0 8H9M7.5 4.5L4 8l3.5 3.5',
  sun: 'M10 6.5a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7M10 2.5v1.5M10 16v1.5M2.5 10H4M16 10h1.5M4.7 4.7l1 1M14.3 14.3l1 1M4.7 15.3l1-1M14.3 5.7l1-1',
} as const;

export type IconName = keyof typeof ICON_PATHS;

interface IconProps {
  name: IconName;
  size?: number;
}

export function Icon({ name, size = 14 }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 20 20" fill="none" aria-hidden="true">
      <path
        d={ICON_PATHS[name]}
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
