// A small list over the canvas from which the user picks one entry: a step
// to add, an input for a link, or an action for a step. A long list has a
// search field. The arrow keys, Home and End choose, Enter picks, and Escape
// or a click outside closes the list.

import {
  type KeyboardEvent,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import styles from './PickList.module.css';

export interface PickItem {
  id: string;
  label: string;
  /** A second, smaller line. */
  detail?: string;
  /** Heading above the first entry of a group. */
  group?: string;
  /** Text that the search looks in; the label when left out. */
  search?: string;
  /** Colour of the mark in front of the label. */
  color?: string;
}

interface PickListProps {
  title: string;
  items: PickItem[];
  /** Text when the list has no entry. */
  empty: string;
  /** Shows a search field above the list. */
  searchable: boolean;
  /** Where to open, in px from the corner of the box around the canvas. */
  x: number;
  y: number;
  onPick: (id: string) => void;
  onClose: () => void;
}

/** Space between the list and the edge of the canvas, in px. */
const EDGE = 8;

export function PickList({
  title,
  items,
  empty,
  searchable,
  x,
  y,
  onPick,
  onClose,
}: PickListProps) {
  const baseId = useId();
  const box = useRef<HTMLDivElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const [place, setPlace] = useState({ x, y });
  const shown = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    return items.filter((item) => {
      const text = (item.search ?? item.label).toLowerCase();
      return words.every((word) => text.includes(word));
    });
  }, [items, query]);

  // Keep the whole list inside the canvas.
  useLayoutEffect(() => {
    const parent = box.current?.offsetParent;
    if (box.current === null || !(parent instanceof HTMLElement)) {
      return;
    }
    setPlace({
      x: Math.max(EDGE, Math.min(x, parent.clientWidth - box.current.offsetWidth - EDGE)),
      y: Math.max(EDGE, Math.min(y, parent.clientHeight - box.current.offsetHeight - EDGE)),
    });
  }, [x, y]);

  useEffect(() => {
    (search.current ?? list.current)?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    const onPress = (event: MouseEvent) => {
      if (!(event.target instanceof Node) || box.current?.contains(event.target) !== true) {
        onClose();
      }
    };
    document.addEventListener('mousedown', onPress, true);
    return () => {
      document.removeEventListener('mousedown', onPress, true);
    };
  }, [onClose]);

  function choose(index: number) {
    const next = Math.max(0, Math.min(index, shown.length - 1));
    setActive(next);
    document.getElementById(`${baseId}-${String(next)}`)?.scrollIntoView({ block: 'nearest' });
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    // The keys of the canvas and of the page do not see the keys of the list.
    event.stopPropagation();
    const moves: Partial<Record<string, number>> = {
      ArrowDown: active + 1,
      ArrowUp: active - 1,
      ...(searchable && query !== '' ? {} : { Home: 0, End: shown.length - 1 }),
    };
    const move = moves[event.key];
    if (move !== undefined) {
      event.preventDefault();
      choose(move);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const item = shown[active];
      if (item !== undefined) {
        onPick(item.id);
      }
    } else if (event.key === 'Escape') {
      event.preventDefault();
      onClose();
    } else if (event.key === 'Tab') {
      event.preventDefault();
    }
  }

  // Entries of one group that follow each other stand under one heading.
  const groups: { name: string | undefined; first: number; entries: PickItem[] }[] = [];
  shown.forEach((item, index) => {
    const last = groups.at(-1);
    if (last !== undefined && last.name === item.group) {
      last.entries.push(item);
    } else {
      groups.push({ name: item.group, first: index, entries: [item] });
    }
  });

  function option(item: PickItem, index: number) {
    return (
      <li
        key={item.id}
        id={`${baseId}-${String(index)}`}
        role="option"
        aria-selected={index === active}
        className={styles.option}
        onMouseMove={() => {
          setActive(index);
        }}
        onClick={() => {
          onPick(item.id);
        }}
      >
        {item.color !== undefined && (
          <span className={styles.mark} style={{ background: item.color }} aria-hidden="true" />
        )}
        <span className={styles.label}>{item.label}</span>
        {item.detail !== undefined && item.detail !== '' && (
          <span className={styles.detail}>{item.detail}</span>
        )}
      </li>
    );
  }

  const activeId = shown.length > 0 ? `${baseId}-${String(active)}` : undefined;
  return (
    <div
      ref={box}
      className={styles.box}
      style={{ left: place.x, top: place.y }}
      role="dialog"
      aria-label={title}
      onKeyDown={onKeyDown}
      onContextMenu={(event) => {
        event.preventDefault();
        event.stopPropagation();
      }}
    >
      <div className={styles.title} id={`${baseId}-title`}>
        {title}
      </div>
      {searchable && (
        <input
          ref={search}
          className={styles.search}
          type="text"
          role="combobox"
          aria-label={`Search: ${title}`}
          aria-expanded="true"
          aria-controls={`${baseId}-list`}
          aria-activedescendant={activeId}
          placeholder="Search…"
          spellCheck={false}
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setActive(0);
          }}
        />
      )}
      <ul
        ref={list}
        id={`${baseId}-list`}
        className={styles.list}
        role="listbox"
        aria-labelledby={`${baseId}-title`}
        aria-activedescendant={searchable ? undefined : activeId}
        tabIndex={searchable ? -1 : 0}
      >
        {groups.map(({ name, first, entries }) => {
          const options = entries.map((item, index) => option(item, first + index));
          return name === undefined ? (
            options
          ) : (
            <li key={`${name}-${String(first)}`} role="group" aria-label={name}>
              <div className={styles.group} aria-hidden="true">
                {name}
              </div>
              <ul className={styles.groupList} role="presentation">
                {options}
              </ul>
            </li>
          );
        })}
      </ul>
      {shown.length === 0 && (
        <p className={styles.empty} role="status">
          {query === '' ? empty : `Nothing matches “${query}”.`}
        </p>
      )}
    </div>
  );
}
