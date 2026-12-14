// The sun or moon button: switches between light and dark mode. The icon
// shows the mode that a click goes to.

import { useAppDispatch, useAppSelector } from '../app/hooks';
import { saveTheme } from '../app/theme';
import { themeChosen } from '../app/uiSlice';
import { Icon } from '../components/Icon';
import styles from './AppBar.module.css';

export function ThemeButton() {
  const dispatch = useAppDispatch();
  const theme = useAppSelector((state) => state.ui.theme);

  const next = theme === 'dark' ? 'light' : 'dark';
  const label = `Switch to ${next} mode`;
  return (
    <button
      type="button"
      className={styles.barButton}
      title={label}
      aria-label={label}
      onClick={() => {
        saveTheme(next);
        dispatch(themeChosen(next));
      }}
    >
      <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={16} />
    </button>
  );
}
