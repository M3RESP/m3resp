import { useLayoutEffect } from 'react';

import { useAppSelector } from './app/hooks';
import { applyTheme } from './app/theme';
import { AppBar } from './shell/AppBar';
import { NoticeArea } from './shell/NoticeArea';
import { TabView } from './views/TabView';

export function App() {
  const theme = useAppSelector((state) => state.ui.theme);
  // A layout effect runs before the effects of the plots, so the plots read
  // the colours of the new mode when they draw again.
  useLayoutEffect(() => {
    applyTheme(theme);
  }, [theme]);

  return (
    <>
      <AppBar />
      <TabView />
      <NoticeArea />
    </>
  );
}
