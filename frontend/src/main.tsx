import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { Provider } from 'react-redux';

import { startLiveConnection } from './api/live';
import { captureToken } from './api/token';
import { App } from './App';
import { makeStore } from './app/store';
import './styles/tokens.css';
import './styles/global.css';

captureToken();

const root = document.getElementById('root');
if (root === null) {
  throw new Error('index.html has no element with id "root".');
}

const store = makeStore();
startLiveConnection(store);

createRoot(root).render(
  <StrictMode>
    <Provider store={store}>
      <App />
    </Provider>
  </StrictMode>,
);
