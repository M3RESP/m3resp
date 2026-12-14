import { render } from '@testing-library/react';
import { Provider } from 'react-redux';

import { App } from '../App';
import { makeStore } from '../app/store';

export function renderApp() {
  const store = makeStore();
  render(
    <Provider store={store}>
      <App />
    </Provider>,
  );
  return store;
}
