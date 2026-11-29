import '@fontsource-variable/inter';
import '@fontsource-variable/space-grotesk';
import '@fontsource-variable/jetbrains-mono';
import './styles.css';
import { HashingEmbedder } from '@privatmemo/core';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { createApiClient } from './lib/api';
import { AppProvider, type Services } from './state';
import { IdbStore } from './storage/idbStore';

const services: Services = {
  store: new IdbStore(),
  api: createApiClient(),
  embedder: new HashingEmbedder(),
};

const container = document.getElementById('root');
if (!container) throw new Error('Missing #root element');

createRoot(container).render(
  <StrictMode>
    <AppProvider services={services}>
      <App />
    </AppProvider>
  </StrictMode>,
);
