import { HashingEmbedder, type Memory, STARTER_PERSONAS } from '@privatmemo/core';
import { renderToString } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from '../src/App';
import { createEmbedderSwitch } from '../src/embedding/embedderSwitch';
import { sharedActivity } from '../src/lib/activity';
import type { ApiClient } from '../src/lib/api';
import { Landing } from '../src/pages/Landing';
import { AppContext, type AppContextValue, AppProvider, type Services } from '../src/state';
import { type AppData, InMemoryStore, type StoredMessage } from '../src/storage/store';

const api: ApiClient = {
  chat: async () => ({ kind: 'unavailable', reason: 'no_model', posted: true }),
  extract: async () => null,
  health: async () => null,
};
const services: Services = {
  store: new InMemoryStore(),
  api,
  embedders: createEmbedderSwitch(new HashingEmbedder(), null),
  activity: sharedActivity().tab(),
};

const NOW = Date.now();
const memories: Memory[] = [
  {
    id: 'lisbon',
    text: 'Lives in Lisbon',
    type: 'fact',
    attribute: 'location',
    importance: 0.66,
    createdAt: NOW - 1000,
    recallCount: 0,
    status: 'replaced',
    replacedBy: 'berlin',
    companionId: 'mira',
  },
  {
    id: 'berlin',
    text: 'Lives in Berlin',
    type: 'fact',
    attribute: 'location',
    importance: 0.66,
    createdAt: NOW,
    recallCount: 2,
    status: 'active',
    companionId: 'mira',
  },
];
const messages: StoredMessage[] = [
  { id: 'u1', companionId: 'mira', role: 'user', text: 'I moved to Berlin last month.', createdAt: NOW },
  {
    id: 'a1',
    companionId: 'mira',
    role: 'assistant',
    text: 'Noted, Alex.',
    createdAt: NOW + 1,
    inspection: {
      used: [
        {
          memoryId: 'x',
          text: 'Works best in the morning',
          type: 'preference',
          relevance: 0.6,
          recency: 0.9,
          importance: 0.6,
          score: 0.66,
        },
      ],
      saved: [
        {
          memoryId: 'berlin',
          text: 'Lives in Berlin',
          type: 'fact',
          change: 'replaced',
          replacedText: 'Lives in Lisbon',
        },
      ],
      sent: null,
      delivery: 'not-sent',
      extractionRequest: null,
      trace: {
        provider: 'scripted',
        providerLabel: 'Scripted reply (no model)',
        latencyMs: 12,
        promptTokens: 0,
        completionTokens: 0,
        tokensEstimated: false,
        truncated: false,
      },
      extraction: 'rules',
      embedder: 'hash-384-v1',
    },
  },
];
const data: AppData = {
  profile: { name: 'Alex', createdAt: NOW, activeCompanionId: 'mira', tourStep: 0 },
  companions: [...STARTER_PERSONAS],
  messages,
  memories,
};

const render = (path: string, initialData: AppData | null = data) =>
  renderToString(
    <AppProvider services={services} initialData={initialData}>
      <App initialPath={path} />
    </AppProvider>,
  );

describe('Landing', () => {
  const html = renderToString(<Landing onStart={() => {}} />);

  it('states the offer and labels planned work as planned', () => {
    expect(html).toContain('A companion that actually remembers you.');
    expect(html).toContain('Planned');
    expect(html).toContain('In part');
    expect(html).toContain('Available');
  });

  it('credits the author with a link to PrivatRAG and to the source', () => {
    expect(html).toContain('Built by Belhassen Ouerghi, founder of Kertus AI');
    expect(html).toContain('href="https://kertus.ai/privatrag"');
    expect(html).toContain('href="https://github.com/BelhassenOuerghi/privatmemo"');
  });

  it('makes no claim of complete privacy', () => {
    expect(html).not.toMatch(/100\s?%\s*(?:private|privacy|secure)/i);
    expect(html).toContain('go to an AI provider');
  });
});

describe('App', () => {
  it('shows onboarding to a visitor without a profile', () => {
    const html = render('/start', { profile: null, companions: [], messages: [], memories: [] });
    expect(html).toContain('What should your companions call you?');
    expect(html).toContain('Create your own');
  });

  it('renders nothing but the landing page until storage has been read', () => {
    expect(render('/app', null)).toBe('');
    expect(render('/', null)).toContain('Start free');
  });

  it('shows the conversation with the Memory Inspector for the latest reply', () => {
    const html = render('/app');
    expect(html).toContain('Hello Alex, I&#x27;m Mira.');
    expect(html).toContain('I moved to Berlin last month.');
    expect(html).toContain('Memory Inspector');
    expect(html).toContain('Replaces &quot;Lives in Lisbon&quot;');
    expect(html).toContain('Works best in the morning');
    expect(html).toContain('Nothing was sent: the server could not be reached');
    expect(html).toContain('Remembers 1 thing about you');
  });

  it('lists memories, with the replaced one marked', () => {
    const html = render('/app/memory');
    expect(html).toContain('Lives in Berlin');
    expect(html).toContain('Replaced by &quot;Lives in Berlin&quot;');
    expect(html).toContain('Download my memory');
    expect(html).toContain('recalled 2 times');
  });

  it('reports usage without inventing numbers when the API is unreachable', () => {
    const html = render('/app/usage');
    expect(html).toContain('The model service could not be reached.');
    expect(html).toContain('Scripted reply (no model)');
  });

  it('explains what leaves the browser, and links to the measured results without repeating a figure', () => {
    const html = render('/app/about');
    expect(html).toContain('What leaves this browser');
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/apps/web/benchmark/RESULTS.md"',
    );
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/research/ranker/RESULTS.md"',
    );
    // The benchmark is measured in part, and the page says which part is missing.
    expect(html).toContain('In part');
    expect(html).toContain('nothing has been measured yet on the memories it extracts');
    // Figures live in the report. A percentage here would go stale with the next run.
    const roadmap = html.slice(html.indexOf('Roadmap'));
    expect(roadmap).not.toMatch(/\d(\.\d)?\s?%/);
  });
});

describe('what the Inspector says was sent', () => {
  const withInspection = (change: Partial<NonNullable<StoredMessage['inspection']>>): AppData => ({
    ...data,
    messages: messages.map((message) =>
      message.inspection ? { ...message, inspection: { ...message.inspection, ...change } } : message,
    ),
  });
  const sent = {
    personaTokens: 40,
    memoryTokens: 12,
    memoryCount: 1,
    historyTokens: 30,
    historyCount: 2,
    messageTokens: 8,
    totalTokens: 90,
  };

  it('lists the prompt and the extraction request when a model answered', () => {
    const html = render(
      '/app',
      withInspection({
        sent,
        delivery: 'answered',
        extractionRequest: {
          known: [
            { memoryId: 'm1', text: 'Lives in Lisbon' },
            { memoryId: 'm2', text: 'Works as a nurse' },
          ],
          tokens: 21,
        },
      }),
    );
    expect(html).toContain('Companion description, with your first name');
    expect(html).toContain('Your message again, with the memories below, to extract memories');
    // Every memory that went with the extraction request is named, not just counted.
    expect(html).toContain('Sent with it, so the model can tell what your message replaces');
    expect(html).toContain('<li>Lives in Lisbon</li>');
    expect(html).toContain('<li>Works as a nurse</li>');
    expect(html).not.toContain('Nothing was sent');
    expect(html).not.toContain('no model answered');
  });

  it('shows an interrupted extraction as unfinished, and survives a record from an earlier build', () => {
    const interrupted = render(
      '/app',
      withInspection({ sent, extraction: 'pending', saved: [], extractionRequest: { known: [], tokens: 5 } }),
    );
    expect(interrupted).toContain('Memory extraction was interrupted before it finished');
    expect(interrupted).toContain('Your message again, to extract memories');
    expect(interrupted).not.toContain('not worth remembering');

    // Before the memories were named, the record held a count.
    const old = { knownCount: 2, tokens: 21 } as unknown as NonNullable<
      StoredMessage['inspection']
    >['extractionRequest'];
    expect(render('/app', withInspection({ sent, extractionRequest: old }))).toContain(
      'Your message again, to extract memories',
    );
  });

  it('says so when the prompt was sent but no model answered', () => {
    const html = render('/app', withInspection({ sent, delivery: 'no-reply', extractionRequest: null }));
    expect(html).toContain('Companion description');
    expect(html).toContain('no model answered');
    expect(html).not.toContain('Nothing was sent');
  });

  it('marks a reply that was cut off', () => {
    const trace = {
      ...(messages[1]?.inspection?.trace as NonNullable<StoredMessage['inspection']>['trace']),
      truncated: true,
    };
    expect(render('/app', withInspection({ trace }))).toContain('reply cut off');
  });
});

describe('honest copy', () => {
  it('labels the landing illustrations as examples', () => {
    const html = renderToString(<Landing onStart={() => {}} />);
    expect(html.match(/Example/g)?.length).toBeGreaterThanOrEqual(3);
  });

  it('does not promise adding companions later, which is not built', () => {
    const html = render('/start', { profile: null, companions: [], messages: [], memories: [] });
    expect(html).not.toContain('add more later');
  });

  it('says that a message can be sent a second time for extraction', () => {
    const html = render('/app/about');
    expect(html).toMatch(/sent\s+once more/);
    expect(html).toContain('your first name');
    expect(html).toContain('up to eight stored memories');
    expect(html).toContain('mention you (I, me, my)');
  });
});

describe('when the browser will not open its storage', () => {
  it('explains instead of showing a blank page', () => {
    const value = {
      data: null,
      storageFailed: true,
      retryStorage: () => {},
      start: async () => {},
    } as unknown as AppContextValue;
    const html = renderToString(
      <AppContext.Provider value={value}>
        <App initialPath="/start" />
      </AppContext.Provider>,
    );
    expect(html).toContain('would not open PrivatMemo');
    expect(html).toContain('Try again');
  });
});

describe('how memories were found is said in words', () => {
  it('names the method next to the embedder id in the Inspector', () => {
    expect(render('/app')).toContain('Memories were found by matching words');
    const byModel = {
      ...data,
      messages: messages.map((message) =>
        message.inspection
          ? { ...message, inspection: { ...message.inspection, embedder: 'all-MiniLM-L6-v2-q8-mean' } }
          : message,
      ),
    };
    expect(render('/app', byModel)).toContain('by meaning, with a sentence model that runs in this browser');
  });

  it('explains the current recall mode on the "How it works" page', () => {
    const html = render('/app/about');
    expect(html).toContain('How memories are found');
    // These tests run without the model, so the page says so and says why.
    expect(html).toContain(
      'Memories are found by matching words. This browser cannot run the sentence model.',
    );
    expect(html).toContain('checked against a pinned checksum');
  });
});

describe('when another tab is in use', () => {
  const paused = (path: string) => {
    const value = {
      data,
      storageFailed: false,
      tab: 'elsewhere',
      takeOver: async () => {},
      start: async () => {},
    } as unknown as AppContextValue;
    return renderToString(
      <AppContext.Provider value={value}>
        <App initialPath={path} />
      </AppContext.Provider>,
    );
  };

  it('shows the notice instead of any page that could change stored data', () => {
    for (const path of ['/app', '/app/memory', '/start']) {
      const html = paused(path);
      expect(html, path).toContain('PrivatMemo is open in another tab.');
      expect(html, path).toContain('Use it here');
      expect(html, path).not.toContain('Erase everything on this device');
    }
  });

  it('still shows the landing page, which changes nothing', () => {
    const html = paused('/');
    expect(html).toContain('A companion that actually remembers you.');
    expect(html).not.toContain('PrivatMemo is open in another tab.');
  });
});
