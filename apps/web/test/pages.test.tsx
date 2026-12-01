import { DEMO_NOTICE, demoReply, HashingEmbedder, type Memory, STARTER_PERSONAS } from '@privatmemo/core';
import { renderToString } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { App } from '../src/App';
import { PROBLEM, readyToSend } from '../src/components/AccessForm';
import { createEmbedderSwitch } from '../src/embedding/embedderSwitch';
import { sharedActivity } from '../src/lib/activity';
import type { ApiClient } from '../src/lib/api';
import { Landing } from '../src/pages/Landing';
import { DELETE_RESULT, NO_PASS_HERE, STATE_LABEL } from '../src/pages/Usage';
import { AppContext, type AppContextValue, AppProvider, noticeFor, type Services } from '../src/state';
import { type AppData, InMemoryStore, type StoredMessage } from '../src/storage/store';
import { HAS_PASS } from './fakeAccess';

const api: ApiClient = {
  ...HAS_PASS,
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
    // What the app really writes for a scripted reply, so that pages are tested with its own note.
    text: demoReply({ userName: 'Alex', saved: ['Lives in Berlin'], used: [] }),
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

/**
 * What a reader sees between two places of a rendered page: the text, without tags, inline
 * styles or the comments React puts between pieces of text.
 */
function textBetween(html: string, from: string, to: string): string {
  const start = html.indexOf(from);
  const end = html.indexOf(to, start + from.length);
  // A marker that is not found would make the checks below pass on an empty text.
  expect(start, `"${from}" is on the page`).toBeGreaterThan(-1);
  expect(end, `"${to}" comes after "${from}"`).toBeGreaterThan(start);
  return html
    .slice(start, end)
    .replace(/<!--.*?-->/g, '')
    .replace(/<[^>]*>/g, ' ')
    .replace(/&#x27;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&');
}

/** A measured figure, however it is written: "52.1%", "+5.0 points", "47 per cent". */
const FIGURE = /\d[\d.,]*\s*(?:%|percent|per cent|percentage|points?\b)/i;

describe('how a figure is recognised', () => {
  it('finds one in each of the ways it could be written, and in what React renders for one', () => {
    for (const text of ['52.1%', '+5.0 points', '47 per cent', '3 percentage points', '1 point']) {
      expect(text).toMatch(FIGURE);
    }
    expect(textBetween('<p>from 52.1<!-- -->% to</p>', 'from', 'to')).toMatch(FIGURE);
    // What the pages do say: counts of things, and words.
    for (const text of [
      'the four turns the app takes',
      '36 MiB',
      'all-MiniLM-L6-v2',
      'about half as large',
    ]) {
      expect(text).not.toMatch(FIGURE);
    }
  });

  it('does not take a width in an inline style for one', () => {
    expect(textBetween('<p>from</p><div style="width:64%">bar</div><p>to</p>', 'from', 'to')).not.toMatch(
      FIGURE,
    );
  });
});

describe('Landing', () => {
  const html = renderToString(<Landing onStart={() => {}} />);

  it('states the offer and labels planned work as planned', () => {
    expect(html).toContain('A companion that actually remembers you.');
    expect(html).toContain('Planned');
    expect(html).toContain('Available');
  });

  it('says under the hood what is built and what only in part, with the results one click away', () => {
    // The heading of the band. Its label, "Under the hood", is also a link in the navigation.
    const HOOD = 'For the engineers and hiring managers';
    const card = (from: string, to: string) => textBetween(html, from, to);
    // Each tag stands before the heading of its card.
    expect(card(HOOD, 'A memory pipeline, not a chat log')).toContain('Built');
    expect(card('A memory pipeline, not a chat log', 'Runs at zero cost')).toContain('Built');
    expect(card('Runs at zero cost', 'Measured, not claimed')).toContain('In part');
    expect(card('Measured, not claimed', 'Small models trained for the job')).toContain('In part');
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/apps/web/benchmark/RESULTS.md"',
    );
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/research/ranker/RESULTS.md"',
    );
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/research/salience/RESULTS.md"',
    );
    const hood = card(HOOD, 'Source code');
    // A model that was trained and did not earn its place is said to be that.
    expect(hood).toContain(
      'at about the same cost it was not shown to be a better gate, so that score stays',
    );
    // And what "worth remembering" stood for in that measurement.
    expect(hood).toContain('taught on the turns a language model had made notes from');
    expect(hood).toContain('Neither is in the app.');
    // What went against the app is said, not only what went for it.
    expect(hood).toContain('matching words found more than the sentence model');
    expect(hood).toContain(
      "The app's own ranking, which also rewards recent turns, found far fewer than either",
    );
    // And what went for it.
    expect(hood).toContain(
      'the sentence model did better than it did on what was said, and no better than the best method there',
    );
    // Figures live in the reports. One copied here would go stale with the next run.
    expect(hood).not.toMatch(FIGURE);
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

  it('explains what leaves the browser', () => {
    expect(render('/app/about')).toContain('What leaves this browser');
  });

  it('says in the roadmap what is built and what only in part, and links to the measured results', () => {
    const html = render('/app/about');
    const stage = (from: string, to: string) => textBetween(html, from, to);
    expect(stage('1. Live demo', '2. Benchmark')).toContain('Built');
    expect(stage('2. Benchmark', '3. Trained models')).toContain('In part');
    expect(stage('3. Trained models', '4. Extras')).toContain('In part');
    expect(stage('4. Extras', 'What has been measured so far')).toContain('Planned');
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/research/salience/RESULTS.md"',
    );
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/apps/web/benchmark/RESULTS.md"',
    );
    expect(html).toContain(
      'href="https://github.com/BelhassenOuerghi/privatmemo/blob/main/research/ranker/RESULTS.md"',
    );
  });

  it('says what went against the app, and repeats no figure of the results', () => {
    const roadmap = textBetween(render('/app/about'), 'Roadmap', 'Source code');
    expect(roadmap).toContain('matching words found more than the sentence model this app uses');
    expect(roadmap).toContain('One thing went its way, in part');
    expect(roadmap).toContain('It did not find more than the best method found searching what was said');
    expect(roadmap).toContain('found far fewer than the sentence model alone');
    expect(roadmap).toContain('taking as such the turns a language model had made a note from');
    expect(roadmap).toContain(
      'it was not shown to let through more of the ones worth keeping, so the hand-written score stays',
    );
    expect(roadmap).toContain('nothing has been measured yet on the memories it extracts');
    // Figures live in the reports. One copied here would go stale with the next run.
    expect(roadmap).not.toMatch(FIGURE);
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
    // The server may have refused the request itself, or passed it on to a provider that did not answer.
    // The record cannot tell which, so the sentence must not claim either.
    expect(html).toMatch(/which may have passed it on to a model provider/);
    expect(html).not.toMatch(/any model provider that is connected/);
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
  it('does not say that no model was called, or that none is connected, when one may have received the prompt', () => {
    // A scripted reply can follow a prompt that a provider received and did not answer, or come before
    // any request at all, when the browser has no pass. Its own note says what it is, not why.
    const html = render('/app');
    expect(html).toContain('no model reply');
    expect(html).not.toContain('no model call');
    expect(DEMO_NOTICE).toBe('This is a scripted reply, written on this device, not by a language model.');
    expect(DEMO_NOTICE).not.toMatch(/because|since|connected|called|answered/i);
  });

  it('calls a provider configured, not ready or connected, since the server does not try it', () => {
    expect(STATE_LABEL.ready).toBe('Configured');
    expect(Object.values(STATE_LABEL).join(' ')).not.toMatch(/ready|connected|working|available/i);
  });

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

describe('the access form', () => {
  const withoutPass: Services = { ...services, api: { ...api, hasPass: () => false } };
  const renderWithoutPass = (path: string, initialData: AppData = data) =>
    renderToString(
      <AppProvider services={withoutPass} initialData={initialData}>
        <App initialPath={path} />
      </AppProvider>,
    );

  it('is shown under the message box until this browser has a pass, with its button disabled', () => {
    const html = renderWithoutPass('/app');
    expect(html).toContain('Get replies from a real language model');
    for (const label of ['Email', 'How did you hear about PrivatMemo?', 'What would you like to test?'])
      expect(html).toContain(`<span>${label}</span>`);
    expect(html).toMatch(/<button type="submit" class="btn" disabled="">Grab your free credits<\/button>/);
    expect(html.indexOf('id="message"')).toBeLessThan(html.indexOf('Get replies from a real language model'));
    expect(render('/app')).not.toContain('Grab your free credits');
  });

  it('says what is kept, where, for how long, and that nobody is emailed', () => {
    const fine = textBetween(renderWithoutPass('/app'), 'Your answers are stored', 'Grab your free credits');
    expect(fine).toContain('in the EU');
    expect(fine).toContain('Nobody will email you');
    expect(fine).toContain('deleted a year after the form');
    expect(fine).toContain('Usage page');
    expect(fine).not.toContain('at once');
  });

  it('enables its button only for an address and two answers', () => {
    const ok = { email: 'ada@example.org', heardFrom: 'A talk', wantsToTest: 'Recall' };
    expect(readyToSend(ok)).toBe(true);
    expect(readyToSend({ ...ok, email: ' Ada@Example.org ' })).toBe(true);
    for (const email of ['', 'ada', 'ada@example', 'ada@@example.org', 'a da@example.org'])
      expect(readyToSend({ ...ok, email }), email).toBe(false);
    expect(readyToSend({ ...ok, heardFrom: ' x ' })).toBe(false);
    expect(readyToSend({ ...ok, wantsToTest: '' })).toBe(false);
  });

  it('explains each refusal in words, without blaming the address for every one', () => {
    expect(Object.keys(PROBLEM).sort()).toEqual(['failed', 'invalid', 'limit', 'offline']);
    expect(PROBLEM.limit).toContain('tomorrow');
    expect(PROBLEM.invalid).toContain('2 to 200 characters');
    expect(PROBLEM.failed).not.toContain('reached');
  });

  it('says why its button is disabled, and that no model is configured when none is', () => {
    const html = renderWithoutPass('/app');
    expect(html).toContain('Fill in all three: an email address and two answers of at least 2 characters.');
    // The button waits for the server's own check; the browser's stricter one must not block the form.
    expect(html).toMatch(/<form[^>]*noValidate=""/);
  });

  it('says on the landing page what is kept: the answers to the form, for a year', () => {
    const card = textBetween(renderToString(<Landing onStart={() => {}} />), 'What we keep', 'Private mode');
    expect(card).toContain('Your answers to the access form, for a year');
    expect(card).not.toMatch(/Nothing you write\./);
  });

  it('is described on the Usage page: what is stored, and a way to delete it', () => {
    const withPass = textBetween(render('/app/usage'), 'Your answers to the access form', 'Recent replies');
    expect(withPass).toContain('Delete my answers');
    expect(withPass).toContain('Nobody will email you');
    const without = renderWithoutPass('/app/usage');
    expect(textBetween(without, 'Your answers to the access form', 'Recent replies')).toContain(
      'This browser holds no pass, so there is nothing here to delete',
    );
    expect(NO_PASS_HERE).toContain('deleted a year after their form');
    expect(textBetween(without, 'Model messages left today', 'Requests left today')).toContain(
      'This browser has no free credits yet',
    );
    expect(Object.keys(DELETE_RESULT).sort()).toEqual(['deleted', 'later', 'none']);
    expect(DELETE_RESULT.later).toContain('next time PrivatMemo opens');
  });

  it("puts the pass's messages, not the network's requests, in the sidebar", () => {
    expect(renderWithoutPass('/app')).toContain('No free credits yet');
    const html = render('/app');
    expect(html).toContain('Model messages left today');
    expect(html).not.toContain('Free requests left today');
  });

  it('is listed among what leaves the browser', () => {
    const about = textBetween(render('/app/about'), 'What leaves this browser', 'How memories are found');
    expect(about).toContain('Your answers to the access form');
    expect(about).toContain('Nothing, until this browser has free credits');
  });
});

describe('a reply scripted for want of a pass', () => {
  it('says in the Inspector that nothing was sent, and where the free credits are', () => {
    const noPassReply: AppData = {
      ...data,
      messages: messages.map((message) =>
        message.inspection
          ? {
              ...message,
              inspection: { ...message.inspection, sent: null, delivery: 'no-pass', extractionRequest: null },
            }
          : message,
      ),
    };
    const html = render('/app', noPassReply);
    expect(html).toContain('Nothing was sent: this browser held no pass from the access form');
    expect(html).not.toContain('no model answered');
    // The reply on the page carries the note, which gives no reason that could be wrong here.
    expect(html).toContain(DEMO_NOTICE);
  });
});

describe('noticeFor', () => {
  it('stays quiet when there is no model at all, or no pass yet, and explains the rest', () => {
    expect(noticeFor({ reason: 'no_model', posted: true })).toBeNull();
    expect(noticeFor({ reason: 'no_pass', posted: false })).toBeNull();
    expect(noticeFor({ reason: 'no_pass', posted: true })).toContain('no longer knows');
    // Another tab has already put a new pass in place: the next message uses it, so nothing to say.
    expect(noticeFor({ reason: 'no_pass', posted: true }, true)).toBeNull();
    expect(noticeFor({ reason: 'pass_used', posted: true })).toContain("today's model messages");
    expect(noticeFor({ reason: 'quota', posted: true })).toContain('budget');
    expect(noticeFor({ reason: 'offline', posted: false })).toContain('could not be reached');
  });
});
