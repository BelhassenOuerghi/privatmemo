import { createExport, type ExportFile, type Memory, type Persona, STARTER_PERSONAS } from '@privatmemo/core';
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import type { EmbedderSwitch, RecallState } from './embedding/embedderSwitch';
import type { TabActivity, TabStatus } from './lib/activity';
import type { AccessAnswers, AccessResult, ApiClient, DeleteResult, Health } from './lib/api';
import { sendMessage } from './lib/chatController';
import { monotonicClock } from './lib/clock';
import type { AppData, AppStore, Profile } from './storage/store';

export interface Services {
  store: AppStore;
  api: ApiClient;
  /** Chooses between the sentence model and word matching, turn by turn. */
  embedders: EmbedderSwitch;
  /** Makes sure only one tab of the app changes stored data at a time. */
  activity: TabActivity;
}

export interface PendingReply {
  companionId: string;
  userText: string;
  /** The reply so far, while the model is writing. */
  text: string;
}

export interface AppContextValue {
  /** Null until the browser's storage has been read. */
  data: AppData | null;
  /** True when the browser's storage could not be read at all. */
  storageFailed: boolean;
  retryStorage(): void;
  pending: PendingReply | null;
  /**
   * True while a reply is being written. Actions that change stored data
   * (forget, import, erase, switching companion) do nothing until it is done,
   * so a reply can never be written into data that has changed underneath it.
   */
  busy: boolean;
  health: Health | null;
  /** Whether this browser holds an access pass. Without one, replies are scripted and nothing is sent. */
  hasPass: boolean;
  /** Sends the access form, and on success says how many model messages a day the pass gives. */
  requestAccess(answers: AccessAnswers): Promise<AccessResult>;
  /** Stops using this browser's pass, and deletes its answers to the access form on the server. */
  deleteAccess(): Promise<DeleteResult>;
  /** A one-line explanation when something could not be done as usual. */
  notice: string | null;
  /** The memory most recently forgotten, kept so the action can be undone. */
  lastForgotten: Memory | null;
  /** How memories are being found right now. */
  recall: RecallState;
  /** The message being typed. Kept here, not in the chat page, so it survives the tab being paused. */
  draft: string;
  setDraft(text: string): void;
  /**
   * Whether this tab is the one in use. Only one tab changes stored data at a time; a tab that
   * is `elsewhere` is paused and shows a notice instead of the app.
   */
  tab: TabStatus;
  /** Makes this the tab in use, taking over from whichever tab was, and reads storage again. */
  takeOver(): Promise<void>;
  /**
   * Begins loading the sentence model. The app calls it when the app itself is opened, not on the
   * landing page: the model is about 36 MiB on a first visit, and a visitor who only reads the
   * landing page should not pay for it.
   */
  startRecall(): void;
  start(name: string, companion: Persona): Promise<void>;
  selectCompanion(id: string): Promise<void>;
  send(text: string): Promise<void>;
  forget(id: string): Promise<void>;
  undoForget(): Promise<void>;
  exportData(): ExportFile | null;
  importData(file: ExportFile): Promise<void>;
  setTourStep(step: number): Promise<void>;
  /** Resolves to false when this browser's storage could not be erased. */
  eraseEverything(): Promise<boolean>;
  dismissNotice(): void;
}

/** Thrown inside a turn when its tab is no longer the one in use. Not a failure: the turn just ends. */
class TurnAbandoned extends Error {}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside <AppProvider>');
  return value;
}

const NOTICES = {
  quota:
    "Today's free model budget is used up, so replies are scripted until it resets at midnight UTC. Your memory still works.",
  pass_used:
    "You have used today's model messages, so replies are scripted until midnight UTC. Your memory still works.",
  no_pass:
    "The server no longer knows this browser's access pass, so this reply is scripted. Fill the form again for replies from a model.",
  offline: 'The model service could not be reached, so this reply is scripted. Your memory still works.',
  eraseFailed: 'This browser could not be erased. What it still holds is shown below; please try again.',
  failed:
    'Something went wrong while this browser was saving. What was saved is shown below; please send your message again.',
} as const;

/**
 * The notice for a reply that no model wrote, or null when none is needed: when no model is configured
 * at all, or when this browser simply has no pass yet, which the access form under the message box says.
 * A pass the server refused needs no notice either when another tab has already put a new one in its
 * place (`hasPassNow`): the next message uses that.
 */
export function noticeFor(
  unavailable: {
    reason: Exclude<keyof typeof NOTICES, 'failed' | 'eraseFailed'> | 'no_model';
    posted: boolean;
  },
  hasPassNow = false,
): string | null {
  if (unavailable.reason === 'no_model') return null;
  if (unavailable.reason === 'no_pass' && (!unavailable.posted || hasPassNow)) return null;
  return NOTICES[unavailable.reason];
}

const byTimeThenId = (a: Memory, b: Memory) => a.createdAt - b.createdAt || a.id.localeCompare(b.id);

/** Applies the memories one turn added or changed to the current list, by id. */
function mergeMemories(current: readonly Memory[], changed: readonly Memory[]): Memory[] {
  const merged = new Map(current.map((memory) => [memory.id, memory]));
  for (const memory of changed) merged.set(memory.id, memory);
  return [...merged.values()].sort(byTimeThenId);
}

export function AppProvider({
  services,
  initialData = null,
  children,
}: {
  services: Services;
  initialData?: AppData | null;
  children: ReactNode;
}) {
  const { store, api, embedders, activity } = services;
  const tab = useSyncExternalStore(activity.subscribe, activity.status, activity.status);
  const hasPass = useSyncExternalStore(api.onPassChange, api.hasPass, api.hasPass);
  const recall = useSyncExternalStore(embedders.subscribe, embedders.state, embedders.state);
  const [data, setData] = useState<AppData | null>(initialData);
  const [storageFailed, setStorageFailed] = useState(false);
  const [pending, setPending] = useState<PendingReply | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastForgotten, setLastForgotten] = useState<Memory | null>(null);
  const [draft, setDraft] = useState('');

  // Actions read the latest data through a ref, so they never act on a stale snapshot.
  const dataRef = useRef(data);
  dataRef.current = data;
  const busyRef = useRef(false);
  // One clock for everything this session stores, so no two messages share a timestamp.
  const clock = useRef(monotonicClock()).current;
  const mounted = useRef(true);

  const loadFromStorage = useCallback(() => {
    setStorageFailed(false);
    return store.load().then(
      (loaded) => {
        if (mounted.current) setData(loaded);
      },
      () => {
        if (mounted.current) setStorageFailed(true);
      },
    );
  }, [store]);

  // Status checks can overlap (on load, when the pass changes, after a reply). Only the answer to the
  // latest one is shown, whichever order they come back in.
  const healthAsked = useRef(0);
  const refreshHealth = useCallback(() => {
    const asked = ++healthAsked.current;
    void api.health().then((status) => {
      if (mounted.current && asked === healthAsked.current) setHealth(status);
    });
  }, [api]);

  useEffect(() => {
    mounted.current = true;
    void loadFromStorage();
    refreshHealth();
    // Deletions the server could not be reached for, after an erase or "Delete my answers".
    void api.finishDeletions();
    // When the pass changes (the form, a deletion, or another tab), what it has left changes too.
    const stopListening = api.onPassChange(refreshHealth);
    return () => {
      mounted.current = false;
      stopListening();
    };
  }, [loadFromStorage, api, refreshHealth]);

  const startRecall = useCallback(() => embedders.start(), [embedders]);

  /**
   * True when this tab may change stored data. A tab that has not asked yet becomes the active
   * one here. A tab that another tab took over from does not take it back by itself: it stays
   * paused until the person asks for it with `takeOver`.
   */
  // True from the moment this tab becomes the one in use again until it has read storage. What
  // it shows in between is its old copy, and nothing may be written from that.
  const catchingUp = useRef(false);

  /**
   * True when this tab may change stored data. A tab that has not asked yet becomes the active
   * one here. A tab that another tab took over from does not take it back by itself: it stays
   * paused until the person asks for it with `takeOver`.
   */
  const mayWrite = useCallback(async () => {
    if (activity.status() === 'elsewhere' || catchingUp.current) return false;
    await activity.claim();
    return activity.status() === 'active' && !catchingUp.current;
  }, [activity]);

  const takeOver = useCallback(async () => {
    catchingUp.current = true;
    try {
      await activity.claim();
      await loadFromStorage();
    } finally {
      catchingUp.current = false;
    }
  }, [activity, loadFromStorage]);

  // This tab became the active one again by itself, because the other tab was closed: what it
  // shows may be out of date, so it reads storage again.
  const wasElsewhere = useRef(false);
  useEffect(
    () =>
      activity.subscribe(() => {
        const status = activity.status();
        if (status === 'elsewhere') {
          wasElsewhere.current = true;
          setLastForgotten(null);
        } else if (status === 'active' && wasElsewhere.current) {
          wasElsewhere.current = false;
          catchingUp.current = true;
          void loadFromStorage().finally(() => {
            catchingUp.current = false;
          });
        }
      }),
    [activity, loadFromStorage],
  );

  const saveProfile = useCallback(
    async (profile: Profile) => {
      await store.saveProfile(profile);
      setData((current) => (current ? { ...current, profile } : current));
    },
    [store],
  );

  const start = useCallback(
    async (name: string, companion: Persona) => {
      if (!(await mayWrite())) return;
      const companions = [...STARTER_PERSONAS];
      if (!companions.some((persona) => persona.id === companion.id)) companions.push(companion);
      for (const persona of companions) await store.saveCompanion(persona);
      const profile: Profile = { name, createdAt: Date.now(), activeCompanionId: companion.id, tourStep: 1 };
      await store.saveProfile(profile);
      setData(await store.load());
    },
    [store, mayWrite],
  );

  const selectCompanion = useCallback(
    async (id: string) => {
      const profile = dataRef.current?.profile;
      if (busyRef.current || !profile || profile.activeCompanionId === id) return;
      if (!(await mayWrite())) return;
      await saveProfile({ ...profile, activeCompanionId: id });
    },
    [saveProfile, mayWrite],
  );

  const setTourStep = useCallback(
    async (step: number) => {
      const profile = dataRef.current?.profile;
      if (!profile || profile.tourStep === step || !(await mayWrite())) return;
      await saveProfile({ ...profile, tourStep: step });
    },
    [saveProfile, mayWrite],
  );

  const send = useCallback(
    async (text: string) => {
      const current = dataRef.current;
      const profile = current?.profile;
      const companion = current?.companions.find((persona) => persona.id === profile?.activeCompanionId);
      if (!current || !profile || !companion || busyRef.current || text.trim() === '') return;

      busyRef.current = true;
      if (!(await mayWrite())) {
        busyRef.current = false;
        return;
      }
      setNotice(null);
      setPending({ companionId: companion.id, userText: text.trim(), text: '' });

      // If another tab takes over while this reply is being written, the turn ends there: its
      // open requests are given up, and nothing more of it is sent or stored.
      const stop = new AbortController();
      const stopWatching = activity.subscribe(() => {
        if (activity.status() !== 'active') stop.abort();
      });
      const whileActive =
        <T,>(write: (value: T) => Promise<void>) =>
        (value: T) => {
          // Once paused, always ended: the tab may be in use again by now, but what this turn would
          // write was worked out from the copy it had before, and storage may have changed since.
          if (stop.signal.aborted || activity.status() !== 'active') throw new TurnAbandoned();
          return write(value);
        };
      try {
        const result = await sendMessage(
          {
            store: {
              saveMessage: whileActive((message) => store.saveMessage(message)),
              saveMemories: whileActive((memories) => store.saveMemories(memories)),
            },
            api,
            // Taken once: the model may finish loading, or stop, while this turn is running.
            embedder: embedders.forMessage(text),
            fallbackEmbedder: embedders.fallback,
            now: clock,
            newId: () => crypto.randomUUID(),
          },
          {
            text,
            companion,
            userName: profile.name,
            history: current.messages.filter((message) => message.companionId === companion.id),
            memories: current.memories,
            onDelta: (soFar) => setPending((reply) => (reply ? { ...reply, text: soFar } : reply)),
            signal: stop.signal,
          },
        );
        if (stop.signal.aborted) throw new TurnAbandoned();
        // Applied to whatever the state is now, by id, never by replacing the whole list.
        setData((latest) =>
          latest
            ? {
                ...latest,
                messages: [...latest.messages, result.userMessage, result.reply],
                memories: mergeMemories(latest.memories, result.changedMemories),
              }
            : latest,
        );
        const notice = result.unavailable ? noticeFor(result.unavailable, api.hasPass()) : null;
        if (notice) setNotice(notice);
        // Read the profile again: the tour may have been skipped while the reply was being written.
        const latestProfile = dataRef.current?.profile;
        if (latestProfile?.tourStep === 1 && activity.status() === 'active' && !stop.signal.aborted) {
          await saveProfile({ ...latestProfile, tourStep: 2 });
        }
        // Only a turn that reached the server can have changed what is left. One that sent nothing does
        // not ask either, so the server does not learn when a message was written.
        if (!result.unavailable || result.unavailable.posted) refreshHealth();
      } catch (error) {
        // A turn that ended because another tab took over is not a failure. That tab shows what
        // is stored; this one is paused and reads storage again when it is used next.
        if (!(error instanceof TurnAbandoned)) {
          // Show what the browser actually holds (the message, and the reply if it got that far), and say so.
          const saved = await store.load().catch(() => null);
          if (saved) setData(saved);
          setNotice(NOTICES.failed);
        }
      } finally {
        stopWatching();
        busyRef.current = false;
        setPending(null);
      }
    },
    [store, api, embedders, saveProfile, clock, activity, mayWrite, refreshHealth],
  );

  const forget = useCallback(
    async (id: string) => {
      const memory = dataRef.current?.memories.find((item) => item.id === id);
      if (busyRef.current || !memory || !(await mayWrite())) return;
      await store.deleteMemory(id);
      setLastForgotten(memory);
      setData((current) =>
        current ? { ...current, memories: current.memories.filter((item) => item.id !== id) } : current,
      );
    },
    [store, mayWrite],
  );

  const undoForget = useCallback(async () => {
    if (busyRef.current || !lastForgotten || !(await mayWrite())) return;
    await store.saveMemories([lastForgotten]);
    setData((current) =>
      current ? { ...current, memories: mergeMemories(current.memories, [lastForgotten]) } : current,
    );
    setLastForgotten(null);
  }, [store, lastForgotten, mayWrite]);

  const exportData = useCallback((): ExportFile | null => {
    const current = dataRef.current;
    if (!current?.profile) return null;
    return createExport({
      profileName: current.profile.name,
      companions: current.companions,
      memories: current.memories,
      messages: current.messages,
    });
  }, []);

  const importData = useCallback(
    async (file: ExportFile) => {
      if (busyRef.current || !(await mayWrite())) return;
      const companions = file.companions.length > 0 ? file.companions : [...STARTER_PERSONAS];
      await store.replaceAll({
        profile: {
          name: file.profile.name,
          createdAt: Date.now(),
          activeCompanionId: companions[0]?.id ?? '',
          tourStep: 0,
        },
        companions,
        // Vectors are not part of the export; they are recomputed on the next message.
        memories: file.memories.map((memory) => ({ ...memory })),
        messages: file.messages.map((message) => ({ ...message })),
      });
      // Read back what was stored, so the screen shows exactly what the browser now holds.
      const stored = await store.load();
      const first = stored.companions[0];
      if (
        stored.profile &&
        first &&
        !stored.companions.some((c) => c.id === stored.profile?.activeCompanionId)
      ) {
        stored.profile = { ...stored.profile, activeCompanionId: first.id };
        await store.saveProfile(stored.profile);
      }
      setLastForgotten(null);
      setData(stored);
    },
    [store, mayWrite],
  );

  // Health is read again by the pass listener above, whenever these change the pass.
  const requestAccess = useCallback((answers: AccessAnswers) => api.requestAccess(answers), [api]);
  const deleteAccess = useCallback(() => api.deleteAccess(), [api]);

  const [erasing, setErasing] = useState(false);
  const eraseEverything = useCallback(async () => {
    if (busyRef.current || !(await mayWrite())) return false;
    busyRef.current = true;
    setErasing(true);
    try {
      // The answers to the access form, the one thing about this visitor kept anywhere else. The pass
      // stops being used at once, before anything is sent, even if erasing below fails. The deletion is
      // not waited for: if the server cannot be reached, it is tried again the next time the app opens.
      void api.deleteAccess();
      await store.clear();
      setLastForgotten(null);
      setNotice(null);
      setData({ profile: null, companions: [], messages: [], memories: [] });
      return true;
    } catch {
      // Show what the browser still holds, and say so.
      const saved = await store.load().catch(() => null);
      if (saved) setData(saved);
      setNotice(NOTICES.eraseFailed);
      return false;
    } finally {
      busyRef.current = false;
      setErasing(false);
    }
  }, [store, api, mayWrite]);

  const dismissNotice = useCallback(() => setNotice(null), []);

  const value = useMemo<AppContextValue>(
    () => ({
      data,
      storageFailed,
      retryStorage: loadFromStorage,
      pending,
      busy: pending !== null || erasing,
      health,
      hasPass,
      requestAccess,
      deleteAccess,
      notice,
      lastForgotten,
      recall,
      draft,
      setDraft,
      startRecall,
      tab,
      takeOver,
      start,
      selectCompanion,
      send,
      forget,
      undoForget,
      exportData,
      importData,
      setTourStep,
      eraseEverything,
      dismissNotice,
    }),
    [
      data,
      storageFailed,
      loadFromStorage,
      pending,
      erasing,
      health,
      hasPass,
      requestAccess,
      deleteAccess,
      notice,
      lastForgotten,
      recall,
      draft,
      startRecall,
      tab,
      takeOver,
      start,
      selectCompanion,
      send,
      forget,
      undoForget,
      exportData,
      importData,
      setTourStep,
      eraseEverything,
      dismissNotice,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}
