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
import type { ApiClient, Health } from './lib/api';
import { sendMessage } from './lib/chatController';
import { monotonicClock } from './lib/clock';
import type { AppData, AppStore, Profile } from './storage/store';

export interface Services {
  store: AppStore;
  api: ApiClient;
  /** Chooses between the sentence model and word matching, turn by turn. */
  embedders: EmbedderSwitch;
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
  /** A one-line explanation when something could not be done as usual. */
  notice: string | null;
  /** The memory most recently forgotten, kept so the action can be undone. */
  lastForgotten: Memory | null;
  /** How memories are being found right now. */
  recall: RecallState;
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
  eraseEverything(): Promise<void>;
  dismissNotice(): void;
}

export const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside <AppProvider>');
  return value;
}

const NOTICES = {
  quota:
    "Today's free model budget is used up, so replies are scripted until it resets at midnight UTC. Your memory still works.",
  offline: 'The model service could not be reached, so this reply is scripted. Your memory still works.',
  failed:
    'Something went wrong while this browser was saving. What was saved is shown below; please send your message again.',
} as const;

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
  const { store, api, embedders } = services;
  const recall = useSyncExternalStore(embedders.subscribe, embedders.state, embedders.state);
  const [data, setData] = useState<AppData | null>(initialData);
  const [storageFailed, setStorageFailed] = useState(false);
  const [pending, setPending] = useState<PendingReply | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastForgotten, setLastForgotten] = useState<Memory | null>(null);

  // Actions read the latest data through a ref, so they never act on a stale snapshot.
  const dataRef = useRef(data);
  dataRef.current = data;
  const busyRef = useRef(false);
  // One clock for everything this session stores, so no two messages share a timestamp.
  const clock = useRef(monotonicClock()).current;
  const mounted = useRef(true);

  const loadFromStorage = useCallback(() => {
    setStorageFailed(false);
    store.load().then(
      (loaded) => {
        if (mounted.current) setData(loaded);
      },
      () => {
        if (mounted.current) setStorageFailed(true);
      },
    );
  }, [store]);

  useEffect(() => {
    mounted.current = true;
    loadFromStorage();
    void api.health().then((result) => {
      if (mounted.current) setHealth(result);
    });
    return () => {
      mounted.current = false;
    };
  }, [loadFromStorage, api]);

  const startRecall = useCallback(() => embedders.start(), [embedders]);

  const saveProfile = useCallback(
    async (profile: Profile) => {
      await store.saveProfile(profile);
      setData((current) => (current ? { ...current, profile } : current));
    },
    [store],
  );

  const start = useCallback(
    async (name: string, companion: Persona) => {
      const companions = [...STARTER_PERSONAS];
      if (!companions.some((persona) => persona.id === companion.id)) companions.push(companion);
      for (const persona of companions) await store.saveCompanion(persona);
      const profile: Profile = { name, createdAt: Date.now(), activeCompanionId: companion.id, tourStep: 1 };
      await store.saveProfile(profile);
      setData(await store.load());
    },
    [store],
  );

  const selectCompanion = useCallback(
    async (id: string) => {
      const profile = dataRef.current?.profile;
      if (busyRef.current || !profile || profile.activeCompanionId === id) return;
      await saveProfile({ ...profile, activeCompanionId: id });
    },
    [saveProfile],
  );

  const setTourStep = useCallback(
    async (step: number) => {
      const profile = dataRef.current?.profile;
      if (profile && profile.tourStep !== step) await saveProfile({ ...profile, tourStep: step });
    },
    [saveProfile],
  );

  const send = useCallback(
    async (text: string) => {
      const current = dataRef.current;
      const profile = current?.profile;
      const companion = current?.companions.find((persona) => persona.id === profile?.activeCompanionId);
      if (!current || !profile || !companion || busyRef.current || text.trim() === '') return;

      busyRef.current = true;
      setNotice(null);
      setPending({ companionId: companion.id, userText: text.trim(), text: '' });
      try {
        const result = await sendMessage(
          {
            store,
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
          },
        );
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
        if (result.unavailable && result.unavailable.reason !== 'no_model') {
          setNotice(NOTICES[result.unavailable.reason]);
        }
        // Read the profile again: the tour may have been skipped while the reply was being written.
        const latestProfile = dataRef.current?.profile;
        if (latestProfile?.tourStep === 1) await saveProfile({ ...latestProfile, tourStep: 2 });
        void api.health().then((status) => {
          if (mounted.current) setHealth(status);
        });
      } catch {
        // Show what the browser actually holds (the message, and the reply if it got that far), and say so.
        const saved = await store.load().catch(() => null);
        if (saved) setData(saved);
        setNotice(NOTICES.failed);
      } finally {
        busyRef.current = false;
        setPending(null);
      }
    },
    [store, api, embedders, saveProfile, clock],
  );

  const forget = useCallback(
    async (id: string) => {
      const memory = dataRef.current?.memories.find((item) => item.id === id);
      if (busyRef.current || !memory) return;
      await store.deleteMemory(id);
      setLastForgotten(memory);
      setData((current) =>
        current ? { ...current, memories: current.memories.filter((item) => item.id !== id) } : current,
      );
    },
    [store],
  );

  const undoForget = useCallback(async () => {
    if (busyRef.current || !lastForgotten) return;
    await store.saveMemories([lastForgotten]);
    setData((current) =>
      current ? { ...current, memories: mergeMemories(current.memories, [lastForgotten]) } : current,
    );
    setLastForgotten(null);
  }, [store, lastForgotten]);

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
      if (busyRef.current) return;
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
    [store],
  );

  const eraseEverything = useCallback(async () => {
    if (busyRef.current) return;
    await store.clear();
    setLastForgotten(null);
    setNotice(null);
    setData({ profile: null, companions: [], messages: [], memories: [] });
  }, [store]);

  const dismissNotice = useCallback(() => setNotice(null), []);

  const value = useMemo<AppContextValue>(
    () => ({
      data,
      storageFailed,
      retryStorage: loadFromStorage,
      pending,
      busy: pending !== null,
      health,
      notice,
      lastForgotten,
      recall,
      startRecall,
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
      health,
      notice,
      lastForgotten,
      recall,
      startRecall,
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
