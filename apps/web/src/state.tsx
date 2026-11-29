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
import type { Coordination } from './lib/coordination';
import type { AppData, AppStore } from './storage/store';

export interface Services {
  store: AppStore;
  api: ApiClient;
  /** Chooses between the sentence model and word matching, turn by turn. */
  embedders: EmbedderSwitch;
  /** Keeps several open tabs from working against each other. */
  coordination: Coordination;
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
   * True while a reply is being written in this tab. Its controls for changing stored data
   * (forget, import, erase, switching companion) are disabled until it is done. Across tabs,
   * such changes take turns: see `Coordination`.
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

export function AppProvider({
  services,
  initialData = null,
  children,
}: {
  services: Services;
  initialData?: AppData | null;
  children: ReactNode;
}) {
  const { store, api, embedders, coordination } = services;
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
  // The memory behind the Undo, with the set of data it came from (the creation time of its profile).
  // Kept in a ref as well as in state, so Undo acts on the latest one whenever it is called.
  const forgotten = useRef<{ memory: Memory; origin: number } | null>(null);
  const rememberForgotten = useCallback((entry: { memory: Memory; origin: number } | null) => {
    forgotten.current = entry;
    setLastForgotten(entry?.memory ?? null);
  }, []);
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

  /**
   * Makes one change to stored data. No other tab can write while it runs, and it starts from
   * what storage holds at that moment, not from this tab's possibly older copy. Whether it
   * succeeds or fails part-way, this tab then shows what storage holds and the other tabs are
   * told to look again. The lock is held for this one read-and-write only.
   */
  const change = useCallback(
    async <T,>(work: (stored: AppData) => Promise<T>): Promise<T> => {
      try {
        return await coordination.exclusive(async () => {
          try {
            return await work(await store.load());
          } finally {
            const after = await store.load().catch(() => null);
            if (after && mounted.current) setData(after);
          }
        });
      } finally {
        coordination.announce();
      }
    },
    [coordination, store],
  );

  // Another tab changed something: show what storage holds now. A failed read here changes
  // nothing on screen: this tab's own data is still valid, and it is not this tab's storage
  // that broke. A reply being written here ends by reading storage itself, so it is left alone.
  // What was forgotten here can no longer be restored with one click.
  useEffect(
    () =>
      coordination.onChange(() => {
        rememberForgotten(null);
        if (busyRef.current) return;
        store.load().then(
          (loaded) => {
            if (mounted.current && !busyRef.current) setData(loaded);
          },
          () => {},
        );
      }),
    [coordination, store, rememberForgotten],
  );

  const start = useCallback(
    (name: string, companion: Persona) =>
      change(async () => {
        const companions = [...STARTER_PERSONAS];
        if (!companions.some((persona) => persona.id === companion.id)) companions.push(companion);
        for (const persona of companions) await store.saveCompanion(persona);
        await store.saveProfile({
          name,
          createdAt: Date.now(),
          activeCompanionId: companion.id,
          tourStep: 1,
        });
      }),
    [change, store],
  );

  const selectCompanion = useCallback(
    async (id: string) => {
      if (busyRef.current || dataRef.current?.profile?.activeCompanionId === id) return;
      await change(async ({ profile, companions }) => {
        if (profile && companions.some((persona) => persona.id === id)) {
          await store.saveProfile({ ...profile, activeCompanionId: id });
        }
      });
    },
    [change, store],
  );

  const setTourStep = useCallback(
    async (step: number) => {
      if (dataRef.current?.profile?.tourStep === step) return;
      await change(async ({ profile }) => {
        if (profile && profile.tourStep !== step) await store.saveProfile({ ...profile, tourStep: step });
      });
    },
    [change, store],
  );

  const send = useCallback(
    async (text: string) => {
      const shown = dataRef.current;
      const companionId = shown?.profile?.activeCompanionId;
      if (!shown?.profile || !companionId || busyRef.current || text.trim() === '') return;

      busyRef.current = true;
      setNotice(null);
      setPending({ companionId, userText: text.trim(), text: '' });
      try {
        // What storage holds now, whatever this tab last saw.
        const stored = await coordination.exclusive(() => store.load());
        const companion = stored.companions.find((persona) => persona.id === companionId);
        // Another tab may have erased everything since this tab last looked.
        if (!stored.profile || !companion) return;

        // The turn belongs to this set of data. If another tab erases or replaces it while the
        // reply is being written, nothing more of this turn is stored.
        const origin = stored.profile.createdAt;
        const knownAtStart = new Set(stored.memories.map((memory) => memory.id));
        const write = (work: (current: AppData) => Promise<void>) =>
          coordination
            .exclusive(async () => {
              const current = await store.load();
              if (current.profile?.createdAt === origin) await work(current);
            })
            .finally(() => coordination.announce());
        const turnStore: AppStore = {
          load: () => store.load(),
          saveProfile: (profile) => store.saveProfile(profile),
          saveCompanion: (persona) => store.saveCompanion(persona),
          deleteMemory: (id) => store.deleteMemory(id),
          replaceAll: (data) => store.replaceAll(data),
          clear: () => store.clear(),
          saveMessage: (message) => write(() => store.saveMessage(message)),
          // A memory that another tab removed while this reply was being written stays removed:
          // only memories that are still stored, or that this turn created, are saved.
          saveMemories: (memories) =>
            write((current) => {
              const present = new Set(current.memories.map((memory) => memory.id));
              return store.saveMemories(
                memories.filter((memory) => present.has(memory.id) || !knownAtStart.has(memory.id)),
              );
            }),
        };

        // Later than every stored message, whichever tab wrote it, and never the same value twice.
        // `load()` returns messages oldest first, so the last one is the latest.
        let lastStamp = stored.messages.at(-1)?.createdAt ?? 0;
        const stamp = () => {
          lastStamp = Math.max(clock(), lastStamp + 1);
          return lastStamp;
        };

        const result = await sendMessage(
          {
            store: turnStore,
            api,
            // Taken once: the model may finish loading, or stop, while this turn is running.
            embedder: embedders.forMessage(text),
            fallbackEmbedder: embedders.fallback,
            now: clock,
            stamp,
            newId: () => crypto.randomUUID(),
          },
          {
            text,
            companion,
            userName: stored.profile.name,
            history: stored.messages.filter((message) => message.companionId === companion.id),
            memories: stored.memories,
            onDelta: (soFar) => setPending((reply) => (reply ? { ...reply, text: soFar } : reply)),
          },
        );
        // The tour moves on after the first message, unless it was skipped while the reply was being written.
        await write(async ({ profile }) => {
          if (profile?.tourStep === 1) await store.saveProfile({ ...profile, tourStep: 2 });
        });

        if (result.unavailable && result.unavailable.reason !== 'no_model') {
          setNotice(NOTICES[result.unavailable.reason]);
        }
        void api.health().then((status) => {
          if (mounted.current) setHealth(status);
        });
      } catch {
        setNotice(NOTICES.failed);
      } finally {
        // Whatever happened, show what the browser actually holds, and tell the other tabs.
        const after = await store.load().catch(() => null);
        if (after && mounted.current) setData(after);
        coordination.announce();
        busyRef.current = false;
        setPending(null);
      }
    },
    [coordination, store, api, embedders, clock],
  );

  const forget = useCallback(
    async (id: string) => {
      if (busyRef.current) return;
      const entry = await change(async ({ memories, profile }) => {
        const memory = memories.find((item) => item.id === id);
        if (!memory || !profile) return null;
        await store.deleteMemory(id);
        return { memory, origin: profile.createdAt };
      });
      if (entry) rememberForgotten(entry);
    },
    [change, store, rememberForgotten],
  );

  const undoForget = useCallback(async () => {
    const entry = forgotten.current;
    if (busyRef.current || !entry) return;
    await change(async ({ profile }) => {
      // Only back into the data it was taken from. If that was erased, or replaced by an import,
      // in the meantime, there is nothing to undo.
      if (profile?.createdAt === entry.origin) await store.saveMemories([entry.memory]);
    });
    rememberForgotten(null);
  }, [change, store, rememberForgotten]);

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
      await change(async () => {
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
        // Read back what was stored: a file can name a companion it does not contain.
        const stored = await store.load();
        const first = stored.companions[0];
        if (
          stored.profile &&
          first &&
          !stored.companions.some((persona) => persona.id === stored.profile?.activeCompanionId)
        ) {
          await store.saveProfile({ ...stored.profile, activeCompanionId: first.id });
        }
      });
      rememberForgotten(null);
    },
    [change, store, rememberForgotten],
  );

  const eraseEverything = useCallback(async () => {
    if (busyRef.current) return;
    await change(() => store.clear());
    rememberForgotten(null);
    setNotice(null);
  }, [change, store, rememberForgotten]);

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
