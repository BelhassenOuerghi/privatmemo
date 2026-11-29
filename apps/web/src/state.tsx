import {
  createExport,
  type Embedder,
  type ExportFile,
  type Memory,
  type Persona,
  STARTER_PERSONAS,
} from '@privatmemo/core';
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import type { ApiClient, Health } from './lib/api';
import { sendMessage } from './lib/chatController';
import type { AppData, AppStore, Profile } from './storage/store';

export interface Services {
  store: AppStore;
  api: ApiClient;
  embedder: Embedder;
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
  pending: PendingReply | null;
  health: Health | null;
  /** A one-line explanation when the model could not be used. */
  notice: string | null;
  /** The memory most recently forgotten, kept so the action can be undone. */
  lastForgotten: Memory | null;
  embedderId: string;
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

const AppContext = createContext<AppContextValue | null>(null);

export function useApp(): AppContextValue {
  const value = useContext(AppContext);
  if (!value) throw new Error('useApp must be used inside <AppProvider>');
  return value;
}

const NOTICES = {
  quota:
    "Today's free model budget is used up, so replies are scripted until it resets at midnight UTC. Your memory still works.",
  offline: 'The model service could not be reached, so this reply is scripted. Your memory still works.',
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
  const { store, api, embedder } = services;
  const [data, setData] = useState<AppData | null>(initialData);
  const [pending, setPending] = useState<PendingReply | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [lastForgotten, setLastForgotten] = useState<Memory | null>(null);

  // Actions read the latest data through a ref, so they never act on a stale snapshot.
  const dataRef = useRef(data);
  dataRef.current = data;
  const busyRef = useRef(false);

  useEffect(() => {
    let cancelled = false;
    void store.load().then((loaded) => {
      if (!cancelled) setData(loaded);
    });
    void api.health().then((result) => {
      if (!cancelled) setHealth(result);
    });
    return () => {
      cancelled = true;
    };
  }, [store, api]);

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
      setData((current) => ({
        profile,
        companions,
        messages: current?.messages ?? [],
        memories: current?.memories ?? [],
      }));
    },
    [store],
  );

  const selectCompanion = useCallback(
    async (id: string) => {
      const profile = dataRef.current?.profile;
      if (profile && profile.activeCompanionId !== id)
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
          { store, api, embedder, now: () => Date.now(), newId: () => crypto.randomUUID() },
          {
            text,
            companion,
            userName: profile.name,
            history: current.messages.filter((message) => message.companionId === companion.id),
            memories: current.memories,
            onDelta: (soFar) => setPending((reply) => (reply ? { ...reply, text: soFar } : reply)),
          },
        );
        setData((latest) =>
          latest
            ? {
                ...latest,
                messages: [...latest.messages, result.userMessage, result.reply],
                memories: result.memories,
              }
            : latest,
        );
        if (result.unavailable && result.unavailable.reason !== 'no_model') {
          setNotice(NOTICES[result.unavailable.reason]);
        }
        if (profile.tourStep === 1) await saveProfile({ ...profile, tourStep: 2 });
        void api.health().then(setHealth);
      } finally {
        busyRef.current = false;
        setPending(null);
      }
    },
    [store, api, embedder, saveProfile],
  );

  const forget = useCallback(
    async (id: string) => {
      const memory = dataRef.current?.memories.find((item) => item.id === id);
      if (!memory) return;
      await store.deleteMemory(id);
      setLastForgotten(memory);
      setData((current) =>
        current ? { ...current, memories: current.memories.filter((item) => item.id !== id) } : current,
      );
    },
    [store],
  );

  const undoForget = useCallback(async () => {
    if (!lastForgotten) return;
    await store.saveMemories([lastForgotten]);
    setData((current) =>
      current
        ? {
            ...current,
            memories: [...current.memories, lastForgotten].sort((a, b) => a.createdAt - b.createdAt),
          }
        : current,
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
      const companions = file.companions.length > 0 ? file.companions : [...STARTER_PERSONAS];
      const next: AppData = {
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
      };
      await store.replaceAll(next);
      setLastForgotten(null);
      setData(next);
    },
    [store],
  );

  const eraseEverything = useCallback(async () => {
    await store.clear();
    setLastForgotten(null);
    setNotice(null);
    setData({ profile: null, companions: [], messages: [], memories: [] });
  }, [store]);

  const dismissNotice = useCallback(() => setNotice(null), []);

  const value = useMemo<AppContextValue>(
    () => ({
      data,
      pending,
      health,
      notice,
      lastForgotten,
      embedderId: embedder.id,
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
      pending,
      health,
      notice,
      lastForgotten,
      embedder.id,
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
