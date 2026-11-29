import { Credit, REPOSITORY_URL } from '../components/Brand';
import { describeRecall } from '../embedding/describe';
import { useApp } from '../state';

const STAGES: { name: string; delivers: string; done: boolean }[] = [
  {
    name: '1. Live demo',
    delivers:
      'The memory engine, the edge API with provider fallback, and this app with the Memory Inspector.',
    done: true,
  },
  {
    name: '2. Benchmark',
    delivers:
      'A reproducible comparison against simpler memory approaches, reported whichever way it comes out.',
    done: false,
  },
  {
    name: '3. Trained models',
    delivers:
      'A classifier for what is worth remembering and a ranker for what to recall, both run in the browser.',
    done: false,
  },
  {
    name: '4. Extras',
    delivers:
      'A map of your memories, consolidation, and a private mode where the model runs on your device.',
    done: false,
  },
];

/** What is built, what is planned, and exactly what leaves the browser. */
export function About() {
  const { recall } = useApp();
  return (
    <section className="page">
      <div className="page-head">
        <div>
          <h1>How it works</h1>
          <p>What is built, what is planned, and what leaves this browser.</p>
        </div>
      </div>

      <div className="card" style={{ marginTop: 22 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>What leaves this browser</h2>
        <div className="rows" style={{ marginTop: 14 }}>
          <div style={{ gridTemplateColumns: '1.4fr 2.6fr' }}>
            <span>What</span>
            <span>Where it goes</span>
          </div>
          <div style={{ gridTemplateColumns: '1.4fr 2.6fr' }}>
            <span style={{ fontWeight: 500 }}>Your memories and conversations</span>
            <span>Nowhere. They are stored in this browser and can be downloaded as one file.</span>
          </div>
          <div style={{ gridTemplateColumns: '1.4fr 2.6fr' }}>
            <span style={{ fontWeight: 500 }}>Each message you send</span>
            <span>
              To a model provider, together with your first name, the few memories chosen for it and the
              recent turns, to write the reply. Most messages that mention you (I, me, my) and are not a plain
              question are then sent once more, with up to eight stored memories that look related, so the
              model can extract what to remember. The Inspector names those memories and shows the size of
              each request. This project stores none of it.
            </span>
          </div>
          <div style={{ gridTemplateColumns: '1.4fr 2.6fr' }}>
            <span style={{ fontWeight: 500 }}>Your network address</span>
            <span>
              Seen by the hosting service, as with any website. For the daily quota it is turned into an
              anonymous hash that changes every day; the address itself is not stored.
            </span>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 20 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>How memories are found</h2>
        <p style={{ marginTop: 10 }}>{describeRecall(recall)}</p>
        <p className="muted" style={{ marginTop: 10, fontSize: 13 }}>
          The sentence model is all-MiniLM-L6-v2, about 36 MiB with its runtime. It comes from this site
          itself, its files are checked against a pinned checksum, and it then runs on your device. Finding
          memories by meaning connects "What should a doctor like me read?" with "Works as a physician", which
          matching words cannot. The model reads English: a message that is mostly in another script is
          matched by words instead, and so is every message when the model is not available.
        </p>
      </div>

      <div className="card" style={{ marginTop: 20 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>Roadmap</h2>
        <div className="rows" style={{ marginTop: 14 }}>
          <div style={{ gridTemplateColumns: '1.1fr 3fr 0.8fr' }}>
            <span>Stage</span>
            <span>What it delivers</span>
            <span>Status</span>
          </div>
          {STAGES.map((stage) => (
            <div key={stage.name} style={{ gridTemplateColumns: '1.1fr 3fr 0.8fr' }}>
              <span style={{ fontWeight: 500 }}>{stage.name}</span>
              <span>{stage.delivers}</span>
              <span>
                <span className={`status-tag${stage.done ? ' done' : ''}`}>
                  {stage.done ? 'Built' : 'Planned'}
                </span>
              </span>
            </div>
          ))}
        </div>
        <p className="muted" style={{ marginTop: 14, fontSize: 13 }}>
          No benchmark numbers are shown anywhere in this app, because none have been measured yet.
        </p>
      </div>

      <p className="muted" style={{ marginTop: 20, fontSize: 14 }}>
        Source code: <a href={REPOSITORY_URL}>github.com/BelhassenOuerghi/privatmemo</a>. <Credit />.
      </p>
    </section>
  );
}
