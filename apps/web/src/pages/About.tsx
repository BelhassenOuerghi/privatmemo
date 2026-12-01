import {
  BENCHMARK_RESULTS_URL,
  Credit,
  RANKER_RESULTS_URL,
  REPOSITORY_URL,
  SALIENCE_RESULTS_URL,
} from '../components/Brand';
import { describeRecall } from '../embedding/describe';
import { useApp } from '../state';

type Status = 'Built' | 'In part' | 'Planned';

const TAG: Record<Status, string> = {
  Built: 'status-tag done',
  'In part': 'status-tag part',
  Planned: 'status-tag',
};

const STAGES: { name: string; delivers: string; status: Status }[] = [
  {
    name: '1. Live demo',
    delivers:
      'The memory engine, the edge API with provider fallback, and this app with the Memory Inspector.',
    status: 'Built',
  },
  {
    name: '2. Benchmark',
    delivers:
      'A reproducible comparison against simpler memory approaches, reported whichever way it comes out. Finding the right turns of a long conversation is measured, searching the turns and searching statements extracted from them. The memories this app itself extracts, and the answers they lead to, are not yet.',
    status: 'In part',
  },
  {
    name: '3. Trained models',
    delivers:
      'A classifier for what is worth remembering and a ranker for what to recall, both run in the browser. Both have been trained and tested on conversations they had not seen. Neither is in this app, for the reasons below.',
    status: 'In part',
  },
  {
    name: '4. Extras',
    delivers:
      'A private mode where the model runs on your device. A map of your memories and consolidation are ideas, not planned work yet.',
    status: 'Planned',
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
            <span style={{ fontWeight: 500 }}>Your answers to the access form</span>
            <span>
              To this project's server, which keeps them in a database in the EU: your email address, how you
              heard of PrivatMemo, what you want to test, and the last day this browser used its pass, with
              how many replies and memory extractions it was served that day. They are kept for a year, or
              deleted earlier with "Delete my answers" on the Usage page or by erasing everything (Cloudflare
              keeps a restore history of the database for 7 days), and nobody will email you. The browser
              keeps the pass the form gives; the server keeps only a hash of it.
            </span>
          </div>
          <div style={{ gridTemplateColumns: '1.4fr 2.6fr' }}>
            <span style={{ fontWeight: 500 }}>Each message you send</span>
            <span>
              Nothing, until this browser has free credits from the access form: replies are scripted on this
              device. After that, to a model provider, together with your first name, the few memories chosen
              for it and the recent turns, to write the reply. Most messages that mention you (I, me, my) and
              are not a plain question are then sent once more, with up to eight stored memories that look
              related, so the model can extract what to remember. The Inspector names those memories and shows
              the size of each request. This project stores none of it.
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
                <span className={TAG[stage.status]}>{stage.status}</span>
              </span>
            </div>
          ))}
        </div>
        <p className="muted" style={{ marginTop: 14, fontSize: 13 }}>
          What has been measured so far is how well the turns that hold an answer are found in long
          conversations from a public dataset. It went against this app's design in two ways. Searching what
          was said, matching words found more than the sentence model this app uses. And the app's own
          ranking, which also rewards recent turns, found far fewer than the sentence model alone: that
          dataset gives no sign that recent turns hold the answers more often. One thing went its way, in
          part. Searching short statements that a language model had extracted from those conversations, which
          is the kind of thing this app stores, the sentence model found more than it found searching what was
          said, counted two ways. It did not find more than the best method found searching what was said.
        </p>
        <p className="muted" style={{ marginTop: 10, fontSize: 13 }}>
          With each turn's speaker named, adding a word-matching score to the model's found more than either,
          and learning the weights added to that only beyond the four turns the app takes. Without the names
          it did not beat matching words. The learned ranker is fitted on whole turns of a conversation, not
          on the short memories this app stores, so it is not used here.
        </p>
        <p className="muted" style={{ marginTop: 10, fontSize: 13 }}>
          A classifier was trained to tell which turns of those conversations are worth remembering, taking as
          such the turns a language model had made a note from. It ranked them better than this app's
          hand-written score. As a gate, letting through the same share of turns, it was not shown to let
          through more of the ones worth keeping, so the hand-written score stays. The figures and their
          limits are in the <a href={BENCHMARK_RESULTS_URL}>benchmark results</a>, the{' '}
          <a href={RANKER_RESULTS_URL}>results of the learned ranker</a> and the{' '}
          <a href={SALIENCE_RESULTS_URL}>results of the classifier</a>. No figure is repeated in this app, and
          nothing has been measured yet on the memories it extracts.
        </p>
      </div>

      <p className="muted" style={{ marginTop: 20, fontSize: 14 }}>
        Source code: <a href={REPOSITORY_URL}>github.com/BelhassenOuerghi/privatmemo</a>. <Credit />.
      </p>
    </section>
  );
}
