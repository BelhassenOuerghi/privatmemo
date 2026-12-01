import {
  BENCHMARK_RESULTS_URL,
  Credit,
  Logo,
  RANKER_RESULTS_URL,
  REPOSITORY_URL,
  SALIENCE_RESULTS_URL,
} from '../components/Brand';

/**
 * The page a visitor lands on. It only claims what the app does today;
 * anything on the roadmap carries a "Planned" tag, or "In part" with what is still missing.
 */
export function Landing({ onStart }: { onStart: () => void }) {
  return (
    <div className="landing">
      <header className="hero on-night">
        <svg
          className="hero-sky"
          viewBox="0 0 1440 760"
          preserveAspectRatio="xMidYMid slice"
          aria-hidden="true"
        >
          <path
            d="M96 640L180 560L260 690M180 560L340 610L520 700L640 640L760 712M60 180L150 96M880 90L980 150L1090 70M980 150L1180 160L1290 90L1380 200L1400 420L1330 560L1240 680L1120 720M1330 560L1410 690"
            fill="none"
            stroke="#2C3855"
            strokeWidth="1.2"
          />
          <g fill="#3A4868">
            <circle cx="96" cy="640" r="4" />
            <circle cx="260" cy="690" r="3" />
            <circle cx="340" cy="610" r="4" />
            <circle cx="640" cy="640" r="3" />
            <circle cx="760" cy="712" r="4" />
            <circle cx="60" cy="180" r="3" />
            <circle cx="150" cy="96" r="4" />
            <circle cx="880" cy="90" r="4" />
            <circle cx="1090" cy="70" r="3" />
            <circle cx="1180" cy="160" r="4" />
            <circle cx="1380" cy="200" r="3" />
            <circle cx="1400" cy="420" r="4" />
            <circle cx="1240" cy="680" r="3" />
            <circle cx="1120" cy="720" r="4" />
            <circle cx="1410" cy="690" r="3" />
          </g>
          <circle cx="180" cy="560" r="6" fill="#338ced" />
          <circle cx="1290" cy="90" r="5" fill="#338ced" />
          <circle cx="980" cy="150" r="6" fill="#e76624" />
          <circle cx="520" cy="700" r="5" fill="#00a888" />
          <circle cx="1330" cy="560" r="6" fill="#00a888" />
        </svg>

        <div className="container hero-inner">
          <nav className="topnav" aria-label="Page">
            <span className="wordmark">
              <Logo size={28} />
              PrivatMemo
            </span>
            <div className="topnav-links">
              <a href="#how">How it works</a>
              <a href="#privacy">Privacy</a>
              <a href="#hood">Under the hood</a>
              <button type="button" className="btn btn-outline-night" onClick={onStart}>
                Start free
              </button>
            </div>
          </nav>

          <div className="hero-grid">
            <div>
              <div className="eyebrow">AI companions with memory you can see</div>
              <h1>A companion that actually remembers you.</h1>
              <p className="hero-lede">
                Choose a mentor, a language partner or an interview coach. It learns who you are as you talk,
                shows you exactly what it knows, and keeps that memory on your device.
              </p>
              <div className="hero-cta">
                <button type="button" className="btn btn-lg btn-light" onClick={onStart}>
                  Start free
                </button>
                <small>No account. No card.</small>
              </div>
            </div>

            <div className="preview" aria-hidden="true">
              <div className="label" style={{ marginBottom: 12, color: '#A3AEC2' }}>
                Example
              </div>
              <div className="bubble-row from-user">
                <div className="bubble">I got the interview at Northwind. It's next Thursday.</div>
              </div>
              <div className="label" style={{ color: '#A3AEC2' }}>
                Mira looked up 3 memories
              </div>
              <div className="preview-row">
                <span>Northwind is the first choice</span>
                <span>0.84</span>
              </div>
              <div className="preview-row">
                <span>System design is the hard part</span>
                <span>0.72</span>
              </div>
              <div className="preview-row">
                <span>Thinks best in the morning</span>
                <span>0.59</span>
              </div>
              <div
                className="bubble"
                style={{ marginTop: 16, maxWidth: '100%', border: 0, color: '#131926' }}
              >
                That's the one you were hoping for in October. System design worries you most, and you think
                best in the morning. A 20-minute drill each morning until Thursday?
              </div>
            </div>
          </div>
        </div>
      </header>

      <section className="facts" aria-label="At a glance">
        <div className="container facts-grid">
          <div>
            <strong>3</strong>
            <span>starter companions ready to talk, or create your own</span>
          </div>
          <div>
            <strong>0</strong>
            <span>conversations stored on our servers</span>
          </div>
          <div>
            <strong>1</strong>
            <span>file holds your whole memory, and it is yours to download</span>
          </div>
        </div>
      </section>

      <section id="how" className="container section">
        <div className="eyebrow">How it works</div>
        <h2>The three things people ask first.</h2>

        <div className="split">
          <div>
            <h3>Will it really remember me?</h3>
            <p>
              Most chat apps keep only the last few messages. This one writes down what matters: your goals,
              your preferences and what is coming up. When your life changes, it replaces the old fact instead
              of contradicting itself.
            </p>
          </div>
          <div className="vignette" aria-hidden="true">
            <div className="label" style={{ marginBottom: 6 }}>
              Example: what a memory list looks like
            </div>
            <div className="vignette-row">
              <span className="tag">Goal</span>
              <span>Wants to move into machine learning</span>
              <span>14 Oct</span>
            </div>
            <div className="vignette-row is-replaced">
              <span className="tag">Fact</span>
              <span>Lives in Lisbon</span>
              <span>replaced</span>
            </div>
            <div className="vignette-row is-new">
              <span className="tag">Fact</span>
              <span>Lives in Berlin</span>
              <span>today</span>
            </div>
            <div className="vignette-row">
              <span className="tag">Fact</span>
              <span className="muted">Was reading a book on compilers</span>
              <span>fading</span>
            </div>
          </div>
        </div>

        <div className="split reverse">
          <div className="vignette" aria-hidden="true">
            <div className="label">Example: memories used for this reply</div>
            <div className="insp-item" style={{ marginTop: 12 }}>
              <strong>Works best in the morning</strong>
              <div className="scores">
                <span>Relevance</span>
                <div className="meter">
                  <span style={{ width: '64%' }} />
                </div>
                <span className="mono">0.64</span>
                <span>Recency</span>
                <div className="meter">
                  <span style={{ width: '71%' }} />
                </div>
                <span className="mono">0.71</span>
                <span>Importance</span>
                <div className="meter">
                  <span style={{ width: '61%' }} />
                </div>
                <span className="mono">0.61</span>
              </div>
            </div>
          </div>
          <div>
            <h3>Can I see what it knows about me?</h3>
            <p>
              Yes, all of it. Every reply shows which memories it used and how each one scored. One page lists
              everything it knows, and you can remove any item with one click.
            </p>
          </div>
        </div>

        <div id="privacy" style={{ marginTop: 88 }}>
          <h3 style={{ fontSize: 28, fontWeight: 600 }}>Where does my data go?</h3>
          <p style={{ marginTop: 14, maxWidth: 760, color: '#3A4354' }}>
            Your memory stays on your device, and we never store your conversations. There is no account: your
            profile lives in this browser. For replies from a model, a short form asks for your email, how you
            heard of PrivatMemo and what you want to test. Those answers are kept for a year, and nobody will
            email you.
          </p>
          <div className="modes">
            <div className="mode">
              <h4>
                Standard mode <span className="status-tag done">Available</span>
              </h4>
              <dl>
                <dt>Your memory</dt>
                <dd>Stays on this device</dd>
                <dt>To write a reply</dt>
                <dd>
                  Once this browser has free credits from the access form, your message and the few memories
                  it needs go to an AI provider
                </dd>
                <dt>What we keep</dt>
                <dd>
                  Nothing you write to a companion. Your answers to the access form, for a year. A daily
                  request counter, by anonymous hash.
                </dd>
              </dl>
            </div>
            <div className="mode on-night">
              <h4>
                Private mode <span className="status-tag">Planned</span>
              </h4>
              <dl>
                <dt>Your memory</dt>
                <dd>Stays on this device</dd>
                <dt>To write a reply</dt>
                <dd>A model runs inside your browser. Nothing leaves it.</dd>
                <dt>The trade-off</dt>
                <dd>Slower replies. Works best in desktop Chrome.</dd>
              </dl>
            </div>
          </div>
          <p style={{ marginTop: 20, fontSize: 16, color: '#3A4354' }}>
            Leaving, or changing device? Download your memory as one file and import it wherever you go next.
          </p>
        </div>
      </section>

      <section id="hood" className="band-night on-night">
        <div className="container">
          <div className="eyebrow">Under the hood</div>
          <h2>For the engineers and hiring managers who came here from a CV.</h2>
          <div className="roadmap">
            <div>
              <span className="status-tag done">Built</span>
              <h3>A memory pipeline, not a chat log</h3>
              <p>
                Each message is screened. Facts are extracted and scored, repeats reinforced, contradictions
                replaced, and stale items fade.
              </p>
            </div>
            <div>
              <span className="status-tag done">Built</span>
              <h3>Runs at zero cost</h3>
              <p>
                Storage runs in the browser. Replies come from a free model provider, with automatic fallback
                to others where they are configured, and a daily limit for each visitor's free credits.
              </p>
            </div>
            <div>
              <span className="status-tag part">In part</span>
              <h3>Measured, not claimed</h3>
              <p>
                A benchmark compares ways of finding the right turn of a long conversation, and reports it as
                it came out. Searching what was said, matching words found more than the sentence model.
                Searching statements extracted from it, the kind of thing the app stores, the sentence model
                did better than it did on what was said, and no better than the best method there. The app's
                own ranking, which also rewards recent turns, found far fewer than either.{' '}
                <a href={BENCHMARK_RESULTS_URL}>Read the results</a>. The app's own extracted memories are not
                measured yet.
              </p>
            </div>
            <div>
              <span className="status-tag part">In part</span>
              <h3>Small models trained for the job</h3>
              <p>
                Two were trained on the benchmark's data and tested on conversations they had not seen. A{' '}
                <a href={RANKER_RESULTS_URL}>ranker</a> for what to recall: with each turn's speaker named,
                simply adding a word-matching score to the model's already found more than either, and
                learning the weights added to that only beyond the four turns the app takes. A{' '}
                <a href={SALIENCE_RESULTS_URL}>classifier</a> for what is worth remembering, taught on the
                turns a language model had made notes from: it ranked turns better than the hand-written score
                it was meant to replace, but at about the same cost it was not shown to be a better gate, so
                that score stays. Neither is in the app.
              </p>
            </div>
          </div>
          <div className="credit">
            <span>
              Source code: <a href={REPOSITORY_URL}>github.com/BelhassenOuerghi/privatmemo</a>
            </span>
            <span>
              <Credit />
            </span>
          </div>
        </div>
      </section>

      <section className="closing">
        <div className="container">
          <h2>Start with one sentence about yourself.</h2>
          <p>It takes a minute, and you need nothing but a first name.</p>
          <button type="button" className="btn btn-lg" style={{ marginTop: 30 }} onClick={onStart}>
            Start free
          </button>
          <small>No account. No card. Download your memory and leave any time.</small>
        </div>
      </section>

      <footer className="footer">
        <div className="container">
          PrivatMemo is a free, open-source portfolio project. <Credit />.
        </div>
      </footer>
    </div>
  );
}
