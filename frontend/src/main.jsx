
import React, { useState, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

// API configuration
const api = import.meta.env.VITE_API_URL || 'http://localhost:8000';

// Waste classification categories
const bins = {
  Blue: ['Recycling', '♻'],
  Green: ['Compost', '✿'],
  Black: ['Garbage', '▤'],
  Other: ['Special disposal', '↗'],
};

function App() {
  // State management
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [title, setTitle] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);

  // Generate image preview
  useEffect(() => {
    if (!file) {
      setPreview('');
      return;
    }

    const u = URL.createObjectURL(file);
    setPreview(u);

    return () => URL.revokeObjectURL(u);
  }, [file]);

  // Handle image selection and validation
  function choose(f) {
    if (!f) return;

    setResult(null);
    setError('');

    if (!f.type.startsWith('image/') || f.size > 10 * 1024 * 1024) {
      setError('Choose an image under 10 MB.');
      return;
    }

    setFile(f);
  }

  // Submit image and description to the classification API
  async function submit(e) {
    e.preventDefault();

    setBusy(true);
    setError('');
    setResult(null);

    try {
      const body = new FormData();

      body.append('photo', file);
      body.append('title', title);

      const r = await fetch(api + '/predict', {
        method: 'POST',
        body,
      });

      const d = await r.json();

      if (!r.ok) {
        throw Error(
          typeof d.detail === 'string'
            ? d.detail
            : 'Could not classify image.'
        );
      }

      setResult(d);
    } catch (e) {
      setError(
        e.message === 'Failed to fetch'
          ? 'Cannot reach the classification server. Check that the backend is running.'
          : e.message
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      {/* Header */}
      <header>
        <a className="brand" href="/">
          <span>✳</span> WasteWise <small>YYC</small>
        </a>

        <span className="local">● MADE FOR CALGARY</span>
      </header>

      <main>
        {/* Hero section */}
        <section className="hero">
          <div className="eyebrow">
            THE LITTLE THINGS ADD UP.
          </div>

          <h1>
            Waste less.
            <br />
            <em>Sort smarter.</em>
          </h1>

          <p>
            Not sure where it goes? Snap a photo, tell us what it is,
            and find the right way to dispose of it in Calgary.
          </p>

          <div className="orbit" aria-hidden="true">
            ♻
          </div>
        </section>

        {/* Classification workspace */}
        <section className="workspace">
          {/* Image upload and description form */}
          <form onSubmit={submit}>
            <div className="step">01 / SNAP IT</div>

            <h2>What are we sorting?</h2>

            {/* Drag-and-drop image upload */}
            <label
              className={'drop ' + (drag ? 'drag' : '')}
              onDragOver={(e) => {
                e.preventDefault();

                if (!busy) setDrag(true);
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDrag(false);

                if (!busy) choose(e.dataTransfer.files[0]);
              }}
            >
              {preview ? (
                <img
                  src={preview}
                  alt="Selected waste item"
                />
              ) : (
                <>
                  <span className="upload">↑</span>
                  <strong>Drop a photo here</strong>
                  <span>or click to browse · up to 10 MB</span>
                </>
              )}

              <input
                aria-label="Upload waste photo"
                type="file"
                accept="image/*"
                disabled={busy}
                onChange={(e) => choose(e.target.files[0])}
              />
            </label>

            {/* Item description */}
            <label className="field">
              02 / DESCRIBE IT

              <input
                required
                maxLength={200}
                disabled={busy}
                value={title}
                onChange={(e) => {
                  setTitle(e.target.value);
                  setResult(null);
                }}
                placeholder="e.g. empty cardboard box"
              />
            </label>

            {/* Submit button */}
            <button disabled={!file || !title.trim() || busy}>
              {busy ? 'Sorting your item…' : 'Find my bin  →'}
            </button>

            {/* Error message */}
            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}
          </form>

          {/* Classification results */}
          <aside aria-live="polite">
            <div className="step">03 / SORT IT</div>

            {result ? (
              <div className={'result ' + result.category.toLowerCase()}>
                <div className="symbol">
                  {bins[result.category][1]}
                </div>

                <h2>
                  {result.uncertain
                    ? 'Not quite sure'
                    : bins[result.category][0]}
                </h2>

                <p>
                  {result.uncertain
                    ? 'Possible category: ' + bins[result.category][0]
                    : 'Suggested category: ' + result.category}
                </p>

                <p>
                  Model score: {Math.round(result.score * 100)}%
                  (not a verified probability)
                </p>

                <a
                  target="_blank"
                  rel="noreferrer"
                  href={result.url}
                >
                  Check Calgary disposal instructions ↗
                </a>

                <p className="note">
                  Always verify the specific item with the City
                  before disposal.
                </p>
              </div>
            ) : (
              /* Empty state before classification */
              <>
                <div className="empty">✳</div>

                <h2>Your answer goes here.</h2>

                <p>Every item has a place. Let's find it.</p>

                <div className="legend">
                  {Object.entries(bins).map(([k, v]) => (
                    <span key={k}>
                      <i className={k.toLowerCase()} />
                      {v[0]}
                    </span>
                  ))}
                </div>
              </>
            )}
          </aside>
        </section>

        {/* Footer */}
        <footer>
          Small actions. Cleaner city.{' '}

          <a
            href="https://www.calgary.ca/waste/what-goes-where.html"
            target="_blank"
            rel="noreferrer"
          >
            City of Calgary waste guide ↗
          </a>
        </footer>
      </main>
    </>
  );
}

// Render application
createRoot(document.getElementById('root')).render(<App />);
