# Mission2Planet v5 — Interactive 3D Website

A clean React/Vite frontend with **genuine WebGL 3D rotating globe meshes** via React Three Fiber and Three.js. Features a restrained orbit, animated Earth, drag-to-rotate interaction, searchable NASA TOI candidate rankings, and side-by-side Earth comparison.

## Run
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## Real NASA predictions
Place your own `scientific_hz_all_candidates.csv` at `frontend/public/data/scientific_hz_all_candidates.csv` or upload via **Explore → Load Prediction CSV**. Existing sample score records are labeled as examples. Unknown candidate measurements are shown as `Not available`, never invented.

## Earth image details
The 3D Earth tries to load a photorealistic **Blue Marble-style** globe texture from a public CDN. If the network blocks it, the bundled **real-world geographic coastline map** is used instead so the 3D view still works offline. For a photographic NASA Blue Marble surface, replace `frontend/public/images/earth-texture.jpg` with a licensed NASA Blue Marble **equirectangular** texture (2:1 aspect ratio). This texture is directly applied to the 3D sphere. `download-earth.sh` is retained from the earlier version for the original still-image asset but is not required for 3D.

## Performance/accessibility
No extra dashboard panels. 3D canvas pixel density is capped for performance; interactive rotation has no zoom. If a device does not support WebGL, the page stays usable and shows a fallback message. Keep an eye on npm audit output and update dependencies without blindly using `npm audit fix --force`.

## Git
Work on `frontend` branch and inspect `git status` before replacing the existing folder. Do not commit `node_modules`.


## v6 lighting update
The 3D Earth and candidate now use a brighter hemisphere light, a front fill light, a soft blue rim light, and subtle surface emission so the night side remains visible. Your ML files and interactive behavior are unchanged.


## V7: atmospheric background

This edition adds 16 subtly twinkling luminous dots and 6 small, very slowly drifting rock silhouettes. Decorative elements use lightweight CSS rather than an additional WebGL canvas and respect the operating system's reduced-motion setting. It retains the brighter 3D globe from V6.

## V8: medium space rocks
Six edge-positioned drifting space rocks are now 22–36 px wide and slightly more visible. Their slow CSS animations last 78–105 seconds; softly glowing stars are retained. Animations respect reduced-motion preferences. No changes to the ML candidate-data pipeline.

## v9 legibility improvements

Fonts are now larger on desktop and mobile, including navigation, candidate
search/results, prediction scores and Earth-comparison data. All v8 space
particles and 3D globe functionality remain unchanged.


## What's new in v10

- Added a medium-sized, gently pulsing Sun illustration to the upper-left of the homepage Earth.
- The Sun serves as a visual lighting cue and stays behind the interactive Earth.
- Mobile layout scales the Sun down so it doesn't cover text or navigation.
- All v9 features remain: brighter 3D Earth, moving rocks, starfield, accessible type, Explore and Earth comparison.
- The Sun is artistic; for exoplanets their host star is not necessarily Sun-like.


## v11 predictor selector and color legend
The Explore and Compare pages include Predictor 1 / 2 / 3 selectors. They auto-load the committed files from `frontend/public/data/` with no manual uploads.

- Predictor 1: scientific habitable-zone scored candidate pool.
- Predictor 2: add a full candidate-level CSV to `public/data/predictor_2.csv` when available; no observation-budget shortlist is bundled.
- Predictor 3: Random Forest (p_rf) and scientific HZ priority for the unresolved candidate pool.

Conservative HZ is green, optimistic HZ is yellow, outside HZ is red, missing/unknown HZ is gray. These colors identify modeled habitable zones, **not confirmed habitability or life**. Cross-predictor scores may be calculated differently and are not directly interchangeable.
