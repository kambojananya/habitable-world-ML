# Mission2Planet — Minimal cinematic React frontend

Complete **replacement** for the previous `frontend/` directory.

## Start

From the repository root, on branch `frontend`:

```bash
git switch frontend
# Back up any uncommitted frontend changes before replacing them.
rm -rf frontend
unzip ~/Downloads/habitable-worlds-frontend-v2.zip -d .
cd frontend
npm install
npm run dev
```

If the ZIP is downloaded into Windows Downloads from WSL, use:

```bash
unzip /mnt/c/Users/ukovi/Downloads/habitable-worlds-frontend-v2.zip -d .
```

Open http://localhost:5173

## NASA Earth image

The site points to the NASA Blue Marble picture at
https://www3.nasa.gov/specials/ocean-worlds/images/blue-marble.png

The download of this image was unavailable from the build environment, so the package
includes an image download script. Run it **once** from inside `frontend/` if the
Earth image fails to load or you want it stored locally:

```bash
bash download-earth.sh
```

The script saves the image to `frontend/public/images/earth.png`, which is then used
locally. Credit: NASA / Blue Marble (NASA's Ocean Worlds public page).

## Use your real ML data

Copy the ranking CSV produced by `src/scientific_hz.py` from the **repository root**:

```bash
mkdir -p frontend/public/data
cp outputs/scientific_hz_all_candidates.csv frontend/public/data/
```

Restart/refresh Vite. The app automatically reads that file and uses actual numerical
columns where available: `toidisplay`, `plausibility`, `new_priority`, `hz_category`,
`pl_rade`, `pl_insol`, `pl_orbper`, `st_teff`. Alternatively click **Load NASA CSV**
in Explore and select a local file.

Before loading your CSV, the website shows **three clearly labeled example results**
from the team's earlier reported ranking. It does **not** invent the candidates'
physical measurements.

## Pages

- Home: simple NASA image and project summary.
- Explore: search, habitable zone filter, observation-slot slider and candidate selection.
- Compare: Earth vs selected candidate, three scientific ML indicators, physical values.
- About: straightforward description of the science and limitations.

## Architecture

Vite + React + CSS + PapaParse + Lucide icons. No backend required for the initial
frontend; a FastAPI backend can be added later for dynamic individual inference.

## Important notes

- Earth has real NASA imagery; other planets are **artistic visualizations**.
- The current site displays model output and can load real NASA data, but it does not
  train or infer new candidates in-browser.
- Missing candidate properties are shown as 'Not available'.
- Avoid treating a high priority score as evidence of life.
- The p_cnn appears empty an almost all candidates. That's because at the point of that output, the CNN did not have the entire unresolved pool to generate a probability for each instance. After downloading part of it, it was proven that this behavior was not a bug, instead it is one drawback that this solution have as it needs the data to be downloaded. Candidate-jose branch shows that after downloading a certain batch, the p_cnn appeared as intended. 

### Version 4 changes
Removed About page, preview-status text, homepage metrics strip, and bottom exposition. Rebranded the site to Mission2Planet; retained Explore, Compare with Earth, and NASA data loading.
