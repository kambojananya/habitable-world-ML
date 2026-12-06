import { useEffect, useMemo, useRef, useState } from 'react';
import Papa from 'papaparse';
import { Suspense } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, useTexture } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import { SRGBColorSpace, TextureLoader } from 'three';
import { ArrowRight, ArrowUpRight, ChevronDown, Database, Menu, Orbit, Search, SlidersHorizontal, Sparkles, Telescope, Upload, X } from 'lucide-react';

// These three rows are results previously reported by the project's scientific ranking.
// Additional physical measurements are NEVER fabricated. Load the real project CSV to see them.
const sampleCandidates = [
  { id: 'TOI-2095.03', plausibility: 0.8279, hz: 'conservative', priority: 0.6938 },
  { id: 'TOI-4353.01', plausibility: 0.8298, hz: 'conservative', priority: 0.6077 },
  { id: 'TOI-4328.01', plausibility: 0.8629, hz: 'conservative', priority: 0.4638 },
];
const EARTH = { radius: 1, insolation: 1, period: 365.25, starTemp: 5772 };
const NASA_EARTH = '/images/earth.png';
const EARTH_FALLBACK = 'https://www3.nasa.gov/specials/ocean-worlds/images/blue-marble.png';
const PREDICTORS = {
  one: { label: 'Predictor 1 · Scientific HZ', file: '/data/predictor_1.csv' },
  two: { label: 'Predictor 2 · Awaiting full CSV', file: '/data/predictor_2.csv' },
  three: { label: 'Predictor 3 · Random Forest', file: '/data/predictor_3.csv' },
};
const zoneTone = (hz) => ({conservative: 'green', optimistic: 'yellow', outside: 'red', unknown: 'gray'})[hz] || 'gray';

const firstPresent = (row, keys) => {
  for (const key of keys) {
    const value = row[key];
    if (value !== undefined && value !== null && String(value).trim() !== '') return value;
  }
  return null;
};
const numeric = (value) => {
  if (value === null || value === undefined || String(value).trim() === '') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const normalize = (row) => {
  const id = firstPresent(row, ['toidisplay', 'toi', 'toi_id', 'name', 'id']);
  if (!id) return null;
  const hz = String(firstPresent(row, ['hz_category', 'hz_status', 'hz_class']) ?? 'unknown').toLowerCase().trim();
  return {
    id: String(id).startsWith('TOI-') ? String(id) : `TOI-${id}`,
    plausibility: numeric(firstPresent(row, ['plausibility', 'p_rf', 'P', 'planet_probability', 'p_planet'])),
    hz,
    priority: numeric(firstPresent(row, ['new_priority', 'priority_score', 'priority', 'score'])),
    radius: numeric(firstPresent(row, ['pl_rade'])),
    insolation: numeric(firstPresent(row, ['pl_insol'])),
    period: numeric(firstPresent(row, ['pl_orbper'])),
    starTemp: numeric(firstPresent(row, ['st_teff'])),
    temp: numeric(firstPresent(row, ['pl_eqt'])),
    nasaStatus: firstPresent(row, ['tfopwg_disp']),
  };
};
const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
const number = (value, suffix = '', decimals = 2) => value == null ? 'Not available' : `${value.toLocaleString(undefined, { maximumFractionDigits: decimals })}${suffix}`;
const hzLabel = (category) => ({conservative:'Conservative HZ',optimistic:'Optimistic HZ',outside:'Outside HZ',unknown:'Unknown HZ'})[category] || 'Unknown HZ';
const delta = (value, reference) => {
  if (value == null) return 'Not available in source data';
  const change = ((value / reference) - 1) * 100;
  if (Math.abs(change) < 0.5) return 'About the same as Earth';
  return `${Math.abs(change).toFixed(1)}% ${change > 0 ? 'higher' : 'lower'} than Earth`;
};

function EarthImage({ className = '' }) {
  const [failed, setFailed] = useState(false);
  return (
    <img
      className={className}
      alt="Earth, NASA Blue Marble imagery"
      src={failed ? EARTH_FALLBACK : NASA_EARTH}
      onError={() => { if (!failed) setFailed(true); }}
      loading="eager"
    />
  );
}

/** WebGL Earth: actual spherical geometry with illumination and drag-to-rotate interaction.
 * The bundled texture uses real-world coastlines. Replace public/images/earth-texture.jpg
 * with a licensed equirectangular NASA Blue Marble texture for photographic detail.
 */
function GlobeMesh({ candidate = false }) {
  const mesh = useRef(null);
  const earthMap = useTexture('/images/earth-texture.jpg');
  const [photoMap, setPhotoMap] = useState(null);
  useEffect(() => {
    if (candidate) return;
    // Optional Blue Marble photographic texture, with bundled geographic map as offline fallback.
    const loader = new TextureLoader();
    loader.setCrossOrigin('anonymous');
    let active = true;
    const url = 'https://unpkg.com/three-globe/example/img/earth-blue-marble.jpg';
    loader.load(url, (texture) => {
      texture.colorSpace = SRGBColorSpace;
      if (active) setPhotoMap(texture);
      else texture.dispose();
    }, undefined, () => {});
    return () => { active = false; };
  }, [candidate]);
  useFrame((state) => {
    if (mesh.current) mesh.current.rotation.y += 0.00035;
  });
  return (
    <group rotation={[0.12, -0.4, 0]}>
      <mesh ref={mesh} rotation={[0, 0.1, 0]}>
        <sphereGeometry args={[1.75, 72, 72]} />
        {candidate ? (
          <meshStandardMaterial color="#c2d1e9" roughness={0.88} metalness={0.02} emissive="#35486b" emissiveIntensity={0.22} />
        ) : (
          <meshStandardMaterial map={photoMap || earthMap} emissiveMap={photoMap || earthMap} emissive="#ffffff" emissiveIntensity={0.18} roughness={0.96} metalness={0.02} />
        )}
      </mesh>
      {!candidate && <mesh scale={1.016}>
        <sphereGeometry args={[1.75, 64, 64]} />
        <meshBasicMaterial color="#5da8ff" transparent opacity={0.09} depthWrite={false} />
      </mesh>}
      {candidate && <mesh scale={1.018}>
        <sphereGeometry args={[1.75, 64, 64]} />
        <meshBasicMaterial color="#c4b5fd" transparent opacity={0.09} depthWrite={false} />
      </mesh>}
    </group>
  );
}
function Globe3D({ candidate = false, compact = false }) {
  return (
    <div className={`globe-3d ${compact ? 'globe-3d--compact' : ''}`} aria-label={candidate ? 'Interactive artistic 3D exoplanet illustration' : 'Interactive 3D Earth with geographical texture'}>
      <Canvas camera={{ position: [0, 0, 5.7], fov: 45 }} dpr={[1, 1.7]} gl={{ alpha: true, antialias: true }} fallback={<div className="globe-fallback">3D view is unavailable in this browser.</div>}>
        {/* Balanced lighting: readable continents and colour without flattening the sphere. */}
        <ambientLight intensity={1.05} />
        <hemisphereLight args={["#d8e8ff", "#31466e", 1.05]} />
        <directionalLight position={[-3, 3, 5]} intensity={2.8} color="#fff4e8" />
        <directionalLight position={[3, -1, 4]} intensity={1.25} color="#d1ebff" />
        <directionalLight position={[2, -1, -3]} intensity={0.7} color="#8aa5ff" />
        <Suspense fallback={null}><GlobeMesh candidate={candidate} /></Suspense>
        <OrbitControls enableZoom={false} enablePan={false} enableDamping dampingFactor={0.07} autoRotate autoRotateSpeed={0.42} minPolarAngle={Math.PI / 3} maxPolarAngle={Math.PI * 2 / 3} />
      </Canvas>
    </div>
  );
}

function CandidateArt({ small = false }) {
  return <div className={`candidate-sphere ${small ? 'candidate-sphere--small' : ''}`} role="img" aria-label="Artistic illustration of a hypothetical exoplanet" />;
}


/** Quiet decorative background: no heavy extra WebGL scene or visual clutter. */
const BACKGROUND_STARS = [
  [5, 16, 3, 0], [15, 72, 2, 4], [25, 21, 3, 9], [35, 81, 2, 3],
  [44, 11, 2, 6], [55, 68, 3, 10], [66, 24, 2, 5], [76, 76, 3, 8],
  [87, 17, 3, 2], [94, 57, 2, 11], [11, 45, 2, 7], [39, 46, 2, 1],
  [72, 44, 2, 12], [20, 91, 3, 5], [60, 9, 2, 3], [97, 90, 2, 7],
];
// [horizontal position %, vertical position %, width px, delay s, drift duration s]
// Rock positions stay toward the page edges to avoid covering Earth or text.
const BACKGROUND_ROCKS = [
  [3, 30, 26, 0, 78], [13, 88, 34, -19, 92], [29, 5, 22, -33, 85],
  [71, 93, 30, -17, 88], [93, 27, 36, -27, 105], [97, 72, 25, -41, 82],
];
function SpaceParticles() {
  return (
    <div className="space-particles" aria-hidden="true">
      {BACKGROUND_STARS.map(([x, y, size, delay], i) => (
        <span key={`star-${i}`} className="space-light-dot" style={{
          '--x': `${x}%`, '--y': `${y}%`, '--size': `${size}px`,
          '--delay': `${-delay}s`,
        }} />
      ))}
      {BACKGROUND_ROCKS.map(([x, y, size, delay, duration], i) => (
        <span key={`rock-${i}`} className="space-rock" style={{
          '--x': `${x}%`, '--y': `${y}%`, '--size': `${size}px`,
          '--delay': `${delay}s`, '--duration': `${duration}s`,
        }} />
      ))}
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState('home');
  const [candidates, setCandidates] = useState(sampleCandidates);
  const [dataMode, setDataMode] = useState('Loading predictions…');
  const [predictor, setPredictor] = useState('three');
  const [dataError, setDataError] = useState('');
  const [selectedId, setSelectedId] = useState('TOI-2095.03');
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [budget, setBudget] = useState(10);
  const [menuOpen, setMenuOpen] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    let active = true;
    setDataMode('Loading predictions…');
    setDataError('');
    fetch(PREDICTORS[predictor].file)
      .then((response) => {
        if (!response.ok) throw new Error(`CSV missing (${response.status})`);
        return response.text();
      })
      .then((csv) => {
        const parsed = Papa.parse(csv, {header: true, skipEmptyLines: true});
        const rows = parsed.data.map(normalize).filter(Boolean);
        if (!rows.length) throw new Error('No valid TOI candidates in the CSV');
        if (active) {
          setCandidates(rows);
          setSelectedId(rows[0].id);
          setCategory('all');
          setQuery('');
          setDataMode(PREDICTORS[predictor].label);
        }
      })
      .catch((error) => {
        if (active) {
          setCandidates([]);
          setSelectedId('');
          setDataError(`${error.message}. Check frontend/public/data/${PREDICTORS[predictor].file.split('/').pop()}`);
          setDataMode('CSV unavailable');
        }
      });
    return () => { active = false; };
  }, [predictor]);

  // Compare view is scoped to the current predictor AND the chosen HZ color.
  const comparisonCandidates = useMemo(() => candidates
    .filter((planet) => category === 'all' || planet.hz === category)
    .sort((a, b) => (b.priority ?? -1) - (a.priority ?? -1)), [candidates, category]);
  const selected = useMemo(() => comparisonCandidates.find((p) => p.id === selectedId)
    || comparisonCandidates[0] || null, [comparisonCandidates, selectedId]);
  const filtered = useMemo(() => candidates
    .filter((item) => category === 'all' || item.hz === category)
    .filter((item) => item.id.toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a,b) => (b.priority ?? -1) - (a.priority ?? -1)), [candidates, query, category]);
  const shortlist = filtered.slice(0, budget);
  const hzCount = candidates.filter(p => p.hz === 'conservative' || p.hz === 'optimistic').length;

  const goTo = (next) => { setPage(next); setMenuOpen(false); window.scrollTo({top: 0, behavior: 'smooth'}); };
  const loadFile = (file) => {
    if (!file) return;
    Papa.parse(file, {
      header: true, skipEmptyLines: true,
      complete: (result) => {
        const rows = result.data.map(normalize).filter(Boolean);
        if (!rows.length) { window.alert('No TOI candidate column was found. Expected toidisplay or toi.'); return; }
        setCandidates(rows); setSelectedId(rows[0].id); setDataMode(`Uploaded: ${file.name}`); setCategory('all'); setQuery(''); setPage('explore');
      },
      error: () => window.alert('Unable to read this CSV file.'),
    });
  };
  const selectCandidate = (id) => { setSelectedId(id); goTo('compare'); };
  const comparisons = [
    { name: 'Planet radius', earth: '1 R⊕', other: number(selected?.radius, ' R⊕'), change: delta(selected?.radius, EARTH.radius) },
    { name: 'Stellar radiation', earth: '1 S⊕', other: number(selected?.insolation, ' S⊕'), change: delta(selected?.insolation, EARTH.insolation) },
    { name: 'Orbital period', earth: '365.25 days', other: number(selected?.period, ' days'), change: delta(selected?.period, EARTH.period) },
    { name: 'Host star temperature', earth: '5,772 K', other: number(selected?.starTemp, ' K', 0), change: delta(selected?.starTemp, EARTH.starTemp) },
  ];

  return (
    <div className="site-shell">
      <div className="star-field" aria-hidden="true" />
      <SpaceParticles />
      <header className="topbar">
        <button className="brand" onClick={() => goTo('home')} aria-label="Mission2Planet home"><Orbit size={28} strokeWidth={1.8}/><span>Mission<span className="brand-light">2Planet</span><span className="brand-dot">.</span></span></button>
        <button className="mobile-menu" onClick={() => setMenuOpen(!menuOpen)} aria-label="Toggle menu">{menuOpen ? <X/> : <Menu/>}</button>
        <nav className={menuOpen ? 'nav-open' : ''} aria-label="Primary navigation">
          <button className={page==='home'?'active':''} onClick={() => goTo('home')}>Home</button>
          <button className={page==='explore'?'active':''} onClick={() => goTo('explore')}>Explore</button>
          <button className={page==='compare'?'active':''} onClick={() => goTo('compare')}>Compare with Earth</button>
        </nav>
        <button className="header-cta" onClick={() => goTo('explore')}>Explore candidates <ArrowUpRight size={16}/></button>
      </header>

      {page === 'home' && <main>
        <section className="hero container">
          <div className="hero-content">
            <div className="eyebrow"><span className="eyebrow-dot"/> NASA TESS × MACHINE LEARNING</div>
            <h1>Discover worlds<br/><span>like our own.</span></h1>
            <p>Discover promising exoplanet candidates, understand their potential for habitability, and compare distant worlds with Earth.</p>
            <div className="hero-actions">
              <button className="button-primary" onClick={() => goTo('explore')}>Explore planets <ArrowRight size={18}/></button>
            </div>
          </div>
          <div className="hero-earth-wrap" aria-label="Earth illuminated by the Sun">
            <div className="hero-sun" aria-label="Illustration of the Sun" role="img">
              <div className="hero-sun-corona" />
              <div className="hero-sun-disc" />
              <span className="hero-sun-label">THE SUN</span>
            </div>
            <div className="hero-orbit"/><div className="hero-earth hero-earth--three"><Globe3D /></div><div className="globe-instruction">DRAG TO ROTATE <span aria-hidden="true">↔</span></div><div className="planet-caption"><span className="caption-line"/> EARTH · OUR REFERENCE WORLD</div></div>
        </section>
      </main>}

      {page === 'explore' && <main className="container content-page explore-page">
        <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-dot"/> THE DISCOVERY CATALOG</div><h1>Explore <span>candidates.</span></h1><p>Find a TESS object of interest and explore its model-based observation priority.</p></div><div className="predictor-toolbar"><label className="predictor-picker"><span>SELECT PREDICTOR</span><select value={predictor} onChange={(e)=>setPredictor(e.target.value)}>{Object.entries(PREDICTORS).map(([key, item])=><option key={key} value={key}>{item.label}</option>)}</select><ChevronDown size={16}/></label><button className="button-quiet" onClick={() => fileRef.current?.click()} title="Optional custom CSV upload"><Upload size={17}/> Custom CSV</button></div></div>
        <div className="toolbar"><label className="search-field"><Search size={19}/><input placeholder="Search TOI candidate…" value={query} onChange={(e)=>setQuery(e.target.value)}/></label><label className="select-wrap"><SlidersHorizontal size={17}/><select value={category} onChange={(e)=>setCategory(e.target.value)}><option value="all">All habitable zones</option><option value="conservative">Conservative</option><option value="optimistic">Optimistic</option><option value="outside">Outside</option><option value="unknown">Unknown</option></select><ChevronDown size={15}/></label><label className="budget-wrap"><Telescope size={17}/><span>Slots</span><input type="range" min="1" max="50" value={budget} onChange={(e)=>setBudget(Number(e.target.value))}/><strong>{budget}</strong></label></div>
        <div className="hz-legend" aria-label="Habitability color legend"><span className="hz-tag hz-tag--green">● Green · Conservative HZ</span><span className="hz-tag hz-tag--yellow">● Yellow · Optimistic HZ</span><span className="hz-tag hz-tag--red">● Red · Outside HZ</span><span className="hz-tag hz-tag--gray">● Gray · Unknown</span></div>
        {predictor === 'two' && <p className="predictor-notice">Predictor 2 needs its full candidate prediction CSV. This dataset was not present in the supplied files. Add it to public/data/predictor_2.csv to enable automatic loading.</p>}
        {dataError && <p className="predictor-error" role="alert">{dataError}</p>}
        <div className="list-header"><span>{shortlist.length} OF {filtered.length} MATCHING CANDIDATES</span><span>{dataMode === 'example' ? 'EXAMPLE RESULTS' : dataMode.toUpperCase()}</span></div>
        <div className="candidate-list">{shortlist.length ? shortlist.map((planet,index)=><button key={planet.id} className="candidate-row" onClick={()=>selectCandidate(planet.id)}><span className="row-rank">{String(index + 1).padStart(2,'0')}</span><div className={`tiny-orb hz-orb--${zoneTone(planet.hz)}`}/><span className="row-name">{planet.id}<small className={`hz-tag hz-tag--${zoneTone(planet.hz)}`}>{hzLabel(planet.hz)}</small></span><span className="row-score"><small>PLANET PLAUSIBILITY</small>{percent(planet.plausibility)}</span><span className="row-score"><small>PRIORITY</small>{number(planet.priority,'',3)}</span><ArrowUpRight className="row-arrow" size={20}/></button>) : <div className="empty-state">No candidates available. Choose a different predictor or adjust your filters.</div>}</div>
        <div className="explorer-note"><Database size={17}/><span>Green = conservative habitable-zone candidate; yellow = optimistic-only; red = outside the habitable zone. These are estimated zones, not proof of life.</span></div>
      </main>}

      {page === 'compare' && <main className="container content-page comparison-page">
        <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-dot"/> WORLD COMPARISON</div><h1>A new world. <span>A familiar reference.</span></h1><p>Explore what we know about a TESS candidate compared with Earth.</p></div><div className="compare-selectors">
          <label className="predictor-picker"><span>SELECT PREDICTOR</span><select value={predictor} onChange={(e)=>setPredictor(e.target.value)}>{Object.entries(PREDICTORS).map(([key, item])=><option key={key} value={key}>{item.label}</option>)}</select><ChevronDown size={16}/></label>
          <label className="predictor-picker habitability-picker"><span>HABITABILITY FILTER</span><select aria-label="Habitability filter" value={category} onChange={(e)=>{setCategory(e.target.value);setSelectedId('');}}>
            <option value="all">All candidates</option>
            <option value="conservative">🟢 Green · Conservative HZ</option>
            <option value="optimistic">🟡 Yellow · Optimistic HZ</option>
            <option value="outside">🔴 Red · Outside HZ</option>
            <option value="unknown">⚪ Grey · Unknown</option>
          </select><ChevronDown size={16}/></label>
          <label className="candidate-picker"><span>SELECT CANDIDATE</span><select value={selected?.id || ''} disabled={!comparisonCandidates.length} onChange={(e)=>setSelectedId(e.target.value)}>
            {!comparisonCandidates.length && <option value="">No matching candidates</option>}
            {comparisonCandidates.map((planet,index)=><option key={`${planet.id}-${index}`} value={planet.id}>{planet.id}</option>)}
          </select><ChevronDown size={16}/></label>
          </div></div>
        <div className="worlds-stage"><div className="world-display"><div className="world-sphere world-sphere--3d"><Globe3D compact /></div><strong>Earth</strong><small>REFERENCE WORLD</small></div><div className="versus">VS</div><div className="world-display"><div className="world-sphere world-sphere--3d"><Globe3D candidate compact /></div><strong>{selected?.id}</strong><small>ARTISTIC REPRESENTATION</small></div></div>
        <div className="prediction-line"><div><span className="overline">YOUR ML PREDICTION</span><strong>{percent(selected?.plausibility)}</strong><small>Planet plausibility</small></div><div><span className="overline">HABITABLE-ZONE STATUS</span><strong className={`hz-readout hz-tag--${zoneTone(selected?.hz)}`}>{hzLabel(selected?.hz)}</strong><small>Based on stellar radiation and temperature</small></div><div><span className="overline">OBSERVATION PRIORITY</span><strong>{number(selected?.priority,'',3)}</strong><small>Relative ranking score</small></div></div>
        <section className="compare-details"><div className="section-heading"><h2>Measured against Earth</h2><p>Side-by-side values from the selected NASA candidate.</p></div><div className="measure-head"><span>PROPERTY</span><span>EARTH</span><span>{selected?.id}</span></div>{comparisons.map((measurement)=><div className="measure-row" key={measurement.name}><span>{measurement.name}</span><strong>{measurement.earth}</strong><div><strong>{measurement.other}</strong><small>{measurement.change}</small></div></div>)}</section>
        <p className="disclaimer"><Sparkles size={16}/> Candidate appearance is illustrative; the Earth globe uses real-world geographic mapping. HZ suitability and Earth similarity do not confirm surface water or life.</p>
      </main>}


      <input ref={fileRef} type="file" accept=".csv,text/csv" hidden onChange={(e)=>{loadFile(e.target.files?.[0]); e.target.value='';}} />
      <footer className="footer container"><span>© Mission2Planet · Research prototype</span><span>NASA TESS data · Human-readable scientific predictions</span></footer>
    </div>
  );
}
