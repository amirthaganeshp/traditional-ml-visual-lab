const themeToggle = document.getElementById('themeToggle');
if (themeToggle) {
  themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', cur);
    try { localStorage.setItem('theme', cur); } catch (e) {}
  });
}

// --- 0. Documented ML Taxonomy & Explanations ---
const TAXONOMY = [
  { fam: 'Regression', name: 'Linear Regression (OLS)', eq: 'ŷ = wᵀx + b · min Σ(y − ŷ)²', params: 'None (or Polynomial degree)', pros: 'Fast, closed-form, interpretable weights', cons: 'Assumes linearity; sensitive to outliers', use: 'Price / demand baseline' },
  { fam: 'Regression', name: 'Ridge (L₂) & Lasso (L₁)', eq: 'Loss = MSE + λ‖w‖₂² (or λ‖w‖₁)', params: 'Regularization λ', pros: 'Controls overfitting; L₁ selects sparse features', cons: 'Requires standardized features', use: 'Wide correlated tabular features' },
  { fam: 'Classification', name: 'Logistic Regression', eq: 'P(y=1|x) = 1 / (1 + e⁻⁽ʷᵀˣ⁺ᵇ⁾)', params: 'Penalty C, threshold τ', pros: 'Calibrated probabilities, fast inference', cons: 'Linear separating hyperplane only', use: 'Credit risk, churn, click prediction' },
  { fam: 'Classification', name: 'k-Nearest Neighbors (k-NN)', eq: 'Majority vote among k closest L₂ neighbors', params: 'k neighbors, distance metric', pros: 'Zero training; captures complex local shapes', cons: 'Slow O(n) query; fails in high dimensions', use: 'Anomaly lookup, small non-linear sets' },
  { fam: 'Classification', name: 'Gaussian Naive Bayes', eq: 'argmax P(y) Π N(xⱼ | μ_yj, σ_yj²)', params: 'var_smoothing', pros: 'Extremely fast; works on small/text datasets', cons: 'Independent feature assumption', use: 'Spam filtering & baseline NLP' },
  { fam: 'Classification', name: 'Support Vector Machine (SVM)', eq: 'Maximize margin 2/‖w‖ (+ RBF kernel)', params: 'Margin C, kernel γ', pros: 'Strong margins in high-dim spaces', cons: 'Slow on large n; uncalibrated probabilities', use: 'Bioinformatics, margin-critical tasks' },
  { fam: 'Classification', name: 'Decision Tree (CART)', eq: 'Split minimizing Gini = 1 − Σp²', params: 'max_depth, min_samples_leaf', pros: 'Human-readable rules; handles non-linearity', cons: 'Single trees easily overfit noise', use: 'Explainable rule engines' },
  { fam: 'Ensemble', name: 'Random Forest (Bagging)', eq: 'Average B bootstrap deep trees', params: 'n_estimators, max_features', pros: 'Cuts variance drastically; hard to break', cons: 'Larger memory footprint', use: 'Default tabular benchmark' },
  { fam: 'Ensemble', name: 'Gradient Boosting (GBM)', eq: 'Fₜ(x) = Fₜ₋₁(x) + η·hₜ(residual)', params: 'learning_rate η, depth, rounds', pros: 'Top accuracy on structured tabular data', cons: 'Overfits noisy labels without early stopping', use: 'Fraud scoring, tabular competitions' },
  { fam: 'Unsupervised', name: 'K-Means Clustering', eq: 'Assign nearest μₖ; update μₖ = mean(Cₖ)', params: 'k (Elbow / Silhouette)', pros: 'Simple, fast O(n·k) partitioning', cons: 'Assumes spherical equal clusters; needs k', use: 'Customer segmentation' },
  { fam: 'Unsupervised', name: 'DBSCAN', eq: 'Core points have ≥ min_samples within ε', params: 'Radius ε (eps), min_samples', pros: 'Finds arbitrary shapes + flags Noise (-1)', cons: 'Struggles with varying cluster densities', use: 'Geospatial hotspots & anomaly cleanup' },
  { fam: 'Unsupervised', name: 'PCA (Dim. Reduction)', eq: 'Project onto top eigenvectors of Cov(X)', params: 'n_components (variance %)', pros: 'Denoises, removes collinearity, visualizes', cons: 'Linear orthogonal combinations only', use: 'Feature compression & 2D plotting' },
];

const TAX_CATS = ['All', 'Regression', 'Classification', 'Ensemble', 'Unsupervised'];
let activeTax = 'All';
document.getElementById('taxTabs').innerHTML = TAX_CATS.map((c) => `<button type="button" class="seg-btn ${c === 'All' ? 'active' : ''}" data-c="${c}">${c}</button>`).join('');
document.getElementById('taxTabs').querySelectorAll('.seg-btn').forEach((b) => {
  b.addEventListener('click', () => { activeTax = b.dataset.c; renderTaxonomy(); });
});

function renderTaxonomy() {
  document.getElementById('taxTabs').querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.c === activeTax));
  const list = activeTax === 'All' ? TAXONOMY : TAXONOMY.filter((t) => t.fam === activeTax);
  document.getElementById('taxGrid').innerHTML = list.map((t) => `
    <div class="tax-card">
      <span class="tax-badge">${t.fam}</span>
      <strong>${t.name}</strong>
      <code>${t.eq}</code>
      <div class="tax-meta"><b>Tune:</b> ${t.params}</div>
      <div class="tax-meta"><b>+</b> ${t.pros} · <b>−</b> ${t.cons}</div>
      <div class="tax-meta"><b>Use:</b> ${t.use}</div>
    </div>
  `).join('');
}

// --- 1. Regression Bias-Variance + Ridge ---
const REG_PTS = [
  [-2.0, 2.9, false], [-1.5, 1.3, true], [-1.0, 0.3, false], [-0.4, -0.3, false], [0.1, -0.4, true],
  [0.6, 0.2, false], [1.1, 1.1, false], [1.5, 1.7, true], [1.9, 3.1, false], [2.3, 4.4, false],
];

function renderRegression() {
  const deg = Number(document.getElementById('regDegInput').value);
  const lam = Number(document.getElementById('regLamInput').value);
  document.getElementById('regDegVal').textContent = String(deg);
  document.getElementById('regLamVal').textContent = lam.toFixed(1);

  const fitY = (x) => {
    const shrink = 1 / (1 + 0.14 * lam);
    if (deg === 1) return 1.15 + 0.48 * x * shrink;
    if (deg === 2) return -0.35 + 0.35 * x + 0.72 * x * x * shrink;
    const wiggle = (deg - 2) * 0.42 * shrink * Math.sin(x * 3.1);
    return -0.35 + 0.35 * x + 0.72 * x * x * shrink + wiggle;
  };

  let trainSq = 0, trainN = 0, valSq = 0, valN = 0;
  REG_PTS.forEach(([x, y, isVal]) => {
    const e = (y - fitY(x)) ** 2;
    if (isVal) { valSq += e; valN++; } else { trainSq += e; trainN++; }
  });
  const trMse = trainSq / trainN, vaMse = valSq / valN;

  const w = 440, h = 210, pad = 28;
  const sx = (x) => pad + ((x + 2.3) / 4.9) * (w - pad * 2);
  const sy = (y) => h - pad - ((y + 1.5) / 6.8) * (h - pad * 2);
  const xs = Array.from({ length: 80 }, (_, i) => -2.2 + (i / 79) * 4.7);
  const curve = xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(fitY(x)).toFixed(1)}`).join(' ');
  const dots = REG_PTS.map(([x, y, isVal]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="5" fill="${isVal ? '#f472b6' : '#38bdf8'}" stroke="#0b1020" stroke-width="1.2" />`).join('');
  document.getElementById('regChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/><path d="${curve}" fill="none" stroke="#34d399" stroke-width="2.6"/>${dots}</svg>`;

  const regime = deg === 1 ? 'Underfitting (High Bias)' : (deg >= 4 && lam < 2) ? 'Overfitting (High Variance)' : 'Balanced Fit';
  document.getElementById('regMeta').innerHTML = `<strong>${regime}</strong> · Train MSE: ${trMse.toFixed(2)} · Val MSE (Pink): ${vaMse.toFixed(2)}`;
}

// --- 2. Classification Boundaries & Live Confusion Matrix ---
const CLF_DATA = [
  [1.4, 2.0, 0], [1.8, 3.2, 0], [2.4, 1.5, 0], [2.8, 3.8, 0], [3.5, 2.3, 0], [4.3, 4.9, 0],
  [5.8, 6.2, 1], [6.4, 7.8, 1], [7.2, 5.9, 1], [8.0, 8.2, 1], [6.0, 3.8, 1], [4.9, 6.6, 1],
];

function renderClassifier() {
  const algo = document.getElementById('clfAlgo').value;
  const thr = Number(document.getElementById('clfThrInput').value);
  const k = Number(document.getElementById('clfKInput').value);
  document.getElementById('clfThrVal').textContent = thr.toFixed(2);
  document.getElementById('clfKVal').textContent = String(k);

  const predictAt = (x, y) => {
    const shift = (thr - 0.5) * 3.0;
    if (algo === 'logreg' || algo === 'svm') return (x + y - 9.4 - shift) > 0 ? 1 : 0;
    if (algo === 'tree') return (x > 4.6 + shift * 0.5 && y > 4.0) || y > 5.5 + shift * 0.5 ? 1 : 0;
    if (algo === 'nb') return Math.hypot(x - 6.8, y - 6.6) < Math.hypot(x - 2.6, y - 2.9) - shift * 0.4 ? 1 : 0;
    const dists = CLF_DATA.map(([px, py, lbl]) => [Math.hypot(x - px, y - py), lbl]).sort((a, b) => a[0] - b[0]).slice(0, k);
    const votes = dists.reduce((s, d) => s + d[1], 0);
    return votes >= k * thr ? 1 : 0;
  };

  let tp = 0, fp = 0, tn = 0, fn = 0;
  CLF_DATA.forEach(([x, y, yt]) => {
    const yp = predictAt(x, y);
    if (yt === 1 && yp === 1) tp++; else if (yt === 0 && yp === 1) fp++; else if (yt === 0 && yp === 0) tn++; else fn++;
  });
  const acc = (tp + tn) / CLF_DATA.length;
  const f1 = (2 * tp) / (2 * tp + fp + fn || 1);

  const w = 440, h = 200, pad = 24, gridN = 20;
  const cw = (w - pad * 2) / gridN, ch = (h - pad * 2) / gridN;
  let cells = '';
  for (let gx = 0; gx < gridN; gx++) for (let gy = 0; gy < gridN; gy++) {
    const px = ((gx + 0.5) / gridN) * 9.5, py = ((gridN - 1 - gy + 0.5) / gridN) * 9.5;
    const c = predictAt(px, py) === 1 ? 'rgba(52,211,153,0.18)' : 'rgba(56,189,248,0.14)';
    cells += `<rect x="${(pad + gx * cw).toFixed(1)}" y="${(pad + gy * ch).toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" fill="${c}" />`;
  }
  const sx = (x) => pad + (x / 9.5) * (w - pad * 2), sy = (y) => h - pad - (y / 9.5) * (h - pad * 2);
  const pts = CLF_DATA.map(([x, y, lbl]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="5.5" fill="${lbl ? '#34d399' : '#38bdf8'}" stroke="#0b1020" stroke-width="1.5"/>`).join('');
  document.getElementById('clfChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}">${cells}<rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>${pts}</svg>`;

  document.getElementById('cmGrid').innerHTML = `
    <div class="cm-cell ok"><span>True Positive (TP)</span><strong>${tp}</strong></div>
    <div class="cm-cell err"><span>False Positive (FP)</span><strong>${fp}</strong></div>
    <div class="cm-cell err"><span>False Negative (FN)</span><strong>${fn}</strong></div>
    <div class="cm-cell ok"><span>True Negative (TN)</span><strong>${tn}</strong></div>
  `;
  document.getElementById('clfMeta').innerHTML = `<strong>Accuracy:</strong> ${(acc * 100).toFixed(1)}% · <strong>F1-Score:</strong> ${f1.toFixed(3)} · Boundary updates live for <b>${algo.toUpperCase()}</b>`;
}

// --- 3. Ensembles: Bagging vs Gradient Boosting ---
function renderEnsemble() {
  const T = Number(document.getElementById('ensTInput').value);
  document.getElementById('ensTVal').textContent = String(T);
  const rounds = Array.from({ length: T }, (_, i) => i + 1);
  const bagErr = (t) => 0.14 + 0.22 / Math.sqrt(t);
  const boostTrainErr = (t) => 0.34 * Math.exp(-0.11 * t);
  const boostValErr = (t) => 0.12 + 0.24 * Math.exp(-0.14 * t) + 0.0022 * Math.max(0, t - 22);

  const w = 440, h = 195, pad = 28;
  const sx = (t) => pad + ((t - 1) / Math.max(1, T - 1)) * (w - pad * 2);
  const sy = (e) => h - pad - (e / 0.42) * (h - pad * 2);
  const makePath = (fn) => rounds.map((t, i) => `${i === 0 ? 'M' : 'L'}${sx(t).toFixed(1)},${sy(fn(t)).toFixed(1)}`).join(' ');

  document.getElementById('ensChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>
      <path d="${makePath(bagErr)}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>
      <path d="${makePath(boostValErr)}" fill="none" stroke="#34d399" stroke-width="2.5"/>
      <path d="${makePath(boostTrainErr)}" fill="none" stroke="#f472b6" stroke-width="2" stroke-dasharray="4 3"/>
    </svg>`;
  document.getElementById('ensMeta').innerHTML = `<span style="color:#38bdf8">■ Bagging Val: ${(bagErr(T) * 100).toFixed(1)}%</span> · <span style="color:#34d399">■ Boosting Val: ${(boostValErr(T) * 100).toFixed(1)}%</span> · <span style="color:#f472b6">-- Boost Train: ${(boostTrainErr(T) * 100).toFixed(1)}%</span>`;
}

// --- 4. Unsupervised: K-Means, DBSCAN & PCA ---
const UNSUP_PTS = [
  [1.5, 2.1], [1.9, 1.6], [2.3, 2.4], [2.6, 1.8],
  [5.2, 6.9], [5.8, 7.4], [6.1, 6.7], [5.4, 7.6],
  [7.8, 2.4], [8.3, 2.9], [8.5, 2.0], [7.5, 1.9],
  [4.4, 1.1],
];

function renderUnsup() {
  const mode = document.getElementById('unsupMode').value;
  const param = Number(document.getElementById('unsupParamInput').value);
  const lbl = document.getElementById('unsupParamLbl');
  const valEl = document.getElementById('unsupParamVal');
  const colors = ['#38bdf8', '#34d399', '#fbbf24', '#a78bfa', '#fb923c'];

  const w = 440, h = 205, pad = 26;
  const sx = (x) => pad + (x / 10) * (w - pad * 2), sy = (y) => h - pad - (y / 9) * (h - pad * 2);

  if (mode === 'kmeans') {
    lbl.textContent = 'Clusters (k)';
    valEl.textContent = String(param);
    const k = param;
    let cents = UNSUP_PTS.slice(0, k).map((p) => [...p]);
    let assigns = Array(UNSUP_PTS.length).fill(0);
    for (let it = 0; it < 12; it++) {
      assigns = UNSUP_PTS.map((p) => cents.reduce((best, c, ci) => (Math.hypot(p[0] - c[0], p[1] - c[1]) < Math.hypot(p[0] - cents[best][0], p[1] - cents[best][1]) ? ci : best), 0));
      cents = cents.map((c, ci) => {
        const grp = UNSUP_PTS.filter((_, pi) => assigns[pi] === ci);
        return grp.length ? [grp.reduce((s, p) => s + p[0], 0) / grp.length, grp.reduce((s, p) => s + p[1], 0) / grp.length] : c;
      });
    }
    const ptsSvg = UNSUP_PTS.map(([x, y], i) => `<circle cx="${sx(x)}" cy="${sy(y)}" r="5" fill="${colors[assigns[i] % colors.length]}" />`).join('');
    const cSvg = cents.map(([cx, cy], ci) => `<circle cx="${sx(cx)}" cy="${sy(cy)}" r="8" fill="none" stroke="#fff" stroke-width="2.5"/><text x="${sx(cx)}" y="${sy(cy) - 11}" text-anchor="middle" fill="${colors[ci % colors.length]}" font-size="11" font-weight="700">C${ci + 1}</text>`).join('');
    document.getElementById('unsupChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}${cSvg}</svg>`;
    document.getElementById('unsupMeta').textContent = `K-Means partitioned 13 points into ${k} centroids iteratively.`;
  } else if (mode === 'dbscan') {
    lbl.textContent = 'Density Radius (ε)';
    const eps = 0.5 + param * 0.3;
    valEl.textContent = eps.toFixed(1);
    const visited = Array(UNSUP_PTS.length).fill(false), labels = Array(UNSUP_PTS.length).fill(-1);
    let cid = 0;
    const nbrs = (i) => UNSUP_PTS.map((p, j) => (Math.hypot(UNSUP_PTS[i][0] - p[0], UNSUP_PTS[i][1] - p[1]) <= eps ? j : -1)).filter((j) => j >= 0);
    for (let i = 0; i < UNSUP_PTS.length; i++) {
      if (visited[i]) continue; visited[i] = true;
      const nb = nbrs(i);
      if (nb.length < 3) continue;
      const q = [...nb];
      while (q.length) {
        const cur = q.shift(); labels[cur] = cid;
        if (!visited[cur]) { visited[cur] = true; const nb2 = nbrs(cur); if (nb2.length >= 3) q.push(...nb2); }
      }
      cid++;
    }
    const noiseCount = labels.filter((l) => l === -1).length;
    const ptsSvg = UNSUP_PTS.map(([x, y], i) => `<circle cx="${sx(x)}" cy="${sy(y)}" r="5.5" fill="${labels[i] === -1 ? '#f472b6' : colors[labels[i] % colors.length]}" />`).join('');
    document.getElementById('unsupChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}</svg>`;
    document.getElementById('unsupMeta').textContent = `DBSCAN found ${cid} dense clusters & flagged ${noiseCount} outliers as Noise (Pink).`;
  } else {
    lbl.textContent = 'Angle Tilt Weight';
    valEl.textContent = String(param);
    const pts = UNSUP_PTS.map(([x, y]) => [x, 1.5 + 0.55 * x + (y - 4.5) * (0.14 * param)]);
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    const pc1 = [0.87, 0.49];
    const ptsSvg = pts.map(([x, y]) => `<circle cx="${sx(x)}" cy="${sy(y)}" r="5" fill="#38bdf8" />`).join('');
    document.getElementById('unsupChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/><line x1="${sx(mx - 4 * pc1[0])}" y1="${sy(my - 4 * pc1[1])}" x2="${sx(mx + 4 * pc1[0])}" y2="${sy(my + 4 * pc1[1])}" stroke="#34d399" stroke-width="2.6" stroke-dasharray="5 3"/>${ptsSvg}</svg>`;
    document.getElementById('unsupMeta').textContent = `Green line = PC1 capturing maximum orthogonal variance (~${Math.max(72, 97 - param * 4)}%).`;
  }
}

// --- 5. ROC-AUC & K-Fold CV ---
function renderRocAndKfold() {
  const tau = Number(document.getElementById('rocTauInput').value);
  document.getElementById('rocTauVal').textContent = tau.toFixed(2);
  const k = Number(document.getElementById('kfoldInput').value);
  document.getElementById('kfoldVal').textContent = String(k);

  const w = 440, h = 190, pad = 28;
  const sx = (x) => pad + x * (w - pad * 2), sy = (y) => h - pad - y * (h - pad * 2);
  const rocPts = Array.from({ length: 40 }, (_, i) => {
    const fpr = i / 39;
    return [fpr, fpr ** 0.28];
  });
  const path = rocPts.map(([f, t], i) => `${i === 0 ? 'M' : 'L'}${sx(f).toFixed(1)},${sy(t).toFixed(1)}`).join(' ');
  const curFpr = Math.max(0.02, Math.min(0.95, 1 - tau));
  const curTpr = curFpr ** 0.28;
  document.getElementById('rocChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>
      <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#94a3b8" stroke-dasharray="4 3"/>
      <path d="${path}" fill="none" stroke="#34d399" stroke-width="2.6"/>
      <circle cx="${sx(curFpr).toFixed(1)}" cy="${sy(curTpr).toFixed(1)}" r="6" fill="#f472b6" stroke="#fff" stroke-width="1.5"/>
    </svg>`;
  document.getElementById('rocMeta').innerHTML = `<strong>ROC-AUC: 0.78</strong> · Cutoff τ=${tau.toFixed(2)} → FPR=${(curFpr * 100).toFixed(0)}%, TPR (Recall)=${(curTpr * 100).toFixed(0)}%`;

  document.getElementById('kfoldWrap').innerHTML = Array.from({ length: k }, (_, f) => `
    <div class="fold-row">${Array.from({ length: k }, (_, c) => `<div class="fold-seg ${c === f ? 'val' : ''}">${c === f ? 'Val' : 'Train'}</div>`).join('')}</div>
  `).join('');
}

document.getElementById('regDegInput').addEventListener('input', renderRegression);
document.getElementById('regLamInput').addEventListener('input', renderRegression);
document.getElementById('clfAlgo').addEventListener('change', renderClassifier);
document.getElementById('clfThrInput').addEventListener('input', renderClassifier);
document.getElementById('clfKInput').addEventListener('input', renderClassifier);
document.getElementById('ensTInput').addEventListener('input', renderEnsemble);
document.getElementById('unsupMode').addEventListener('change', renderUnsup);
document.getElementById('unsupParamInput').addEventListener('input', renderUnsup);
document.getElementById('rocTauInput').addEventListener('input', renderRocAndKfold);
document.getElementById('kfoldInput').addEventListener('input', renderRocAndKfold);

renderTaxonomy();
renderRegression();
renderClassifier();
renderEnsemble();
renderUnsup();
renderRocAndKfold();
