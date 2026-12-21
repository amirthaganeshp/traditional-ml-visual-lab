const themeToggle = document.getElementById('themeToggle');
if (themeToggle) {
  themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', cur);
    try { localStorage.setItem('theme', cur); } catch (e) {}
  });
}

// --- 0. Visual Classification of All 5 ML Learning Types ---
const ML_TYPES = [
  {
    id: 'supervised',
    title: '1. Supervised Learning',
    signal: 'Labeled pairs (X, y)',
    short: 'Learns X → y mapping directly from human/historical ground-truth labels.',
    when: 'Use when you have accurate historical labels (X, y) and a clear prediction target (continuous number or discrete class).',
    examples: 'Spam classification, Home price regression, Loan default risk, Medical diagnosis.',
    algos: 'OLS, Ridge (L₂), Lasso (L₁), Logistic Regression, k-NN, Naive Bayes, SVM, Decision Trees, Random Forest, GBM.',
    svg: `
      <svg viewBox="0 0 460 190">
        <rect x="10" y="10" width="440" height="170" rx="10" fill="rgba(15,23,42,0.18)" stroke="rgba(148,163,184,0.25)"/>
        <line x1="65" y1="150" x2="225" y2="35" stroke="#fbbf24" stroke-width="2.5" stroke-dasharray="5 3"/>
        <circle cx="85" cy="55" r="7" fill="var(--accent)"/><circle cx="115" cy="70" r="7" fill="var(--accent)"/><circle cx="95" cy="95" r="7" fill="var(--accent)"/>
        <rect x="165" y="110" width="12" height="12" rx="2" fill="var(--accent-2)"/><rect x="195" y="95" width="12" height="12" rx="2" fill="var(--accent-2)"/><rect x="180" y="132" width="12" height="12" rx="2" fill="var(--accent-2)"/>
        <text x="145" y="172" text-anchor="middle" fill="var(--muted)" font-size="11">Labeled classes (Circle vs Square) separated cleanly</text>
        <rect x="265" y="42" width="165" height="36" rx="8" fill="var(--surface)" stroke="var(--accent)"/><text x="347" y="64" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Input X + Label y</text>
        <text x="347" y="95" text-anchor="middle" fill="var(--accent-2)" font-size="12" font-weight="700">↓ Minimize Loss(ŷ, y)</text>
        <rect x="265" y="108" width="165" height="36" rx="8" fill="var(--surface)" stroke="var(--accent-2)"/><text x="347" y="130" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Predict ŷ for New X</text>
      </svg>`,
  },
  {
    id: 'unsupervised',
    title: '2. Unsupervised Learning',
    signal: 'Unlabeled X only (no y)',
    short: 'Discovers hidden clusters, basket rules, anomalies, recommendations & graphs without labels.',
    when: 'Use when NO target labels exist and your goal is segmentation, market baskets, anomaly detection, recommendations, or social community discovery.',
    examples: 'Customer segmentation, Apriori/FP-Growth baskets, Fraud detection, Movie recommendations, News clustering, Social networks.',
    algos: 'K-Means, DBSCAN, PCA, Apriori/FP-Growth/Eclat, Isolation Forest, LOF, Collaborative Filtering, Louvain SNA.',
    svg: `
      <svg viewBox="0 0 460 190">
        <rect x="10" y="10" width="440" height="170" rx="10" fill="rgba(15,23,42,0.18)" stroke="rgba(148,163,184,0.25)"/>
        <ellipse cx="120" cy="70" rx="46" ry="34" fill="rgba(56,189,248,0.14)" stroke="var(--accent)" stroke-dasharray="4 3"/>
        <circle cx="105" cy="65" r="6" fill="var(--accent)"/><circle cx="130" cy="58" r="6" fill="var(--accent)"/><circle cx="124" cy="82" r="6" fill="var(--accent)"/>
        <ellipse cx="290" cy="115" rx="54" ry="36" fill="rgba(52,211,153,0.14)" stroke="var(--accent-2)" stroke-dasharray="4 3"/>
        <circle cx="275" cy="112" r="6" fill="var(--accent-2)"/><circle cx="305" cy="104" r="6" fill="var(--accent-2)"/><circle cx="296" cy="128" r="6" fill="var(--accent-2)"/>
        <circle cx="395" cy="48" r="6" fill="#f472b6"/><text x="395" y="66" text-anchor="middle" fill="#f472b6" font-size="10.5" font-weight="700">Anomaly</text>
        <text x="230" y="170" text-anchor="middle" fill="var(--muted)" font-size="11">All inputs arrive unlabeled; structure &amp; anomalies emerge automatically</text>
      </svg>`,
  },
  {
    id: 'reinforcement',
    title: '3. Reinforcement Learning',
    signal: 'Sequential Reward rₜ',
    short: 'An Agent learns a policy π(a|s) via trial-and-error actions inside an Environment.',
    when: 'Use for sequential decisions where today’s action changes future states and rewards are delayed.',
    examples: 'Dynamic ad/pricing bandits, Robotics locomotion, Game AI (Chess/Go), Warehouse routing.',
    algos: 'Multi-Armed Bandits (ε-greedy/UCB), Q-Learning, SARSA, PPO.',
    svg: `
      <svg viewBox="0 0 460 190">
        <rect x="10" y="10" width="440" height="170" rx="10" fill="rgba(15,23,42,0.18)" stroke="rgba(148,163,184,0.25)"/>
        <rect x="155" y="25" width="150" height="40" rx="10" fill="var(--surface)" stroke="var(--accent)" stroke-width="2"/><text x="230" y="49" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="700">Agent (Policy π)</text>
        <rect x="155" y="120" width="150" height="40" rx="10" fill="var(--surface)" stroke="var(--accent-2)" stroke-width="2"/><text x="230" y="144" text-anchor="middle" fill="var(--text)" font-size="13" font-weight="700">Environment</text>
        <path d="M305 45 L385 45 L385 140 L312 140" fill="none" stroke="#fbbf24" stroke-width="2.2"/>
        <text x="392" y="96" fill="#d97706" font-size="11.5" font-weight="700">Action aₜ</text>
        <path d="M155 140 L70 140 L70 45 L148 45" fill="none" stroke="#f472b6" stroke-width="2.2"/>
        <text x="22" y="90" fill="#db2777" font-size="11" font-weight="700">Reward rₜ₊₁</text>
        <text x="22" y="105" fill="var(--accent)" font-size="11" font-weight="700">&amp; State sₜ₊₁</text>
      </svg>`,
  },
  {
    id: 'semisupervised',
    title: '4. Semi-Supervised Learning',
    signal: 'Tiny Labeled D_L + Huge Unlabeled D_U',
    short: 'Seeds model on few expensive labels, then propagates confident pseudo-labels across D_U.',
    when: 'Use when domain expert labeling costs are high while raw unlabeled logs/scans are abundant.',
    examples: 'Medical X-ray triage, Legal contract review, Fraud investigation.',
    algos: 'Self-Training (Pseudo-Labeling), Label Propagation, Consistency Regularization.',
    svg: `
      <svg viewBox="0 0 460 190">
        <rect x="10" y="10" width="440" height="170" rx="10" fill="rgba(15,23,42,0.18)" stroke="rgba(148,163,184,0.25)"/>
        <rect x="25" y="34" width="125" height="48" rx="8" fill="var(--surface)" stroke="var(--accent-2)"/><text x="87" y="55" text-anchor="middle" fill="var(--accent-2)" font-size="11.5" font-weight="700">Small Labeled (5%)</text><text x="87" y="71" text-anchor="middle" fill="var(--text)" font-size="10.5">Expert verified y</text>
        <rect x="25" y="102" width="125" height="48" rx="8" fill="var(--surface)" stroke="var(--muted)" stroke-dasharray="4 3"/><text x="87" y="123" text-anchor="middle" fill="var(--muted)" font-size="11.5" font-weight="700">Huge Unlabeled (95%)</text><text x="87" y="139" text-anchor="middle" fill="var(--muted)" font-size="10.5">Raw scans / docs</text>
        <text x="176" y="96" fill="#d97706" font-size="14" font-weight="700">→</text>
        <rect x="200" y="52" width="230" height="82" rx="10" fill="var(--surface)" stroke="var(--accent)"/>
        <text x="315" y="76" text-anchor="middle" fill="var(--accent)" font-size="12" font-weight="700">Iterative Pseudo-Label Loop</text>
        <text x="315" y="96" text-anchor="middle" fill="var(--text)" font-size="11">1. Fit teacher on 5% labeled</text>
        <text x="315" y="112" text-anchor="middle" fill="var(--text)" font-size="11">2. Keep high-conf P(y|x) &gt; 0.9</text>
        <text x="315" y="127" text-anchor="middle" fill="var(--accent-2)" font-size="11">3. Retrain on combined pool</text>
      </svg>`,
  },
  {
    id: 'selfsupervised',
    title: '5. Self-Supervised Learning',
    signal: 'Pretext Tasks from Raw X',
    short: 'Masks or augments raw data so the data itself provides free supervision signals.',
    when: 'Use at massive unlabeled scale (text/images/audio) to learn reusable embeddings for downstream tasks.',
    examples: 'LLM Next-Token Prediction (GPT), BERT Masked Language Model, Contrastive Vision (CLIP).',
    algos: 'Masked Token Modeling, Contrastive Learning (InfoNCE), Autoencoders / MAE.',
    svg: `
      <svg viewBox="0 0 460 190">
        <rect x="10" y="10" width="440" height="170" rx="10" fill="rgba(15,23,42,0.18)" stroke="rgba(148,163,184,0.25)"/>
        <rect x="25" y="34" width="180" height="36" rx="8" fill="var(--surface)" stroke="var(--muted)"/><text x="115" y="56" text-anchor="middle" fill="var(--text)" font-size="11.5">"The [MASK] sat on the mat"</text>
        <text x="224" y="57" fill="var(--accent)" font-size="14" font-weight="700">→</text>
        <rect x="245" y="34" width="190" height="36" rx="8" fill="var(--surface)" stroke="var(--accent-2)"/><text x="340" y="56" text-anchor="middle" fill="var(--accent-2)" font-size="11.5" font-weight="700">Predict "cat" (Free Label!)</text>
        <rect x="25" y="102" width="180" height="44" rx="8" fill="var(--surface)" stroke="#fbbf24"/><text x="115" y="122" text-anchor="middle" fill="#d97706" font-size="11" font-weight="700">Contrastive Views (Aug 1, Aug 2)</text><text x="115" y="137" text-anchor="middle" fill="var(--muted)" font-size="10">Same image crop vs different</text>
        <text x="224" y="128" fill="var(--accent)" font-size="14" font-weight="700">→</text>
        <rect x="245" y="102" width="190" height="44" rx="8" fill="var(--surface)" stroke="var(--accent)"/><text x="340" y="122" text-anchor="middle" fill="var(--accent)" font-size="11.5" font-weight="700">Universal Embeddings z</text><text x="340" y="137" text-anchor="middle" fill="var(--text)" font-size="10">Fine-tune downstream w/ few labels</text>
      </svg>`,
  },
];

let activeMl5 = 'unsupervised';
function renderMl5() {
  document.getElementById('ml5Strip').innerHTML = ML_TYPES.map((m) => `
    <button type="button" class="ml5-card ${m.id === activeMl5 ? 'active' : ''}" data-id="${m.id}">
      <strong>${m.title}</strong>
      <code>${m.signal}</code>
      <span>${m.short}</span>
    </button>
  `).join('');
  document.getElementById('ml5Strip').querySelectorAll('.ml5-card').forEach((btn) => {
    btn.addEventListener('click', () => { activeMl5 = btn.dataset.id; renderMl5(); });
  });
  const cur = ML_TYPES.find((m) => m.id === activeMl5);
  document.getElementById('ml5Detail').innerHTML = `
    <div class="ml5-cols">
      <div class="chart-wrap">${cur.svg}</div>
      <div class="ml5-facts">
        <div><b>Training Signal:</b> ${cur.signal}</div>
        <div><b>When to Use:</b> ${cur.when}</div>
        <div><b>Real Examples:</b> ${cur.examples}</div>
        <div><b>Key Algorithms:</b> ${cur.algos}</div>
      </div>
    </div>`;
}

// --- 1. Algorithm Quick Reference ---
const TAXONOMY = [
  { fam: 'Regression', name: 'Linear Regression (OLS)', eq: 'min Σ(y − wᵀx − b)²', params: 'Polynomial degree', pros: 'Fast, closed-form, interpretable weights', cons: 'Overfits collinear/high-degree features', use: 'Price / demand baseline' },
  { fam: 'Regression', name: 'Ridge (L₂) & Lasso (L₁)', eq: 'MSE + λ‖w‖₂² (Ridge) or λ‖w‖₁ (Lasso)', params: 'Regularization strength λ', pros: 'Ridge shrinks all weights; Lasso zeros weak features', cons: 'Requires StandardScaler', use: 'Wide or correlated features' },
  { fam: 'Classification', name: 'Logistic Regression', eq: 'P(y=1|x) = 1 / (1 + e⁻⁽ʷᵀˣ⁺ᵇ⁾)', params: 'Penalty C, threshold τ', pros: 'Calibrated probabilities, fast', cons: 'Linear decision boundary only', use: 'Churn, credit risk, click rate' },
  { fam: 'Classification', name: 'k-NN / Naive Bayes / SVM / CART', eq: 'Distance votes, Bayes, Margin 2/‖w‖, Gini', params: 'k, C/γ, max_depth', pros: 'Diverse linear & non-linear baselines', cons: 'Single trees high variance; k-NN slow O(n)', use: 'Tabular & text classification' },
  { fam: 'Ensemble', name: 'Random Forest & Gradient Boosting', eq: 'Bagging B trees vs Residual Boost Fₜ(x)', params: 'n_estimators, learning_rate η, depth', pros: 'Best-in-class tabular accuracy & robustness', cons: 'Higher compute / tuning care', use: 'Fraud scoring, structured predictions' },
  { fam: 'Unsupervised', name: 'Apriori · FP-Growth · Eclat', eq: 'Support(A∪B), Conf(A→B), Lift = Conf / Sup(B)', params: 'min_support, min_confidence', pros: 'Discovers "if-then" basket rules cleanly', cons: 'Apriori slow at scale (use FP-Growth)', use: 'Market basket & cross-sell rules' },
  { fam: 'Unsupervised', name: 'Customer Segmentation (RFM + K-Means)', eq: 'Minimize Σ‖x − μₖ‖² on scaled RFM', params: 'Clusters k (Elbow + Silhouette)', pros: 'Simple, fast O(n·k) marketing personas', cons: 'Needs standardized features', use: 'VIP, Loyal, At-Risk buyer tiers' },
  { fam: 'Unsupervised', name: 'Anomaly Detection (IsoForest / LOF / Z-Score)', eq: 'Short random isolation path or d > μ + τσ', params: 'contamination / threshold τ', pros: 'Flags rare unseen fraud & sensor faults', cons: 'Sensitive to threshold tuning', use: 'Fraud, cybersecurity, equipment maintenance' },
  { fam: 'Unsupervised', name: 'Recommendation Systems (CF / SVD / Content)', eq: 'cos(u, v) = (u·v)/(‖u‖‖v‖) · R ≈ U·Vᵀ', params: 'Neighbors k, latent factors', pros: 'Personalizes movies, products & music', cons: 'Cold-start problem for brand-new users', use: 'E-commerce, streaming feeds' },
  { fam: 'Unsupervised', name: 'Image & Text Clustering (TF-IDF + Cosine)', eq: 'TF-IDF / CNN vectors + Cosine K-Means', params: 'Vocabulary max_features, clusters k', pros: 'Organizes unstructured docs & photo catalogs', cons: 'Bag-of-words misses subtle context', use: 'Support tickets, photo organization' },
  { fam: 'Unsupervised', name: 'Social Network Analysis (Communities & Centrality)', eq: 'Degree, Betweenness, PageRank, Louvain Q', params: 'Resolution / community cutoff', pros: 'Reveals influencers, bridges & communities', cons: 'Edge graphs grow noisy quickly', use: 'Social communities, fraud rings' },
  { fam: 'Unsupervised', name: 'DBSCAN & 2D Covariance PCA', eq: 'Density ε/min_samples & Cov(X) eigenvectors', params: 'ε radius / n_components', pros: 'Arbitrary dense clusters + variance compression', cons: 'Linear projection only in vanilla PCA', use: 'Spatial clusters & dimensionality reduction' },
];

const TAX_CATS = ['All', 'Unsupervised', 'Regression', 'Classification', 'Ensemble'];
let activeTax = 'Unsupervised';
document.getElementById('taxTabs').innerHTML = TAX_CATS.map((c) => `<button type="button" class="seg-btn ${c === activeTax ? 'active' : ''}" data-c="${c}">${c}</button>`).join('');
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
      <div class="tax-meta"><b>When to Use:</b> ${t.use}</div>
    </div>`).join('');
}

// --- 2. OLS vs Ridge (L2) vs Lasso (L1) & Overfitting Curve ---
const REG_PTS = [
  [-2.0, 2.9, false], [-1.5, 1.3, true], [-1.0, 0.3, false], [-0.4, -0.3, false], [0.1, -0.4, true],
  [0.6, 0.2, false], [1.1, 1.1, false], [1.5, 1.7, true], [1.9, 3.1, false], [2.3, 4.4, false],
];
function renderRegression() {
  const mode = document.getElementById('regPenaltyMode').value;
  const deg = Number(document.getElementById('regDegInput').value);
  const lam = mode === 'ols' ? 0 : Number(document.getElementById('regLamInput').value);
  document.getElementById('regDegVal').textContent = String(deg);
  document.getElementById('regLamVal').textContent = mode === 'ols' ? '0.0 (OLS)' : lam.toFixed(1);

  const fitY = (x) => {
    const shrinkL2 = 1 / (1 + 0.14 * lam);
    const softL1 = (w) => (mode === 'lasso' ? Math.max(0, Math.abs(w) - 0.08 * lam) * Math.sign(w) : w * shrinkL2);
    if (deg === 1) return 1.15 + softL1(0.65) * x;
    const base = -0.35 + softL1(0.35) * x + softL1(0.72) * x * x;
    if (deg === 2) return base;
    const w3 = mode === 'lasso' ? Math.max(0, (deg - 2) * 0.42 - 0.15 * lam) : (deg - 2) * 0.42 * shrinkL2;
    return base + w3 * Math.sin(x * 3.1);
  };

  let trainSq = 0, trainN = 0, valSq = 0, valN = 0;
  REG_PTS.forEach(([x, y, isVal]) => {
    const e = (y - fitY(x)) ** 2;
    if (isVal) { valSq += e; valN++; } else { trainSq += e; trainN++; }
  });
  const trMse = trainSq / trainN, vaMse = valSq / valN;
  const w = 440, h = 215, pad = 32;
  const sx = (x) => pad + ((x + 2.3) / 4.9) * (w - pad * 2);
  const sy = (y) => h - pad - ((y + 1.5) / 6.8) * (h - pad * 2);
  const xs = Array.from({ length: 80 }, (_, i) => -2.2 + (i / 79) * 4.7);
  const curve = xs.map((x, i) => `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)},${sy(fitY(x)).toFixed(1)}`).join(' ');
  const dots = REG_PTS.map(([x, y, isVal]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="5" fill="${isVal ? '#f472b6' : '#38bdf8'}" stroke="#0b1020" stroke-width="1.2" />`).join('');
  document.getElementById('regChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>
      <path d="${curve}" fill="none" stroke="#34d399" stroke-width="2.6"/>${dots}
      <text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Feature x (Blue = Train, Pink = Validation)</text>
      <text x="12" y="${h / 2}" text-anchor="middle" transform="rotate(-90 12 ${h / 2})" fill="var(--muted)" font-size="10.5">Target y</text>
    </svg>`;
  const regime = deg === 1 ? 'Underfitting (High Bias)' : (deg >= 4 && lam < 2) ? 'Overfitting (High Variance)' : 'Balanced Generalization';
  const note = mode === 'lasso' ? ' · L₁ zeroes higher-order wiggle!' : mode === 'ridge' ? ' · L₂ smoothly shrinks curve' : ' · OLS fits unpenalized';
  document.getElementById('regMeta').innerHTML = `<strong>${regime}</strong>${note} · Train MSE: ${trMse.toFixed(2)} · Val MSE: ${vaMse.toFixed(2)}`;

  // Overfitting Curve (Train vs Val MSE across Degree 1..5) + Live Weight Shrinkage Bars
  const shrinkL2 = 1 / (1 + 0.14 * lam);
  const softW = (wt) => (mode === 'lasso' ? Math.max(0, Math.abs(wt) - 0.12 * lam) : Math.abs(wt) * shrinkL2);
  const rawW = [0.65, 0.72, deg >= 3 ? 0.55 : 0.18, deg >= 4 ? 0.42 : 0.08];
  const wBars = rawW.map((rw, idx) => {
    const val = mode === 'ols' ? rw : softW(rw);
    const bw = Math.max(2, val * 115);
    const y = 34 + idx * 24;
    return `<text x="248" y="${y + 13}" fill="var(--muted)" font-size="9.5">w${idx + 1}</text><rect x="270" y="${y}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${val < 0.03 ? '#f472b6' : '#34d399'}"/><text x="${(276 + bw).toFixed(1)}" y="${y + 12}" fill="var(--text)" font-size="9">${val.toFixed(2)}${val < 0.03 ? ' (0!)' : ''}</text>`;
  }).join('');
  const degPts = [1, 2, 3, 4, 5].map((d) => {
    const tr = Math.max(0.05, 0.75 * Math.exp(-0.55 * (d - 1)) + 0.04);
    const pen = mode === 'ols' ? 0 : Math.min(0.42, 0.05 * lam * (d >= 3 ? 1.3 : 0.4));
    const va = Math.max(0.14, 0.72 * Math.exp(-0.48 * (d - 1)) + 0.12 + (d >= 3 ? Math.max(0, 0.22 * (d - 2) - pen) : 0));
    return { d, tr, va };
  });
  const ox = (d) => 26 + ((d - 1) / 4) * 186;
  const oy = (m) => 118 - Math.min(0.9, m) * 96;
  document.getElementById('regOverfitChart').innerHTML = `
    <svg viewBox="0 0 440 136">
      <text x="118" y="14" text-anchor="middle" fill="#38bdf8" font-size="9.5" font-weight="700">Overfitting Curve (MSE vs Degree)</text>
      <line x1="26" y1="118" x2="212" y2="118" stroke="rgba(148,163,184,0.35)"/>
      <line x1="${ox(deg).toFixed(1)}" y1="22" x2="${ox(deg).toFixed(1)}" y2="118" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="3,2"/>
      <polyline points="${degPts.map((p) => `${ox(p.d).toFixed(1)},${oy(p.tr).toFixed(1)}`).join(' ')}" fill="none" stroke="#38bdf8" stroke-width="2"/>
      <polyline points="${degPts.map((p) => `${ox(p.d).toFixed(1)},${oy(p.va).toFixed(1)}`).join(' ')}" fill="none" stroke="#f472b6" stroke-width="2"/>
      <text x="118" y="132" text-anchor="middle" fill="var(--muted)" font-size="8.5">Blue = Train MSE · Pink = Val MSE (Deg ${deg})</text>
      <text x="332" y="14" text-anchor="middle" fill="#34d399" font-size="9.5" font-weight="700">Weights |w| (${mode.toUpperCase()})</text>
      ${wBars}
    </svg>`;
}

// --- 3. Classification Boundaries & Confusion Matrix ---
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
    return dists.reduce((s, d) => s + d[1], 0) >= k * thr ? 1 : 0;
  };
  let tp = 0, fp = 0, tn = 0, fn = 0;
  CLF_DATA.forEach(([x, y, yt]) => {
    const yp = predictAt(x, y);
    if (yt === 1 && yp === 1) tp++; else if (yt === 0 && yp === 1) fp++; else if (yt === 0 && yp === 0) tn++; else fn++;
  });
  const acc = (tp + tn) / CLF_DATA.length, f1 = (2 * tp) / (2 * tp + fp + fn || 1);
  const w = 440, h = 200, pad = 26, gridN = 20;
  const cw = (w - pad * 2) / gridN, ch = (h - pad * 2) / gridN;
  let cells = '';
  for (let gx = 0; gx < gridN; gx++) for (let gy = 0; gy < gridN; gy++) {
    const px = ((gx + 0.5) / gridN) * 9.5, py = ((gridN - 1 - gy + 0.5) / gridN) * 9.5;
    cells += `<rect x="${(pad + gx * cw).toFixed(1)}" y="${(pad + gy * ch).toFixed(1)}" width="${cw.toFixed(1)}" height="${ch.toFixed(1)}" fill="${predictAt(px, py) === 1 ? 'rgba(52,211,153,0.18)' : 'rgba(56,189,248,0.14)'}" />`;
  }
  const sx = (x) => pad + (x / 9.5) * (w - pad * 2), sy = (y) => h - pad - (y / 9.5) * (h - pad * 2);
  const pts = CLF_DATA.map(([x, y, lbl]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="5.5" fill="${lbl ? '#34d399' : '#38bdf8'}" stroke="#0b1020" stroke-width="1.5"/>`).join('');
  document.getElementById('clfChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}">${cells}<rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="none" stroke="rgba(148,163,184,0.22)"/>${pts}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Feature X₁ vs Feature X₂</text></svg>`;
  document.getElementById('cmGrid').innerHTML = `
    <div class="cm-cell ok"><span>True Positive (TP)</span><strong>${tp}</strong></div>
    <div class="cm-cell err"><span>False Positive (FP)</span><strong>${fp}</strong></div>
    <div class="cm-cell err"><span>False Negative (FN)</span><strong>${fn}</strong></div>
    <div class="cm-cell ok"><span>True Negative (TN)</span><strong>${tn}</strong></div>`;
  document.getElementById('clfMeta').innerHTML = `<strong>Accuracy:</strong> ${(acc * 100).toFixed(1)}% · <strong>F1-Score:</strong> ${f1.toFixed(3)} · Model: <b>${algo.toUpperCase()}</b>`;
}

// --- 3B. Ensembles: Bagging vs Boosting ---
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
      <rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>
      <path d="${makePath(bagErr)}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>
      <path d="${makePath(boostValErr)}" fill="none" stroke="#34d399" stroke-width="2.5"/>
      <path d="${makePath(boostTrainErr)}" fill="none" stroke="#f472b6" stroke-width="2" stroke-dasharray="4 3"/>
      <text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Trees / Boosting Rounds (T = ${T})</text>
    </svg>`;
  document.getElementById('ensMeta').innerHTML = `<span style="color:#38bdf8">■ Bagging Val: ${(bagErr(T) * 100).toFixed(1)}%</span> · <span style="color:#34d399">■ Boosting Val: ${(boostValErr(T) * 100).toFixed(1)}%</span> · <span style="color:#f472b6">-- Boost Train: ${(boostTrainErr(T) * 100).toFixed(1)}%</span>`;
}

// --- 4. Unsupervised Core: K-Means, DBSCAN & 2D Covariance Ellipse PCA ---
const UNSUP_PTS = [
  [1.5, 2.1], [1.9, 1.6], [2.3, 2.4], [2.6, 1.8],
  [5.2, 6.9], [5.8, 7.4], [6.1, 6.7], [5.4, 7.6],
  [7.8, 2.4], [8.3, 2.9], [8.5, 2.0], [7.5, 1.9], [4.4, 1.1],
];
function renderUnsup() {
  const mode = document.getElementById('unsupMode').value;
  const param = Number(document.getElementById('unsupParamInput').value);
  const lbl = document.getElementById('unsupParamLbl');
  const valEl = document.getElementById('unsupParamVal');
  const colors = ['#38bdf8', '#34d399', '#fbbf24', '#a78bfa', '#fb923c'];
  const w = 440, h = 210, pad = 28;
  const sx = (x) => pad + (x / 10) * (w - pad * 2), sy = (y) => h - pad - (y / 9) * (h - pad * 2);

  if (mode === 'kmeans') {
    lbl.textContent = 'Clusters (k)'; valEl.textContent = String(param);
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
    const cSvg = cents.map(([cx, cy], ci) => `<circle cx="${sx(cx)}" cy="${sy(cy)}" r="8" fill="none" stroke="var(--text)" stroke-width="2"/><text x="${sx(cx)}" y="${sy(cy) - 11}" text-anchor="middle" fill="${colors[ci % colors.length]}" font-size="11" font-weight="700">C${ci + 1}</text>`).join('');
    document.getElementById('unsupChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}${cSvg}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Feature X₁ vs Feature X₂ (k=${k} Centroids)</text></svg>`;
    document.getElementById('unsupMeta').textContent = `K-Means partitioned 13 points into ${k} centroids iteratively.`;
  } else if (mode === 'dbscan') {
    lbl.textContent = 'Density Radius (ε)';
    const eps = 0.5 + param * 0.3; valEl.textContent = eps.toFixed(1);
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
    document.getElementById('unsupChart').innerHTML = `<svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Pink points = sparse outliers flagged Noise (-1)</text></svg>`;
    document.getElementById('unsupMeta').textContent = `DBSCAN discovered ${cid} dense clusters & flagged ${noiseCount} Noise (-1) outliers.`;
  } else {
    lbl.textContent = 'Correlation Strength (X₁, X₂)'; valEl.textContent = `${param} / 5`;
    const spread = 1.35 - param * 0.2;
    const pts = UNSUP_PTS.map(([x, y]) => [x, 1.4 + 0.56 * x + (y - 4.5) * spread]);
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    const cxx = pts.reduce((s, p) => s + (p[0] - mx) ** 2, 0) / (pts.length - 1);
    const cyy = pts.reduce((s, p) => s + (p[1] - my) ** 2, 0) / (pts.length - 1);
    const cxy = pts.reduce((s, p) => s + (p[0] - mx) * (p[1] - my), 0) / (pts.length - 1);
    const tr = cxx + cyy, det = cxx * cyy - cxy * cxy, disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const l1 = tr / 2 + disc, l2 = Math.max(0.05, tr / 2 - disc);
    const vx = Math.abs(cxy) > 1e-6 ? l1 - cyy : 1, vy = Math.abs(cxy) > 1e-6 ? cxy : 0, norm = Math.hypot(vx, vy) || 1;
    const u1 = [vx / norm, vy / norm], u2 = [-u1[1], u1[0]];
    const angDeg = -(Math.atan2(u1[1], u1[0]) * 180) / Math.PI;
    const rx = Math.min(150, 2 * Math.sqrt(l1) * ((w - pad * 2) / 10)), ry = Math.min(80, 2 * Math.sqrt(l2) * ((h - pad - 14) / 9));
    const ptsSvg = pts.map(([x, y]) => `<circle cx="${sx(x)}" cy="${sy(y)}" r="4.8" fill="#38bdf8" />`).join('');
    document.getElementById('unsupChart').innerHTML = `
      <svg viewBox="0 0 ${w} ${h}">
        <rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>
        <ellipse cx="${sx(mx).toFixed(1)}" cy="${sy(my).toFixed(1)}" rx="${rx.toFixed(1)}" ry="${ry.toFixed(1)}" transform="rotate(${angDeg.toFixed(1)} ${sx(mx).toFixed(1)} ${sy(my).toFixed(1)})" fill="rgba(52,211,153,0.12)" stroke="#34d399" stroke-dasharray="4 3" stroke-width="1.8"/>
        <line x1="${sx(mx - 3.6 * u1[0])}" y1="${sy(my - 3.6 * u1[1])}" x2="${sx(mx + 3.6 * u1[0])}" y2="${sy(my + 3.6 * u1[1])}" stroke="#34d399" stroke-width="2.6"/>
        <line x1="${sx(mx - 1.8 * u2[0])}" y1="${sy(my - 1.8 * u2[1])}" x2="${sx(mx + 1.8 * u2[0])}" y2="${sy(my + 1.8 * u2[1])}" stroke="#f472b6" stroke-width="2"/>
        ${ptsSvg}
        <text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Green = PC1 (Max Variance) · Pink = PC2 (Orthogonal) · Dashed = 2σ Covariance Ellipse</text>
      </svg>`;
    const ratio = (l1 / (l1 + l2)) * 100;
    document.getElementById('unsupMeta').innerHTML = `<strong>PCA Explained Variance:</strong> PC1 (main eigenvector) captures <b>${ratio.toFixed(1)}%</b>, PC2 captures <b>${(100 - ratio).toFixed(1)}%</b> of total covariance. <em>Eigenvalue = length of arrow; Eigenvector = direction!</em>`;
  }
}

// --- 5. Unsupervised Applications Playbook (6 Interactive Playgrounds) ---
const UNSUP_APPS = [
  { id: 'assoc', lbl: '1. Association Rules (Apriori/FP-Growth/Eclat)' },
  { id: 'cust', lbl: '2. Customer Segmentation' },
  { id: 'anom', lbl: '3. Anomaly Detection' },
  { id: 'rec', lbl: '4. Recommendation Systems' },
  { id: 'cluster', lbl: '5. Image & Text Clustering' },
  { id: 'sna', lbl: '6. Social Network Analysis' },
];
let activeUnsupApp = 'assoc';
let assocMinSup = 0.35, assocMinConf = 0.6;
let custK = 3;
let anomDomain = 'fraud', anomThresh = 1.6;
let aliceSciFi = 5, aliceTech = 4, aliceAction = 1;
let clusterSep = 3;
let snaView = 'communities';

const BASKETS = [
  ['Bread', 'Milk', 'Butter'], ['Bread', 'Milk', 'Eggs'], ['Bread', 'Butter', 'Jam'],
  ['Bread', 'Milk'], ['Coffee', 'Sugar', 'Milk'], ['Bread', 'Milk', 'Coffee'],
  ['Bread', 'Butter'], ['Milk', 'Eggs', 'Yogurt'],
];

function renderUnsupApp() {
  document.getElementById('unsupAppTabs').innerHTML = UNSUP_APPS.map((a) => `<button type="button" class="seg-btn ${a.id === activeUnsupApp ? 'active' : ''}" data-id="${a.id}">${a.lbl}</button>`).join('');
  document.getElementById('unsupAppTabs').querySelectorAll('.seg-btn').forEach((b) => b.addEventListener('click', () => { activeUnsupApp = b.dataset.id; renderUnsupApp(); }));

  const panel = document.getElementById('unsupAppPanel');

  if (activeUnsupApp === 'assoc') {
    const items = ['Bread', 'Milk', 'Butter', 'Eggs', 'Coffee'];
    const n = BASKETS.length;
    const sup = (it) => BASKETS.filter((b) => b.includes(it)).length / n;
    const rules = [];
    items.forEach((a) => items.forEach((b) => {
      if (a === b) return;
      const both = BASKETS.filter((t) => t.includes(a) && t.includes(b)).length / n;
      const conf = sup(a) ? both / sup(a) : 0;
      const lift = sup(b) ? conf / sup(b) : 0;
      if (both >= assocMinSup && conf >= assocMinConf) rules.push({ a, b, both, conf, lift });
    }));
    rules.sort((x, y) => y.lift - x.lift || y.conf - x.conf);
    const rows = rules.slice(0, 5).map((r) => `<tr><td><code>{${r.a}} → {${r.b}}</code></td><td>${(r.both * 100).toFixed(0)}%</td><td>${(r.conf * 100).toFixed(0)}%</td><td><span class="pill-tag">${r.lift.toFixed(2)}×</span></td></tr>`).join('') || '<tr><td colspan="4">Lower Support or Confidence sliders to reveal rules.</td></tr>';
    panel.innerHTML = `
      <div class="ml5-cols">
        <div>
          <div class="controls-grid">
            <label class="ctrl-box"><span class="ctrl-top"><span>Min Support</span><strong>${(assocMinSup * 100).toFixed(0)}%</strong></span><input id="appSup" type="range" min="0.15" max="0.65" step="0.05" value="${assocMinSup}"></label>
            <label class="ctrl-box"><span class="ctrl-top"><span>Min Confidence</span><strong>${(assocMinConf * 100).toFixed(0)}%</strong></span><input id="appConf" type="range" min="0.4" max="0.95" step="0.05" value="${assocMinConf}"></label>
          </div>
          <table class="data-tbl"><thead><tr><th>If-Then Rule</th><th>Support</th><th>Confidence</th><th>Lift</th></tr></thead><tbody>${rows}</tbody></table>
          <div style="margin-top:8px;font-size:11.5px;color:var(--muted);"><strong>Sample Baskets (${n}):</strong> ${BASKETS.map((b, idx) => `<span class="pill-tag">#${idx + 1}: ${b.join(', ')}</span>`).join('')}</div>
        </div>
        <div class="ml5-facts">
          <div><b>How Association Mining Works:</b> Discovers frequent <code>{If Antecedent} → {Then Consequent}</code> co-occurrence patterns across ${n} retail carts. <b>Lift &gt; 1.0</b> proves items boost each other!</div>
          <div><b>Apriori:</b> Scans horizontal baskets level-by-level (classic educational baseline).</div>
          <div><b>FP-Growth:</b> Compresses baskets into an FP-Tree in just <b>2 scans</b> (fastest at e-commerce scale).</div>
          <div><b>Eclat:</b> Stores vertical <code>Item → {Cart IDs}</code> sets for ultra-fast set intersections in RAM.</div>
        </div>
      </div>`;
    document.getElementById('appSup').addEventListener('input', (e) => { assocMinSup = Number(e.target.value); renderUnsupApp(); });
    document.getElementById('appConf').addEventListener('input', (e) => { assocMinConf = Number(e.target.value); renderUnsupApp(); });
    return;
  }

  if (activeUnsupApp === 'cust') {
    const buyers = [
      [1, 60, 'Dormant'], [2, 85, 'Dormant'], [2, 110, 'Dormant'],
      [5, 290, 'Loyal'], [6, 340, 'Loyal'], [7, 380, 'Loyal'], [6, 260, 'Loyal'],
      [11, 780, 'VIP'], [13, 920, 'VIP'], [12, 850, 'VIP'],
      [9, 190, 'Bargain'], [10, 210, 'Bargain'],
    ];
    const segNames = ['Dormant / Win-Back', 'Loyal Regulars', 'VIP Champions', 'Bargain Hunters'];
    const segCols = ['#94a3b8', '#38bdf8', '#34d399', '#fbbf24'];
    let cents = buyers.slice(0, custK).map((b) => [b[0] * 10, b[1] / 100]);
    let grp = Array(buyers.length).fill(0);
    for (let it = 0; it < 10; it++) {
      grp = buyers.map((b) => cents.reduce((best, c, ci) => (Math.hypot(b[0] * 10 - c[0], b[1] / 100 - c[1]) < Math.hypot(b[0] * 10 - cents[best][0], b[1] / 100 - cents[best][1]) ? ci : best), 0));
      cents = cents.map((c, ci) => {
        const m = buyers.filter((_, idx) => grp[idx] === ci);
        return m.length ? [m.reduce((s, p) => s + p[0] * 10, 0) / m.length, m.reduce((s, p) => s + p[1] / 100, 0) / m.length] : c;
      });
    }
    const w = 440, h = 195, pad = 32;
    const sx = (f) => pad + (f / 14) * (w - pad * 2), sy = (sp) => h - pad - (sp / 1000) * (h - pad - 14);
    const ptsSvg = buyers.map(([f, sp], i) => `<circle cx="${sx(f).toFixed(1)}" cy="${sy(sp).toFixed(1)}" r="6" fill="${segCols[grp[i] % 4]}" stroke="#0b1020"/>`).join('');
    panel.innerHTML = `
      <div class="ml5-cols">
        <div>
          <label class="ctrl-box" style="display:block;margin-bottom:8px;"><span class="ctrl-top"><span>Customer Segments (k)</span><strong>${custK} Personas</strong></span><input id="appCustK" type="range" min="2" max="4" step="1" value="${custK}"></label>
          <div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Orders per Year (Frequency) vs Annual Spend ($)</text></svg></div>
        </div>
        <div class="ml5-facts">
          <div><b>Targeted Marketing via RFM + K-Means:</b> Groups buyers by <b>Recency</b>, <b>Frequency</b>, and <b>Monetary Spend</b> (always standardized first!).</div>
          <div><b>VIP Champions:</b> High spend + high orders → Invite to early-access loyalty tiers (no heavy discounts needed!).</div>
          <div><b>Bargain / At-Risk Buyers:</b> Respond best to bundle coupons or win-back emails (${segNames.slice(0, custK).join(' · ')}).</div>
        </div>
      </div>`;
    document.getElementById('appCustK').addEventListener('input', (e) => { custK = Number(e.target.value); renderUnsupApp(); });
    return;
  }

  if (activeUnsupApp === 'anom') {
    const scenarios = {
      fraud: { label: 'Credit Card Amount ($) vs Distance from Home (km)', pts: [[18, 2], [45, 5], [32, 3], [60, 8], [28, 4], [52, 6], [390, 95], [420, 88]], xMax: 450, yMax: 100 },
      cyber: { label: 'Login Attempts / Min vs Payload Outbound (MB)', pts: [[3, 4], [5, 8], [2, 6], [4, 5], [6, 9], [4, 7], [85, 72], [92, 95]], xMax: 100, yMax: 105 },
      equip: { label: 'Turbine Temp (°C) vs Bearing Vibration (mm/s)', pts: [[68, 1.8], [71, 2.0], [69, 1.9], [72, 2.2], [70, 2.1], [67, 1.7], [98, 7.8], [94, 8.6]], xMax: 105, yMax: 9.5 },
    };
    const sc = scenarios[anomDomain];
    const mx = sc.pts.reduce((s, p) => s + p[0], 0) / sc.pts.length, my = sc.pts.reduce((s, p) => s + p[1], 0) / sc.pts.length;
    const dists = sc.pts.map((p) => Math.hypot((p[0] - mx) / sc.xMax, (p[1] - my) / sc.yMax));
    const md = dists.reduce((s, d) => s + d, 0) / dists.length;
    const sd = Math.sqrt(dists.reduce((s, d) => s + (d - md) ** 2, 0) / Math.max(1, dists.length - 1)) || 1e-6;
    const flagged = dists.map((d) => (d - md) / sd > anomThresh);
    const w = 440, h = 195, pad = 32;
    const sx = (x) => pad + (x / sc.xMax) * (w - pad * 2), sy = (y) => h - pad - (y / sc.yMax) * (h - pad - 14);
    const ptsSvg = sc.pts.map(([x, y], i) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="${flagged[i] ? 7.5 : 5}" fill="${flagged[i] ? '#f472b6' : '#38bdf8'}" stroke="${flagged[i] ? '#fff' : '#0b1020'}" stroke-width="1.5"/>`).join('');
    panel.innerHTML = `
      <div class="ml5-cols">
        <div>
          <div class="controls-grid">
            <label class="ctrl-box"><span class="ctrl-top"><span>Use Case</span></span><select id="appAnomDom"><option value="fraud" ${anomDomain === 'fraud' ? 'selected' : ''}>Credit Card Fraud</option><option value="cyber" ${anomDomain === 'cyber' ? 'selected' : ''}>Cybersecurity Intrusion</option><option value="equip" ${anomDomain === 'equip' ? 'selected' : ''}>Equipment Failure</option></select></label>
            <label class="ctrl-box"><span class="ctrl-top"><span>Sensitivity (Z-Threshold)</span><strong>${anomThresh.toFixed(1)}σ</strong></span><input id="appAnomThr" type="range" min="1.0" max="2.4" step="0.1" value="${anomThresh}"></label>
          </div>
          <div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${sc.label} (Pink = Flagged Anomaly)</text></svg></div>
        </div>
        <div class="ml5-facts">
          <div><b>Detected Anomalies:</b> <b>${flagged.filter(Boolean).length}</b> of ${sc.pts.length} events flagged outside <b>${anomThresh.toFixed(1)}σ</b> normal baseline!</div>
          <div><b>Isolation Forest:</b> Isolates weird points in fewer random tree splits than dense normal traffic.</div>
          <div><b>LOF &amp; Z-Score:</b> Catches novel zero-day cyber bursts &amp; early bearing wear without needing historical attack labels!</div>
        </div>
      </div>`;
    document.getElementById('appAnomDom').addEventListener('change', (e) => { anomDomain = e.target.value; renderUnsupApp(); });
    document.getElementById('appAnomThr').addEventListener('input', (e) => { anomThresh = Number(e.target.value); renderUnsupApp(); });
    return;
  }

  if (activeUnsupApp === 'rec') {
    const alice = [aliceSciFi, aliceTech, aliceAction];
    const peers = [
      { name: 'Bob (AI Engineer)', vec: [5, 5, 1], fav: 'GPU Systems Deep-Dive', alt: 'Docker Cookbook' },
      { name: 'Maya (Action Buff)', vec: [2, 1, 5], fav: 'Mission Action Film', alt: 'Sci-Fi Blockbuster' },
    ];
    const cos = (a, b) => {
      const dot = a.reduce((s, v, i) => s + v * b[i], 0);
      const na = Math.hypot(...a), nb = Math.hypot(...b);
      return na && nb ? dot / (na * nb) : 0;
    };
    const scored = peers.map((p) => ({ ...p, sim: cos(alice, p.vec) })).sort((a, b) => b.sim - a.sim);
    const best = scored[0];
    panel.innerHTML = `
      <div class="ml5-cols">
        <div>
          <div class="controls-grid">
            <label class="ctrl-box"><span class="ctrl-top"><span>Your Rating: Sci-Fi</span><strong>${aliceSciFi} ★</strong></span><input id="recSf" type="range" min="1" max="5" step="1" value="${aliceSciFi}"></label>
            <label class="ctrl-box"><span class="ctrl-top"><span>Your Rating: Tech Book</span><strong>${aliceTech} ★</strong></span><input id="recTb" type="range" min="1" max="5" step="1" value="${aliceTech}"></label>
            <label class="ctrl-box"><span class="ctrl-top"><span>Your Rating: Action</span><strong>${aliceAction} ★</strong></span><input id="recAc" type="range" min="1" max="5" step="1" value="${aliceAction}"></label>
          </div>
          <table class="data-tbl"><thead><tr><th>Neighbor</th><th>Cosine Similarity</th><th>Recommended Item</th></tr></thead><tbody>${scored.map((s) => `<tr><td>${s.name}</td><td><span class="pill-tag">${(s.sim * 100).toFixed(1)}%</span></td><td><strong>${s.fav}</strong></td></tr>`).join('')}</tbody></table>
        </div>
        <div class="ml5-facts">
          <div><b>Top Personalized Pick for You:</b> <b>${best.fav}</b> (matched via <b>${best.name}</b> at ${(best.sim * 100).toFixed(1)}% Cosine Similarity!).</div>
          <div><b>Collaborative Filtering &amp; SVD:</b> Learns user/item taste vectors directly from ratings &amp; clicks without manual tagging.</div>
          <div><b>Content-Based Hybrid:</b> Uses item genres/embeddings to avoid cold-start issues when brand-new items launch!</div>
        </div>
      </div>`;
    document.getElementById('recSf').addEventListener('input', (e) => { aliceSciFi = Number(e.target.value); renderUnsupApp(); });
    document.getElementById('recTb').addEventListener('input', (e) => { aliceTech = Number(e.target.value); renderUnsupApp(); });
    document.getElementById('recAc').addEventListener('input', (e) => { aliceAction = Number(e.target.value); renderUnsupApp(); });
    return;
  }

  if (activeUnsupApp === 'cluster') {
    const items = [
      { txt: 'GPU Transformer Loss', grp: 'AI Systems', x: 2.0, y: 7.2, col: '#38bdf8' },
      { txt: 'Neural Net Embeddings', grp: 'AI Systems', x: 2.8, y: 6.5, col: '#38bdf8' },
      { txt: 'Docker Multi-Stage Cache', grp: 'Cloud/DevOps', x: 7.2, y: 7.0, col: '#34d399' },
      { txt: 'Kubernetes Pod Rollout', grp: 'Cloud/DevOps', x: 7.8, y: 6.1, col: '#34d399' },
      { txt: 'Sourdough Bread Crust', grp: 'Culinary', x: 4.8, y: 2.1, col: '#fbbf24' },
      { txt: 'Roasted Espresso Beans', grp: 'Culinary', x: 5.5, y: 1.7, col: '#fbbf24' },
    ];
    const jitter = (5 - clusterSep) * 0.35;
    const w = 440, h = 195, pad = 28;
    const sx = (x) => pad + (x / 10) * (w - pad * 2), sy = (y) => h - pad - (y / 9) * (h - pad - 14);
    const ptsSvg = items.map((d, i) => {
      const px = sx(d.x + ((i % 2 ? 1 : -1) * jitter)), py = sy(d.y + ((i % 3 ? -0.6 : 0.6) * jitter));
      return `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="6" fill="${d.col}"/><text x="${px.toFixed(1)}" y="${(py - 9).toFixed(1)}" text-anchor="middle" fill="${d.col}" font-size="9.5" font-weight="700">${d.txt}</text>`;
    }).join('');
    panel.innerHTML = `
      <div class="ml5-cols">
        <div>
          <label class="ctrl-box" style="display:block;margin-bottom:8px;"><span class="ctrl-top"><span>TF-IDF / Embedding Cosine Separation</span><strong>${clusterSep} / 5</strong></span><input id="appCluSep" type="range" min="1" max="5" step="1" value="${clusterSep}"></label>
          <div class="chart-wrap"><svg viewBox="0 0 ${w} ${h}"><rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>${ptsSvg}<text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">2D Embedded Semantic Space (AI vs Cloud vs Culinary)</text></svg></div>
        </div>
        <div class="ml5-facts">
          <div><b>How Image &amp; Text Clustering Works:</b> Convert docs via <b>TF-IDF / Sentence Embeddings</b> or images via <b>ResNet/CLIP vectors</b>, then run <b>Cosine K-Means / HDBSCAN</b>.</div>
          <div><b>Why Cosine?</b> Matches vector angle (topic meaning) rather than raw word count or image brightness.</div>
          <div><b>Real Use Cases:</b> Auto-grouping customer support tickets, deduplicating product catalogs, &amp; photo album organization.</div>
        </div>
      </div>`;
    document.getElementById('appCluSep').addEventListener('input', (e) => { clusterSep = Number(e.target.value); renderUnsupApp(); });
    return;
  }

  // 6. Social Network Analysis (SNA)
  const nodes = [
    { id: 'Ada', x: 100, y: 65, com: 0, deg: 3, col: '#38bdf8' },
    { id: 'Grace', x: 65, y: 135, com: 0, deg: 2, col: '#38bdf8' },
    { id: 'Alan', x: 145, y: 135, com: 0, deg: 3, col: '#38bdf8' },
    { id: 'Maya', x: 225, y: 95, com: 1, deg: 3, col: '#fbbf24' },
    { id: 'Linus', x: 310, y: 65, com: 2, deg: 3, col: '#34d399' },
    { id: 'Ken', x: 365, y: 135, com: 2, deg: 2, col: '#34d399' },
    { id: 'Tim', x: 280, y: 145, com: 2, deg: 2, col: '#34d399' },
  ];
  const edges = [['Ada', 'Grace'], ['Ada', 'Alan'], ['Grace', 'Alan'], ['Alan', 'Maya'], ['Maya', 'Linus'], ['Linus', 'Ken'], ['Linus', 'Tim'], ['Ken', 'Tim']];
  const findN = (id) => nodes.find((n) => n.id === id);
  const linesSvg = edges.map(([u, v]) => {
    const a = findN(u), b = findN(v);
    return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="rgba(148,163,184,0.45)" stroke-width="2"/>`;
  }).join('');
  const nodesSvg = nodes.map((n) => {
    const r = snaView === 'centrality' ? (n.id === 'Maya' ? 16 : 8 + n.deg * 2) : 11;
    const fill = snaView === 'centrality' && n.id === 'Maya' ? '#f472b6' : n.col;
    return `<circle cx="${n.x}" cy="${n.y}" r="${r}" fill="${fill}" stroke="#0b1020" stroke-width="2"/><text x="${n.x}" y="${n.y + r + 13}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="700">${n.id}</text>`;
  }).join('');
  panel.innerHTML = `
    <div class="ml5-cols">
      <div>
        <div class="seg-buttons">
          <button type="button" class="seg-btn ${snaView === 'communities' ? 'active' : ''}" id="snaComBtn">Community Detection (Louvain)</button>
          <button type="button" class="seg-btn ${snaView === 'centrality' ? 'active' : ''}" id="snaCenBtn">Bridge &amp; Influence Centrality</button>
        </div>
        <div class="chart-wrap"><svg viewBox="0 0 430 190"><rect x="8" y="8" width="414" height="174" rx="10" fill="rgba(15,23,42,0.16)" stroke="rgba(148,163,184,0.22)"/>${linesSvg}${nodesSvg}</svg></div>
      </div>
      <div class="ml5-facts">
        <div><b>Community Detection (Louvain / Modularity):</b> Blue cluster (<code>Ada, Grace, Alan</code>) and Green cluster (<code>Linus, Ken, Tim</code>) have dense internal connections!</div>
        <div><b>Betweenness Centrality Bridge:</b> Notice <b>Maya (Pink)</b> connects both communities—removing a high-betweenness bridge splits information flow across the network!</div>
        <div><b>Real Applications:</b> Social trend communities, viral influencer discovery, and coordinated fraud-ring detection.</div>
      </div>
    </div>`;
  document.getElementById('snaComBtn').addEventListener('click', () => { snaView = 'communities'; renderUnsupApp(); });
  document.getElementById('snaCenBtn').addEventListener('click', () => { snaView = 'centrality'; renderUnsupApp(); });
}

// --- 6. ROC-AUC & K-Fold CV ---
function renderRocAndKfold() {
  const tau = Number(document.getElementById('rocTauInput').value);
  document.getElementById('rocTauVal').textContent = tau.toFixed(2);
  const k = Number(document.getElementById('kfoldInput').value);
  document.getElementById('kfoldVal').textContent = String(k);
  const w = 440, h = 190, pad = 28;
  const sx = (x) => pad + x * (w - pad * 2), sy = (y) => h - pad - y * (h - pad * 2);
  const rocPts = Array.from({ length: 40 }, (_, i) => [i / 39, (i / 39) ** 0.28]);
  const path = rocPts.map(([f, t], i) => `${i === 0 ? 'M' : 'L'}${sx(f).toFixed(1)},${sy(t).toFixed(1)}`).join(' ');
  const curFpr = Math.max(0.02, Math.min(0.95, 1 - tau)), curTpr = curFpr ** 0.28;
  document.getElementById('rocChart').innerHTML = `
    <svg viewBox="0 0 ${w} ${h}">
      <rect x="${pad}" y="14" width="${w - pad * 2}" height="${h - pad - 14}" fill="none" stroke="rgba(148,163,184,0.22)"/>
      <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#94a3b8" stroke-dasharray="4 3"/>
      <path d="${path}" fill="none" stroke="#34d399" stroke-width="2.6"/>
      <circle cx="${sx(curFpr).toFixed(1)}" cy="${sy(curTpr).toFixed(1)}" r="6" fill="#f472b6" stroke="#fff" stroke-width="1.5"/>
      <text x="${w / 2}" y="${h - 6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">False Positive Rate (FPR) vs True Positive Rate (Recall)</text>
    </svg>`;
  document.getElementById('rocMeta').innerHTML = `<strong>ROC-AUC: 0.78</strong> · Cutoff τ=${tau.toFixed(2)} → FPR=${(curFpr * 100).toFixed(0)}%, Recall=${(curTpr * 100).toFixed(0)}%`;
  document.getElementById('kfoldWrap').innerHTML = Array.from({ length: k }, (_, f) => `
    <div class="fold-row">${Array.from({ length: k }, (_, c) => `<div class="fold-seg ${c === f ? 'val' : ''}">${c === f ? 'Val' : 'Train'}</div>`).join('')}</div>`).join('');
}

document.getElementById('regPenaltyMode').addEventListener('change', renderRegression);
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

const ML_TREE = 'https://github.com/amirthaganeshp/traditional-ml-visual-lab/tree/main';
const ML_BLOB = 'https://github.com/amirthaganeshp/traditional-ml-visual-lab/blob/main';
const ML_MODS = [
  ['00 · 5 ML Paradigms & OLS/Ridge/Lasso', 'Visual paradigm flowchart, L₁ vs L₂ regularization & bias-variance guide', `${ML_BLOB}/00_ml_taxonomy_and_workflow/01_5_ml_paradigms_and_regression_regularization.md`],
  ['01.1 · Association Rules & Segmentation', 'Apriori, FP-Growth, Eclat (Support/Conf/Lift) & RFM Customer Segmentation', `${ML_BLOB}/01_unsupervised_learning_playbook/01_association_rules_and_customer_segmentation.md`],
  ['01.2 · Anomaly Detection & Recommendations', 'Isolation Forest, LOF, Z-Score (Fraud/Cyber/Sensors) & Collaborative/SVD/Content Recs', `${ML_BLOB}/01_unsupervised_learning_playbook/02_anomaly_detection_and_recommendations.md`],
  ['01.3 · Text/Image Clustering, SNA & PCA', 'TF-IDF/CLIP Cosine Clustering, Social Network Communities & 2D PCA Ellipse', `${ML_BLOB}/01_unsupervised_learning_playbook/03_text_image_clustering_and_social_networks.md`],
  ['src/ml_lab/unsupervised.py', 'Pure-Python K-Means, DBSCAN, PCA, Apriori Rules, Anomaly, Cosine Recs & SNA', `${ML_BLOB}/src/ml_lab/unsupervised.py`],
  ['src/ml_lab/supervised.py & evaluation.py', 'Ridge/OLS, LogReg, kNN, Naive Bayes, CART, Bagging, K-Fold CV & ROC-AUC', `${ML_TREE}/src/ml_lab`],
];
document.getElementById('mlModGrid').innerHTML = ML_MODS.map(([m, d, url]) => `<a class="tax-card" href="${url}" target="_blank" rel="noopener"><strong>${m} ↗</strong><div class="tax-meta">${d}</div></a>`).join('');

renderMl5();
renderTaxonomy();
renderRegression();
renderClassifier();
renderEnsemble();
renderUnsup();
renderUnsupApp();
renderRocAndKfold();
