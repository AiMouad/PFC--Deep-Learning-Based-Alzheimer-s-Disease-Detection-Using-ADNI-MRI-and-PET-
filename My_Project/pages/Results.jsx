// pages/Results.jsx — Metrics, confusion matrices, per-class breakdown
function PageResults() {
  const { useState } = React;
  const D = window.PROJECT_DATA;
  const [tab, setTab] = useState('mri');

  const model   = tab === 'mri' ? D.mriModel : D.petModel;
  const results = model.results;
  const classes = ['AD', 'EMCI', 'LMCI', 'CN'];

  const classColors = {
    AD:   '#ef4444',
    EMCI: '#6366f1',
    LMCI: '#a855f7',
    CN:   '#10b981',
  };

  return (
    <div className="page">
      <div className="page-inner wide">

        <p className="section-label fade-up">Evaluation</p>
        <h1 className="section-title fade-up fade-up-1">Results & Metrics</h1>
        <p className="section-sub fade-up fade-up-2">
          All metrics computed on the held-out test split (never seen during training or validation).
          The MRI test set contains 75 samples; PET test set contains 287 samples.
        </p>

        <div className="tabs mt-32">
          <button className={`tab${tab==='mri'?' active':''}`} onClick={() => setTab('mri')}>🧠 MRI Results</button>
          <button className={`tab${tab==='pet'?' active':''}`} onClick={() => setTab('pet')}>🔬 PET Results</button>
        </div>

        {/* ── TOP METRICS ── */}
        <div className="grid-4 mb-40" style={{ gap:14 }}>
          <MetricCard icon="🎯" value={`${(results.testAcc * 100).toFixed(1)}%`}
            label="Test Accuracy" colorClass="val-cyan" delay={0}
            sub={`Val: ${(results.bestValAcc * 100).toFixed(1)}%`} />
          <MetricCard icon="📊" value={results.testMacroF1.toFixed(3)}
            label="Macro F1 Score" colorClass="val-green" delay={80}
            sub="Average across 4 classes" />
          <MetricCard icon="📈" value={results.testAUC ? results.testAUC.toFixed(3) : '—'}
            label="AUC (macro OvR)" colorClass="val-orange" delay={160}
            sub="One-vs-Rest multiclass" />
          <MetricCard icon="🏆" value={`Ep ${results.bestEpoch}`}
            label="Best Checkpoint" colorClass="val-indigo" delay={240}
            sub={`Val Acc = ${(results.bestValAcc * 100).toFixed(1)}%`} />
        </div>

        {/* ── MAIN CONTENT: CM + PER CLASS ── */}
        <div className="grid-2" style={{ gap:24 }}>

          {/* Confusion Matrix */}
          <div className="card">
            <ConfusionMatrix
              matrix={model.confMatrix}
              classes={classes}
              title={`Confusion Matrix — ${tab.toUpperCase()} Test Set`}
            />
            <div className="mt-24">
              <p style={{ fontWeight:700, fontSize:'.9rem', marginBottom:12 }}>Reading the Matrix</p>
              <div style={{ display:'flex', flexDirection:'column', gap:8 }}>
                {[
                  { text:'Each row = True class, each column = Predicted class', icon:'↔️' },
                  { text:'Diagonal values (highlighted in indigo) = correct predictions', icon:'✅' },
                  { text:'Off-diagonal cells = misclassifications (highlighted in red)', icon:'❌' },
                  { text:'Numbers show raw count; percentage shows recall (row-normalised)', icon:'📊' },
                  tab==='mri'
                    ? { text:'LMCI row: all zeros → model never predicted LMCI correctly', icon:'⚠️' }
                    : { text:'EMCI: only 4/59 correct — severe confusion with CN (40 sent to CN)', icon:'⚠️' },
                ].map((item, i) => (
                  <div key={i} style={{ display:'flex', gap:10, fontSize:'.82rem', color:'var(--text-2)' }}>
                    <span style={{ flexShrink:0 }}>{item.icon}</span>
                    <span>{item.text}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Per-class metrics */}
          <div style={{ display:'flex', flexDirection:'column', gap:16 }}>
            <div className="card">
              <p style={{ fontWeight:700, fontSize:'.9rem', marginBottom:16 }}>Per-Class Performance (Test Set)</p>
              <table className="cmp-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>N (test)</th>
                  </tr>
                </thead>
                <tbody>
                  {classes.map(cls => {
                    const m = results.perClass[cls];
                    const f1Color = m.f1 >= 0.5 ? '#10b981' : m.f1 >= 0.2 ? '#f59e0b' : '#ef4444';
                    return (
                      <tr key={cls}>
                        <td>
                          <span style={{ display:'inline-flex', alignItems:'center', gap:6 }}>
                            <span style={{ width:8, height:8, borderRadius:'50%', background:classColors[cls], flexShrink:0 }} />
                            <strong>{cls}</strong>
                          </span>
                        </td>
                        <td style={{ fontFamily:'var(--mono)', fontSize:'.85rem' }}>{m.prec.toFixed(3)}</td>
                        <td style={{ fontFamily:'var(--mono)', fontSize:'.85rem' }}>{m.rec.toFixed(3)}</td>
                        <td>
                          <span style={{ fontFamily:'var(--mono)', fontWeight:700, color:f1Color, fontSize:'.9rem' }}>
                            {m.f1.toFixed(3)}
                          </span>
                        </td>
                        <td style={{ color:'var(--text-3)' }}>{m.n}</td>
                      </tr>
                    );
                  })}
                  <tr style={{ borderTop:'2px solid var(--border)' }}>
                    <td style={{ fontWeight:700 }}>Macro avg</td>
                    <td colSpan={2} />
                    <td style={{ fontFamily:'var(--mono)', fontWeight:800, color:'var(--accent)' }}>
                      {results.testMacroF1.toFixed(3)}
                    </td>
                    <td style={{ color:'var(--text-3)' }}>
                      {classes.reduce((s, c) => s + results.perClass[c].n, 0)}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* F1 bars */}
            <div className="card">
              <p style={{ fontWeight:700, fontSize:'.9rem', marginBottom:16 }}>F1 Score by Class</p>
              <BarChart
                data={classes.map(cls => ({
                  label: cls,
                  value: Math.round(results.perClass[cls].f1 * 1000) / 10
                }))}
                colorMap={{
                  AD:   `linear-gradient(90deg,${classColors.AD},#fca5a5)`,
                  EMCI: `linear-gradient(90deg,${classColors.EMCI},#a5b4fc)`,
                  LMCI: `linear-gradient(90deg,${classColors.LMCI},#d8b4fe)`,
                  CN:   `linear-gradient(90deg,${classColors.CN},#6ee7b7)`,
                }}
              />
              <p style={{ fontSize:'.75rem', color:'var(--text-3)', marginTop:10 }}>Values in % (F1 × 100)</p>
            </div>
          </div>
        </div>

        {/* ── ANALYSIS SECTION ── */}
        <div className="mt-40">
          <p className="section-label">Analysis</p>
          <h2 className="section-title" style={{ fontSize:'1.6rem' }}>What Do These Results Mean?</h2>

          <div className="grid-2 mt-24" style={{ gap:20 }}>
            {tab === 'mri' ? (
              <>
                <div className="alert alert-success">
                  <span className="alert-icon">✅</span>
                  <div className="alert-body">
                    <div className="alert-title">Strengths (MRI)</div>
                    CN class: F1=0.691, Recall=80.6%. The model reliably identifies healthy controls —
                    the most frequent and structurally distinct class. Best val accuracy 79.09% at epoch 249
                    shows learning was genuinely happening with MedicalNet pretraining.
                  </div>
                </div>
                <div className="alert alert-warn">
                  <span className="alert-icon">⚠️</span>
                  <div className="alert-body">
                    <div className="alert-title">Critical Issue: Val→Test Gap</div>
                    79.09% val accuracy dropped to 45.33% on test — a 34% gap. LMCI F1=0.00 (never predicted).
                    The small test set (75 samples, 15/class for MCI) amplifies noise. The model overfit to the
                    validation distribution during checkpoint selection.
                  </div>
                </div>
                <div className="alert alert-info">
                  <span className="alert-icon">🔍</span>
                  <div className="alert-body">
                    <div className="alert-title">EMCI/LMCI Confusion</div>
                    9 of 12 EMCI cases were misclassified as CN. All 15 LMCI cases were misclassified —
                    mostly as CN. This is expected: MCI subtypes have subtle structural differences that
                    require longitudinal tracking rather than single-timepoint classification.
                  </div>
                </div>
                <div className="alert alert-info">
                  <span className="alert-icon">📉</span>
                  <div className="alert-body">
                    <div className="alert-title">AUC = 0.6175 (Moderate)</div>
                    Above random (0.50) but well below clinical use threshold (~0.85+).
                    The model discriminates but lacks confidence for minority classes.
                    ROC curves show AD and CN are most separable; EMCI/LMCI nearly random.
                  </div>
                </div>
              </>
            ) : (
              <>
                <div className="alert alert-success">
                  <span className="alert-icon">✅</span>
                  <div className="alert-body">
                    <div className="alert-title">Stable Val→Test (PET)</div>
                    Validation 43.22% → Test 40.77%: only a 2.4% gap. The PET model generalises
                    much more consistently than MRI, despite lower absolute accuracy.
                    Threshold calibration improved macro-F1 from 0.21 to 0.278.
                  </div>
                </div>
                <div className="alert alert-warn">
                  <span className="alert-icon">⚠️</span>
                  <div className="alert-body">
                    <div className="alert-title">Class Collapse (CN Dominance)</div>
                    Training logs showed the model predicting CN ~97-99% of the time in epochs 1–20.
                    Despite synthetic oversampling and FocalLoss, the 125:59 CN:EMCI imbalance caused
                    strong bias. Threshold calibration partially corrected this.
                  </div>
                </div>
                <div className="alert alert-info">
                  <span className="alert-icon">🔬</span>
                  <div className="alert-body">
                    <div className="alert-title">PET Metabolic Signal Is Noisier</div>
                    FDG-PET measures glucose metabolism — it has lower spatial resolution than MRI and
                    is subject to SUV normalisation variability across scanning sites. Without MedicalNet
                    pretraining, the model must learn anatomical priors from scratch.
                  </div>
                </div>
                <div className="alert alert-info">
                  <span className="alert-icon">📊</span>
                  <div className="alert-body">
                    <div className="alert-title">Better Macro-F1 than MRI</div>
                    PET macro-F1=0.278 vs MRI 0.270 — despite lower accuracy. PET model had
                    some success on all 4 classes (minimum F1=0.107 for EMCI vs MRI's 0.000 for LMCI),
                    indicating more balanced learning due to the synthetic oversampling strategy.
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* ── TRAINING PROGRESS ── */}
        <div className="card mt-40">
          <h2 style={{ fontWeight:800, fontSize:'1.05rem', marginBottom:16 }}>📈 Training Progress Summary</h2>
          {tab === 'mri' ? (
            <div style={{ display:'flex', flexDirection:'column', gap:10 }}>
              {[
                { ep:'Ep 1–30',   phase:'Phase 1 (FC only)',         val:'26–38%', note:'Linear probing — adapting MedicalNet features to 4-class head' },
                { ep:'Ep 31',     phase:'Phase 2 begins + MixUp on', val:'28%',   note:'Temporary dip as deeper layers are unfrozen (expected)' },
                { ep:'Ep 60–100', phase:'Phase 2 ramp-up',           val:'49–62%', note:'Rapid improvement as layer3/4 fine-tune' },
                { ep:'Ep 160',    phase:'Milestone',                  val:'74.6%', note:'First crossing of 70% validation accuracy' },
                { ep:'Ep 183',    phase:'New best',                   val:'77.3%', note:'F1 = 0.774 — model starting to differentiate MCI subtypes' },
                { ep:'Ep 234',    phase:'Near-final',                 val:'79.1%', note:'F1 = 0.791 — best F1 achieved in training' },
                { ep:'Ep 249',    phase:'✅ Best checkpoint',         val:'79.1%', note:'Saved model — early stop at ep294' },
              ].map((row, i) => (
                <div key={i} style={{
                  display:'flex', alignItems:'center', gap:16,
                  padding:'10px 14px', borderRadius:8,
                  background: row.ep.includes('✅') ? 'rgba(99,102,241,.08)' : 'rgba(255,255,255,.02)',
                  border: `1px solid ${row.ep.includes('✅') ? 'rgba(99,102,241,.25)' : 'var(--border)'}`,
                }}>
                  <code style={{ fontFamily:'var(--mono)', fontSize:'.78rem', color:'var(--text-3)', minWidth:80 }}>{row.ep}</code>
                  <span style={{ fontSize:'.82rem', color:'var(--text-2)', flex:1 }}>{row.phase}</span>
                  <span style={{ fontWeight:700, color:'var(--accent)', fontFamily:'var(--mono)', minWidth:50, textAlign:'right' }}>{row.val}</span>
                  <span style={{ fontSize:'.78rem', color:'var(--text-3)', flex:2 }}>{row.note}</span>
                </div>
              ))}
            </div>
          ) : (
            <div style={{ display:'flex', flexDirection:'column', gap:10 }}>
              {[
                { ep:'Ep 1–5',  phase:'Cosine warmup',     val:'39–41%', note:'Heavy CN collapse (97-99% CN predictions) despite FocalLoss' },
                { ep:'Ep 11',   phase:'First improvement', val:'42.8%',  note:'Model starts distributing some predictions to AD' },
                { ep:'Ep 19',   phase:'✅ Best checkpoint', val:'43.2%',  note:'F1=0.243 — best validation performance achieved' },
                { ep:'Ep 20–40',phase:'Plateau',           val:'40–41%', note:'Loss decreases but accuracy stagnates — CN still dominates' },
                { ep:'Test',    phase:'TTA + calibration', val:'40.8%',  note:'Threshold calibration improves macro-F1 from 0.210 → 0.278' },
              ].map((row, i) => (
                <div key={i} style={{
                  display:'flex', alignItems:'center', gap:16,
                  padding:'10px 14px', borderRadius:8,
                  background: row.ep.includes('✅') ? 'rgba(245,158,11,.06)' : 'rgba(255,255,255,.02)',
                  border: `1px solid ${row.ep.includes('✅') ? 'rgba(245,158,11,.25)' : 'var(--border)'}`,
                }}>
                  <code style={{ fontFamily:'var(--mono)', fontSize:'.78rem', color:'var(--text-3)', minWidth:80 }}>{row.ep}</code>
                  <span style={{ fontSize:'.82rem', color:'var(--text-2)', flex:1 }}>{row.phase}</span>
                  <span style={{ fontWeight:700, color:'var(--orange)', fontFamily:'var(--mono)', minWidth:50, textAlign:'right' }}>{row.val}</span>
                  <span style={{ fontSize:'.78rem', color:'var(--text-3)', flex:2 }}>{row.note}</span>
                </div>
              ))}
            </div>
          )}
        </div>

      </div>
    </div>
  );
}
