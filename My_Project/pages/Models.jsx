// pages/Models.jsx — Architecture & training strategy deep-dive
function PageModels() {
  const { useState } = React;
  const D = window.PROJECT_DATA;
  const [tab, setTab] = useState('mri');
  const [mriSub, setMriSub] = useState('comparison');
  const model = tab === 'mri' ? D.mriModel : D.petModel;

  // ── MRI 3-model data ──────────────────────────────────────
  const mriModels = [
    {
      name: 'ResNet10 (Baseline)',
      params: '~14.4 M', depth: 10, block: 'BasicBlock3D',
      medicalnet: '~80/90 layers', valAcc: '~58%', testAcc: '~44%',
      f1: '~0.250', auc: '~0.580', trainTime: '~45 s/ep',
      overfit: '🟡 Medium', underfit: '🟠 Moderate',
      recommend: '❌', recommendLabel: 'Baseline only',
      color: 'var(--text-2)', bg: 'rgba(255,255,255,.04)', bdr: 'rgba(255,255,255,.10)',
      arch: [
        'Stem: Conv3d(1→64, 7×7×7, s=2) + BN + ReLU + MaxPool3d',
        'Layer 1: 1 × BasicBlock3D(64→64)',
        'Layer 2: 1 × BasicBlock3D(64→128, s=2)',
        'Layer 3: 1 × BasicBlock3D(128→256, s=2)',
        'Layer 4: 1 × BasicBlock3D(256→512, s=2)',
        'Head: AdaptiveAvgPool3d → Dropout(0.5) → FC(512→4)',
      ],
      note: 'Most lightweight. Only 1 block/stage — limited receptive field for subtle hippocampal atrophy. Least transfer from MedicalNet.'
    },
    {
      name: 'ResNet34 (Acc-Focused)',
      params: '63.5 M', depth: 34, block: 'BasicBlock3D',
      medicalnet: '192/218 layers ✅', valAcc: '79.1%', testAcc: '45.3%',
      f1: '0.270', auc: '0.618', trainTime: '~90 s/ep',
      overfit: '🔴 High', underfit: '🟢 Low',
      recommend: '🏆', recommendLabel: 'Best Val Acc',
      color: 'var(--green)', bg: 'rgba(16,185,129,.05)', bdr: 'rgba(16,185,129,.22)',
      arch: [
        'Stem: Conv3d(1→64, 7×7×7, s=2) + BN + ReLU + MaxPool3d',
        'Layer 1: 3 × BasicBlock3D(64→64)',
        'Layer 2: 4 × BasicBlock3D(64→128, s=2)',
        'Layer 3: 6 × BasicBlock3D(128→256, s=2)',
        'Layer 4: 3 × BasicBlock3D(256→512, s=2)',
        'Head: AdaptiveAvgPool3d → Dropout(0.5) → FC(512→4)',
      ],
      note: 'Trained for 294 epochs with Standard Cross Entropy + MixUp. Achieves highest validation accuracy (79.1%) but suffers from a significant val→test gap.'
    },
    {
      name: 'ResNet34 (AUC-Focused)',
      params: '63.5 M', depth: 34, block: 'BasicBlock3D',
      medicalnet: '192/218 layers ✅', valAcc: '68.4%', testAcc: '49.3%',
      f1: '0.322', auc: '0.666', trainTime: '~90 s/ep',
      overfit: '🟡 Medium', underfit: '🟢 Low',
      recommend: '⚖️', recommendLabel: 'Best Balance',
      color: 'var(--accent)', bg: 'rgba(34,211,238,.05)', bdr: 'rgba(34,211,238,.22)',
      arch: [
        'Stem: Conv3d(1→64, 7×7×7, s=2) + BN + ReLU + MaxPool3d',
        'Layer 1: 3 × BasicBlock3D(64→64)',
        'Layer 2: 4 × BasicBlock3D(64→128, s=2)',
        'Layer 3: 6 × BasicBlock3D(128→256, s=2)',
        'Layer 4: 3 × BasicBlock3D(256→512, s=2)',
        'Head: AdaptiveAvgPool3d → Dropout(0.5) → FC(512→4)',
      ],
      note: 'Trained with 70% CE + 30% Focal Loss. Stops early (ep 88). Sacrifices val accuracy (68.4%) to achieve better generalisation and AUC.'
    },
    {
      name: 'ResNet50',
      params: '~156 M', depth: 50, block: 'Bottleneck3D + SplitAttn',
      medicalnet: 'Partial ⚠️', valAcc: '53.5%', testAcc: '50.7%',
      f1: '0.446', auc: '~0.650', trainTime: '~140 s/ep',
      overfit: '🟡 Medium', underfit: '🟢 Low',
      recommend: '✅', recommendLabel: 'Best Test F1',
      color: 'var(--primary2)', bg: 'rgba(99,102,241,.06)', bdr: 'rgba(99,102,241,.22)',
      arch: [
        'Stem: Conv3d(1→64, 7×7×7, s=2) + BN + ReLU + MaxPool3d',
        'Layer 1: 3 × Bottleneck3D(64→256, s=1)',
        'Layer 2: 4 × Bottleneck3D(256→512, s=2)',
        'Layer 3: 6 × Bottleneck3D(512→1024, s=2)',
        'Layer 4: 3 × Bottleneck3D(1024→2048, s=2)',
        'Head: AdaptiveAvgPool3d → Dropout(0.5) → FC(2048→4)',
      ],
      note: 'ResNeSt variant with split-attention: multi-branch feature aggregation per block. Better robustness on unseen distribution (Test F1 0.446).'
    },
  ];

  const cmpRows = [
    { label: 'Loss Function',      vals: ['Cross Entropy', 'Cross Entropy', '70% CE + 30% Focal', 'Cross Entropy'] },
    { label: 'Parameters',         vals: ['~14.4 M', '63.5 M', '63.5 M', '~156 M'] },
    { label: 'MedicalNet loaded',  vals: ['~80/90', '192/218 ✅', '192/218 ✅', 'Partial ⚠️'] },
    { label: 'Val Accuracy',       vals: ['~58%', '79.1% 🏆', '68.4%', '53.5%'], hi: [false, true, false, false] },
    { label: 'Test Accuracy',      vals: ['~44%', '45.3%', '49.3%', '50.7% 🏆'], hi: [false, false, false, true] },
    { label: 'Test Macro F1',      vals: ['~0.250', '0.270', '0.322', '0.446 🏆'], hi: [false, false, false, true] },
    { label: 'Test AUC',           vals: ['~0.580', '0.618', '0.666 🏆', '~0.650'], hi: [false, false, true, false] },
    { label: 'Training Epochs',    vals: ['-', '294 epochs', '88 epochs (early)', '-'] },
  ];

  return (
    <div className="page">
      <div className="page-inner">

        <p className="section-label fade-up">Architecture</p>
        <h1 className="section-title fade-up fade-up-1">Model Design</h1>
        <p className="section-sub fade-up fade-up-2">
          Three 3D ResNet variants were compared for MRI classification. The PET model uses
          a custom ResNet with Squeeze-and-Excitation blocks trained from scratch.
        </p>

        {/* ── MAIN TABS ── */}
        <div className="tabs mt-32">
          <button className={`tab${tab==='mri'?' active':''}`} onClick={() => { setTab('mri'); setMriSub('comparison'); }}>🧠 MRI — Model Comparison</button>
          <button className={`tab${tab==='pet'?' active':''}`} onClick={() => setTab('pet')}>🔬 PET — ResNet3D v6</button>
        </div>

        {/* ══════════════ MRI TAB ══════════════ */}
        {tab === 'mri' && (
          <div>
            {/* MRI sub-tabs */}
            <div className="tabs mb-24" style={{ gap:4 }}>
              {[
                { id:'comparison', label:'⚖️ Comparison Table' },
                { id:'arch',       label:'🏗️ Architectures' },
                { id:'training',   label:'⚡ Training Strategy' },
                { id:'analysis',   label:'🔍 Analysis' },
              ].map(t => (
                <button key={t.id} className={`tab${mriSub===t.id?' active':''}`}
                  style={{ fontSize:'.8rem', padding:'6px 12px' }}
                  onClick={() => setMriSub(t.id)}>{t.label}</button>
              ))}
            </div>

            {/* ── COMPARISON TABLE ── */}
            {mriSub === 'comparison' && (
              <div>
                {/* Quick metric cards */}
                <div className="grid-2 mb-24" style={{ gap:14 }}>
                  {mriModels.map((m, i) => (
                    <div key={i} style={{ background:m.bg, border:`1px solid ${m.bdr}`, borderRadius:'var(--radius)', padding:20 }}>
                      <div style={{ display:'flex', justifyContent:'space-between', alignItems:'center', marginBottom:14 }}>
                        <span style={{ fontWeight:800, fontSize:'1.1rem', color:m.color }}>{m.name}</span>
                        <span style={{ fontSize:'.72rem', fontWeight:700, color:m.color,
                          background:`${m.color === 'var(--text-2)' ? 'rgba(255,255,255,.06)' : m.bg}`,
                          border:`1px solid ${m.bdr}`, padding:'2px 8px', borderRadius:99 }}>
                          {m.recommend} {m.recommendLabel}
                        </span>
                      </div>
                      <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:8 }}>
                        {[
                          { l:'Val Acc',  v:m.valAcc },
                          { l:'Test Acc', v:m.testAcc },
                          { l:'Test F1',  v:m.f1 },
                          { l:'Test AUC', v:m.auc },
                        ].map((s, j) => (
                          <div key={j} style={{ background:'rgba(0,0,0,.2)', borderRadius:8, padding:'8px 10px' }}>
                            <div style={{ fontSize:'.68rem', color:'var(--text-3)', marginBottom:3 }}>{s.l}</div>
                            <div style={{ fontWeight:700, fontSize:'.95rem', color:m.color }}>{s.v}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>

                {/* Full comparison table */}
                <div className="card">
                  <h3 style={{ fontWeight:700, marginBottom:16 }}>📊 Full Comparison — Architecture & Training Configurations</h3>
                  <div style={{ overflowX:'auto' }}>
                    <table className="cmp-table">
                      <thead>
                        <tr>
                          <th>Criterion</th>
                          {mriModels.map(m => (
                            <th key={m.name} style={{ color:m.color }}>{m.name}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cmpRows.map((row, i) => (
                          <tr key={i}>
                            <td style={{ fontWeight:600, color:'var(--text-3)', fontSize:'.82rem' }}>{row.label}</td>
                            {row.vals.map((v, j) => (
                              <td key={j} style={{ fontSize:'.85rem',
                                color: row.hi && row.hi[j] ? mriModels[j].color : 'var(--text-2)',
                                fontWeight: row.hi && row.hi[j] ? 700 : 400 }}>
                                {v}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p style={{ fontSize:'.75rem', color:'var(--text-3)', marginTop:12 }}>
                    ResNet10 metrics estimated from MedicalNet literature. ResNet34 & ResNet50 from recorded Kaggle runs.
                  </p>
                </div>

                {/* Key insight banner */}
                <div className="alert alert-info mt-20">
                  <span className="alert-icon">💡</span>
                  <div className="alert-body">
                    <div className="alert-title">Key Insight: Goal-Oriented Model Selection</div>
                    ResNet50 achieves the best test Macro F1 (0.446) despite poor validation stability. 
                    However, ResNet34 is the most versatile architecture: depending on the loss function and stopping epoch, 
                    it can be tuned for <strong>Maximum Validation Accuracy (79.1%)</strong> or a <strong>Better Generalisation Balance (AUC 0.666)</strong>.
                  </div>
                </div>
              </div>
            )}

            {/* ── ARCHITECTURES ── */}
            {mriSub === 'arch' && (
              <div style={{ display:'flex', flexDirection:'column', gap:20 }}>
                {mriModels.map((m, i) => (
                  <div key={i} className="card" style={{ borderColor:m.bdr, background:m.bg }}>
                    <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:16 }}>
                      <span style={{ fontWeight:800, fontSize:'1.15rem', color:m.color }}>{m.name}</span>
                      <span style={{ fontSize:'.78rem', color:'var(--text-3)' }}>{m.params} · {m.depth} layers · {m.block}</span>
                      <span style={{ marginLeft:'auto', fontSize:'.75rem', color:m.color,
                        background:`${m.bdr}33`, border:`1px solid ${m.bdr}`,
                        padding:'3px 10px', borderRadius:99 }}>MedicalNet: {m.medicalnet}</span>
                    </div>
                    <div style={{ display:'flex', flexDirection:'column', gap:6, marginBottom:14 }}>
                      {m.arch.map((line, j) => (
                        <div key={j} style={{ fontFamily:'var(--mono)', fontSize:'.8rem', color:'var(--text-2)',
                          background:'rgba(0,0,0,.25)', padding:'8px 14px', borderRadius:6 }}>
                          {line}
                        </div>
                      ))}
                    </div>
                    <div style={{ fontSize:'.83rem', color:'var(--text-2)', padding:'10px 14px',
                      borderLeft:`3px solid ${m.color}`, background:'rgba(0,0,0,.15)', borderRadius:'0 6px 6px 0' }}>
                      {m.note}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* ── TRAINING STRATEGY ── */}
            {mriSub === 'training' && (
              <div>
                <div className="card mb-20">
                  <h3 style={{ fontWeight:700, marginBottom:16 }}>⚡ Two-Phase Training (ResNet34 — Primary Model)</h3>
                  <div className="grid-3" style={{ gap:14 }}>
                    {[
                      { label:'Phase 1 (Ep 1–30)', color:'var(--primary2)', bg:'rgba(99,102,241,.06)', bdr:'rgba(99,102,241,.2)',
                        items:['Only FC head trained (2,052 params)','All pretrained layers frozen','BN in eval mode · LR = 3e-4','Preserves MedicalNet features'] },
                      { label:'Phase 2 (Ep 31+)', color:'var(--accent)', bg:'rgba(34,211,238,.05)', bdr:'rgba(34,211,238,.2)',
                        items:['Layer3 + Layer4 + FC unfrozen','Layer3: LR × 0.05 = 1.5e-5','Layer4: LR × 0.20 = 6e-5','FC: LR × 0.50 · MixUp ON'] },
                      { label:'Inference (TTA)', color:'var(--green)', bg:'rgba(16,185,129,.05)', bdr:'rgba(16,185,129,.2)',
                        items:['Original + left-right flip averaged','logits = (f(x) + f(flip(x))) / 2','Reduces variance on edge cases','Test set evaluation only'] },
                    ].map((p, i) => (
                      <div key={i} style={{ background:p.bg, border:`1px solid ${p.bdr}`, borderRadius:10, padding:16 }}>
                        <div style={{ fontWeight:700, color:p.color, marginBottom:10 }}>{p.label}</div>
                        {p.items.map((item, j) => (
                          <div key={j} className="step-bullet" style={{ marginBottom:5 }}>
                            <span className="bullet-dot" style={{ color:p.color }}>▸</span>
                            <span style={{ fontSize:'.82rem', color:'var(--text-2)' }}>{item}</span>
                          </div>
                        ))}
                      </div>
                    ))}
                  </div>
                </div>

                <div className="card">
                  <h3 style={{ fontWeight:700, marginBottom:16 }}>🔧 Hyperparameters (ResNet34)</h3>
                  <table className="cmp-table">
                    <thead><tr><th>Parameter</th><th>Value</th><th>Rationale</th></tr></thead>
                    <tbody>
                      {[
                        { p:'Optimizer',       v:'Adam',                    w:'Stable adaptive LR for pretrained backbone fine-tuning' },
                        { p:'Learning Rate',   v:'3e-4 → differential',    w:'Phase 1 base LR; Phase 2 uses per-layer factors (5%, 20%, 50%)' },
                        { p:'Weight Decay',    v:'2e-4',                    w:'L2 regularisation — prevents overfitting on 63M params' },
                        { p:'Scheduler',       v:'CosineAnnealingLR T=300', w:'Smooth decay avoids local minima; oscillation helps escaping plateaus' },
                        { p:'Batch / Accum',   v:'6 × 2 GPUs × accum 4 = 24', w:'GPU VRAM constraint vs. stable gradient estimate' },
                        { p:'Early Stop',      v:'Patience = 60',           w:'Generous — needed for cosine schedule oscillation' },
                        { p:'Loss',            v:'70% CE + 30% Focal',      w:'Stable CE + hard-sample focus from Focal (γ=2, ls=0.05)' },
                        { p:'MixUp α',         v:'0.4, from ep 31',         w:'Smooth decision boundary; enabled only after backbone unfreezing' },
                      ].map((r, i) => (
                        <tr key={i}>
                          <td style={{ fontWeight:600, fontFamily:'var(--mono)', fontSize:'.82rem', color:'var(--text-2)' }}>{r.p}</td>
                          <td><code style={{ fontFamily:'var(--mono)', color:'var(--accent)', fontSize:'.82rem' }}>{r.v}</code></td>
                          <td style={{ fontSize:'.8rem', color:'var(--text-3)' }}>{r.w}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* ── ANALYSIS ── */}
            {mriSub === 'analysis' && (
              <div>
                {/* Data regime banner */}
                <div className="alert alert-warn mb-24">
                  <span className="alert-icon">⚠️</span>
                  <div className="alert-body">
                    <div className="alert-title">Low-Data Regime: 730 training samples</div>
                    All three models operate in a severely data-limited regime.
                    ResNet50's 156M parameters give a ratio of ~213,000 params/sample —
                    far beyond what dropout and MixUp alone can regularise effectively.
                  </div>
                </div>

                <div className="grid-2 mb-20" style={{ gap:20 }}>
                  {[
                    {
                      title:'Why ResNet34 (Acc-Focused) wins on Validation',
                      color:'var(--green)', bg:'rgba(16,185,129,.05)', bdr:'rgba(16,185,129,.2)',
                      points:[
                        '192/218 MedicalNet layers transfer cleanly → rich anatomical priors from 23 medical datasets',
                        'Standard Cross Entropy allows the model to aggressively fit the validation distribution',
                        'Cosine LR over 294 epochs allows thorough fine-tuning of deeper layers',
                        'Achieves 79.1% Val Acc but suffers from a 34% drop on the unseen test set',
                      ]
                    },
                    {
                      title:'Why ResNet34 (AUC-Focused) is more balanced',
                      color:'var(--accent)', bg:'rgba(34,211,238,.05)', bdr:'rgba(34,211,238,.2)',
                      points:[
                        'Using 70% CE + 30% Focal Loss focuses gradients on hard-to-classify samples (like EMCI/LMCI)',
                        'Early stopping at epoch 88 prevents the model from memorising the validation set',
                        'Test AUC improves to 0.666 (vs 0.618) and Test F1 improves to 0.322 (vs 0.270)',
                        'Shows that objective function choice is as important as architecture in small datasets',
                      ]
                    },
                    {
                      title:'Why ResNet50 wins on Test F1',
                      color:'var(--primary2)', bg:'rgba(99,102,241,.06)', bdr:'rgba(99,102,241,.2)',
                      points:[
                        'ResNet34 checkpoint selected over 294 epochs → overfit to validation distribution',
                        'Bottleneck3D compresses features → stronger inductive pressure for discriminative patterns',
                        'Split-attention aggregates multi-scale features within each block → better generalisation',
                        'Better robustness on unseen distribution — but unstable validation due to limited-data regime',
                      ]
                    },
                    {
                      title:'Why ResNet10 underperforms',
                      color:'var(--orange)', bg:'rgba(245,158,11,.05)', bdr:'rgba(245,158,11,.2)',
                      points:[
                        'Only 1 BasicBlock per stage → limited receptive field at 128³ resolution',
                        'Cannot model distributed multi-scale atrophy patterns (hippocampus + cortex)',
                        'Fewer transferable layers from MedicalNet (~80/90) → less pretraining benefit',
                        'Useful as a fast baseline but insufficient for 4-class MCI differentiation',
                      ]
                    },
                    {
                      title:'EMCI/LMCI Confusion — All Models',
                      color:'var(--red)', bg:'rgba(239,68,68,.05)', bdr:'rgba(239,68,68,.2)',
                      points:[
                        'LMCI F1=0.00 on ResNet34 test — all 15 LMCI predicted as CN',
                        'EMCI: 9/12 → CN; 1/12 correct across all models',
                        'Medical reason: MCI subtypes differ in longitudinal trajectory, not single-timepoint anatomy',
                        'This is a dataset limitation, not a model failure — not solvable with deeper architectures alone',
                      ]
                    },
                  ].map((item, i) => (
                    <div key={i} style={{ background:item.bg, border:`1px solid ${item.bdr}`, borderRadius:'var(--radius)', padding:20 }}>
                      <div style={{ fontWeight:800, color:item.color, marginBottom:12 }}>{item.title}</div>
                      {item.points.map((p, j) => (
                        <div key={j} className="step-bullet" style={{ marginBottom:7 }}>
                          <span className="bullet-dot" style={{ color:item.color }}>▸</span>
                          <span style={{ fontSize:'.83rem', color:'var(--text-2)' }}>{p}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>

                {/* Conclusion */}
                <div className="card" style={{ borderColor:'rgba(99,102,241,.3)', background:'rgba(99,102,241,.04)' }}>
                  <h3 style={{ fontWeight:800, marginBottom:12 }}>✅ Conclusion — Best Model for Each Goal</h3>
                  <table className="cmp-table">
                    <thead><tr><th>Goal</th><th>Best Choice</th><th>Reason</th></tr></thead>
                    <tbody>
                      {[
                        { g:'Best Val Accuracy',      m:'ResNet34 (Acc)', r:'Standard CE loss · 79.1% val accuracy', cls:'pill-green' },
                        { g:'Best Val AUC Balance',   m:'ResNet34 (AUC)', r:'Focal Loss · 68.4% Val Acc · 0.666 Test AUC', cls:'pill-accent' },
                        { g:'Best Test Macro F1',     m:'ResNet50', r:'More robust on unseen data · F1 = 0.446', cls:'pill-primary' },
                        { g:'Fast Prototyping',       m:'ResNet10', r:'Smallest model · ~45s/epoch on T4 GPU', cls:'pill-orange' },
                      ].map((r, i) => (
                        <tr key={i}>
                          <td style={{ color:'var(--text-2)', fontSize:'.83rem' }}>{r.g}</td>
                          <td><span className={`pill ${r.cls}`}>{r.m}</span></td>
                          <td style={{ fontSize:'.8rem', color:'var(--text-3)' }}>{r.r}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="alert alert-info mt-16" style={{ marginBottom:0 }}>
                    <span className="alert-icon">💬</span>
                    <div className="alert-body">
                      <div className="alert-title">For your PFC defense</div>
                      Present <strong>ResNet34</strong> as your core architecture, highlighting how you successfully steered its behaviour:
                      use the Acc-focused run to show you can fit the data well, and the AUC-focused run to show you addressed class imbalance with Focal Loss.
                      Use <strong>ResNet50</strong> to conclude that while depth adds robustness (Test F1 0.446), it requires much more data to stabilise.
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ══════════════ PET TAB ══════════════ */}
        {tab === 'pet' && (
          <div>
            <div className="grid-4 mb-32" style={{ gap:14 }}>
              <MetricCard icon="🔬" value="ResNet3D v6" label="Architecture" colorClass="val-indigo" delay={0} />
              <MetricCard icon="⚙️" value={D.petModel.params} label="Parameters" colorClass="val-cyan" delay={80} />
              <MetricCard icon="📐" value={D.petModel.inputShape.replace('[B, 1, ','').replace(']','')}
                label="Input Shape" colorClass="val-green" delay={160} />
              <MetricCard icon="🎓" value="From Scratch" label="Pretraining" colorClass="val-purple" delay={240} />
            </div>

            <div className="card mb-24">
              <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:20 }}>
                <span style={{ fontSize:'1.6rem' }}>🔬</span>
                <div>
                  <h2 style={{ fontWeight:800, fontSize:'1.15rem' }}>{D.petModel.name}</h2>
                  <p style={{ fontSize:'.82rem', color:'var(--text-3)', marginTop:2 }}>
                    Input: {D.petModel.inputShape} · {D.petModel.params} parameters
                  </p>
                </div>
              </div>
              <div style={{ display:'flex', flexDirection:'column', gap:8 }}>
                {D.petModel.architecture.map((layer, i) => (
                  <div key={i} style={{ display:'flex', alignItems:'flex-start', gap:14,
                    background:'rgba(255,255,255,.03)', borderRadius:8, padding:'12px 16px', border:'1px solid var(--border)' }}>
                    <div style={{ minWidth:80, fontWeight:700, fontSize:'.78rem', color:'var(--primary2)', fontFamily:'var(--mono)' }}>{layer.layer}</div>
                    <div style={{ fontSize:'.85rem', color:'var(--text-2)', fontFamily:'var(--mono)' }}>{layer.desc}</div>
                  </div>
                ))}
              </div>
              <div className="alert alert-info mt-16">
                <span className="alert-icon">💡</span>
                <div className="alert-body">
                  <div className="alert-title">SE Block (Squeeze-and-Excitation)</div>
                  Channel attention: Global avg pool → FC(C/8) → ReLU → FC(C) → Sigmoid → scale channels.
                  Reduction ratio r=8. Allows the model to focus on diagnostically relevant metabolic feature maps.
                </div>
              </div>
            </div>

            <div className="card mb-24">
              <h2 style={{ fontWeight:800, fontSize:'1.1rem', marginBottom:20 }}>⚡ Training Strategy</h2>
              <div className="grid-3" style={{ gap:14 }}>
                {[
                  { label:'Data Strategy', color:'var(--orange)', bg:'rgba(245,158,11,.05)', bdr:'rgba(245,158,11,.2)',
                    items:['Real: 1,222 + Synthetic: 3,720','×5 copies via StrongAugmentPET3D','WeightedRandomSampler','Balanced class weights (sklearn)'] },
                  { label:'Cosine Warmup LR', color:'var(--primary2)', bg:'rgba(99,102,241,.06)', bdr:'rgba(99,102,241,.2)',
                    items:['5 warmup epochs (0 → 1e-4)','Then cosine decay over 35 epochs','Avoids large gradients at init','AdamW + weight decay 1e-3'] },
                  { label:'Threshold Calibration', color:'var(--accent)', bg:'rgba(34,211,238,.05)', bdr:'rgba(34,211,238,.2)',
                    items:['Grid [0.15–0.50] per class','pred = argmax(prob/threshold)','Optimised for macro-F1','Saved to thresholds.npy'] },
                ].map((p, i) => (
                  <div key={i} style={{ background:p.bg, border:`1px solid ${p.bdr}`, borderRadius:10, padding:16 }}>
                    <div style={{ fontWeight:700, color:p.color, marginBottom:10 }}>{p.label}</div>
                    {p.items.map((item, j) => (
                      <div key={j} className="step-bullet" style={{ marginBottom:5 }}>
                        <span className="bullet-dot" style={{ color:p.color }}>▸</span>
                        <span style={{ fontSize:'.82rem', color:'var(--text-2)' }}>{item}</span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>

            <div className="card">
              <h2 style={{ fontWeight:800, fontSize:'1.1rem', marginBottom:16 }}>📉 Loss: {D.petModel.loss.name}</h2>
              <div className="grid-2" style={{ gap:20 }}>
                <div className="code-block">
                  <span className="code-comment"># FocalLoss with sklearn balanced weights</span>{'\n'}
                  w = [<span className="code-num">0.891</span>, <span className="code-num">0.691</span>, <span className="code-num">0.958</span>, <span className="code-num">2.585</span>]{'\n'}
                  <span className="code-comment"># AD, EMCI, LMCI, CN</span>{'\n'}{'\n'}
                  FL(logits, y, γ=<span className="code-num">2</span>, w=w, ls=<span className="code-num">0.05</span>){'\n'}{'\n'}
                  <span className="code-comment"># CN gets weight 2.585 — despite being majority</span>{'\n'}
                  <span className="code-comment"># because model collapses to CN without penalty</span>
                </div>
                <div style={{ display:'flex', flexDirection:'column', gap:10 }}>
                  {[
                    { name:'Focal Loss (γ=2)', role:'Down-weights easy CN predictions. Forces focus on hard AD/EMCI/LMCI.' },
                    { name:'Class weights [0.891–2.585]', role:'CN gets 2.585× penalty to counteract class-collapse bias.' },
                    { name:'Label Smoothing (0.05)', role:'Prevents overconfident softmax. Distributes 5% prob mass uniformly.' },
                  ].map((item, i) => (
                    <div key={i} style={{ background:'rgba(255,255,255,.03)', borderRadius:8, padding:'12px 14px' }}>
                      <div style={{ fontWeight:700, fontSize:'.85rem', color:'var(--orange)', marginBottom:4 }}>{item.name}</div>
                      <div style={{ fontSize:'.8rem', color:'var(--text-2)' }}>{item.role}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  );
}


         <ArchitectureBlock model={model} tab={tab} />

        {/* ── ARCHITECTURE LAYERS ── */}
        <div className="card mb-24">
          <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:20 }}>
            <span style={{ fontSize:'1.6rem' }}>{tab==='mri'?'🧠':'🔬'}</span>
            <div>
              <h2 style={{ fontWeight:800, fontSize:'1.15rem' }}>{model.name}</h2>
              <p style={{ fontSize:'.82rem', color:'var(--text-3)', marginTop:2 }}>
                Input: {model.inputShape} · {model.params} parameters
              </p>
            </div>
          </div>
          <div style={{ display:'flex', flexDirection:'column', gap:8 }}>
            {model.architecture.map((layer, i) => (
              <div key={i} style={{
                display:'flex', alignItems:'flex-start', gap:14,
                background:'rgba(255,255,255,.03)', borderRadius:8,
                padding:'12px 16px', border:'1px solid var(--border)'
              }}>
                <div style={{
                  minWidth:80, fontWeight:700, fontSize:'.78rem',
                  color:'var(--primary2)', fontFamily:'var(--mono)'
                }}>{layer.layer}</div>
                <div style={{ fontSize:'.85rem', color:'var(--text-2)', fontFamily:'var(--mono)' }}>
                  {layer.desc}
                </div>
              </div>
            ))}
          </div>
          {tab === 'pet' && (
            <div className="alert alert-info mt-16">
              <span className="alert-icon">💡</span>
              <div className="alert-body">
                <div className="alert-title">SE Block (Squeeze-and-Excitation)</div>
                Channel attention mechanism: Global avg pool → FC(C/8) → ReLU → FC(C) → Sigmoid → scale channels.
                Reduction ratio r=8. Allows the model to focus on diagnostically relevant channels.
              </div>
            </div>
          )}
        </div>

        {/* ── TRAINING STRATEGY ── */}
        <div className="card mb-24">
          <h2 style={{ fontWeight:800, fontSize:'1.1rem', marginBottom:20 }}>
            ⚡ Training Strategy
          </h2>
          <div className="grid-3" style={{ gap:14 }}>
            {tab === 'mri' ? (
              <>
                <div style={{ background:'rgba(99,102,241,.06)', border:'1px solid rgba(99,102,241,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--primary2)', marginBottom:8 }}>Phase 1 (Ep 1–30)</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    Only FC head trained (2,052 params). All pretrained layers frozen.
                    BN layers kept in eval mode. LR = 3e-4.<br /><br />
                    <strong>Why:</strong> Prevents destroying MedicalNet features before the head has learned to map them.
                  </div>
                </div>
                <div style={{ background:'rgba(34,211,238,.05)', border:'1px solid rgba(34,211,238,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--accent)', marginBottom:8 }}>Phase 2 (Ep 31+)</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    Layer3 + Layer4 + FC unfrozen. Differential LR:<br />
                    · Layer3: LR × 0.05 = 1.5e-5<br />
                    · Layer4: LR × 0.20 = 6e-5<br />
                    · FC: LR × 0.50 = 1.5e-4<br /><br />
                    MixUp enabled. BN momentum = 0.05 for frozen layers.
                  </div>
                </div>
                <div style={{ background:'rgba(16,185,129,.05)', border:'1px solid rgba(16,185,129,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--green)', marginBottom:8 }}>Inference (TTA)</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    Test-Time Augmentation: original volume + left-right flip averaged:<br />
                    logits = (model(vol) + model(flip(vol))) / 2<br /><br />
                    Reduces variance on ambiguous cases. Used at test evaluation only.
                  </div>
                </div>
              </>
            ) : (
              <>
                <div style={{ background:'rgba(245,158,11,.05)', border:'1px solid rgba(245,158,11,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--orange)', marginBottom:8 }}>Data Strategy</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    Real: 1,222 samples + Synthetic: 3,720 (×5 per minority).<br />
                    StrongAugmentPET3D: rotation ±20°, gamma U(0.7,1.4), zoom ±10%.<br /><br />
                    WeightedRandomSampler + sklearn balanced class weights.
                  </div>
                </div>
                <div style={{ background:'rgba(99,102,241,.06)', border:'1px solid rgba(99,102,241,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--primary2)', marginBottom:8 }}>Cosine Warmup LR</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    5 warmup epochs: LR scales linearly from 0 → 1e-4.<br />
                    Then cosine decay: LR(t) = 0.5·(1+cos(π·t/T_max)).<br /><br />
                    Prevents large gradient updates at the start of training on a freshly initialized model.
                  </div>
                </div>
                <div style={{ background:'rgba(34,211,238,.05)', border:'1px solid rgba(34,211,238,.2)', borderRadius:10, padding:16 }}>
                  <div style={{ fontWeight:700, color:'var(--accent)', marginBottom:8 }}>Threshold Calibration</div>
                  <div style={{ fontSize:'.83rem', color:'var(--text-2)', lineHeight:1.65 }}>
                    Grid search over thresholds [0.15–0.50] for each class independently:<br />
                    pred = argmax(prob / threshold)<br /><br />
                    Optimised for macro-F1 on validation set. Best thresholds saved to thresholds.npy.
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* ── LOSS FUNCTION ── */}
        <div className="card mb-24">
          <h2 style={{ fontWeight:800, fontSize:'1.1rem', marginBottom:16 }}>
            📉 Loss Function: {model.loss.name}
          </h2>
          <div className="grid-2" style={{ gap:20 }}>
            <div>
              {tab === 'mri' ? (
                <>
                  <div className="code-block">
                    <span className="code-comment"># Hybrid Loss (used at test evaluation)</span>{'\n'}
                    L = <span className="code-num">0.7</span> * CE(logits, y, ls=<span className="code-num">0.05</span>){'\n'}
                    {'  '}+ <span className="code-num">0.3</span> * FL(logits, y, γ=<span className="code-num">2</span>){'\n'}{'\n'}
                    <span className="code-comment"># Focal Loss</span>{'\n'}
                    FL = ((1 - p_t)^γ * CE).mean(){'\n'}{'\n'}
                    <span className="code-comment"># MixUp (soft-label hybrid)</span>{'\n'}
                    L_mix = <span className="code-num">0.7</span>*soft_CE + <span className="code-num">0.3</span>*soft_FL
                  </div>
                </>
              ) : (
                <>
                  <div className="code-block">
                    <span className="code-comment"># FocalLoss with sklearn balanced weights</span>{'\n'}
                    w = [<span className="code-num">0.891</span>, <span className="code-num">0.691</span>, <span className="code-num">0.958</span>, <span className="code-num">2.585</span>]{'\n'}
                    <span className="code-comment"># AD, EMCI, LMCI, CN</span>{'\n'}{'\n'}
                    FL(logits, y, γ=<span className="code-num">2</span>, w=w, ls=<span className="code-num">0.05</span>){'\n'}{'\n'}
                    <span className="code-comment"># CN gets weight 2.585 — despite being majority</span>{'\n'}
                    <span className="code-comment"># because model collapses to CN without penalty</span>
                  </div>
                </>
              )}
            </div>
            <div style={{ display:'flex', flexDirection:'column', gap:10 }}>
              {[
                { name:'Focal Loss (γ=2)', role:'Penalises easy, well-classified samples (CN). Forces model to focus on hard AD/EMCI/LMCI samples.' },
                { name:'Label Smoothing (0.05)', role:'Prevents over-confident predictions by distributing 5% of probability mass uniformly across all classes.' },
                { name:'Cross-Entropy', role:'Standard multi-class loss — provides stable gradients. Combined at 70% to balance with focal component.' },
              ].map((item, i) => (
                <div key={i} style={{ background:'rgba(255,255,255,.03)', borderRadius:8, padding:'12px 14px' }}>
                  <div style={{ fontWeight:700, fontSize:'.85rem', color:'var(--primary2)', marginBottom:4 }}>{item.name}</div>
                  <div style={{ fontSize:'.8rem', color:'var(--text-2)' }}>{item.role}</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* ── HYPERPARAMETERS TABLE ── */}
        <div className="card">
          <h2 style={{ fontWeight:800, fontSize:'1.1rem', marginBottom:16 }}>🔧 Hyperparameter Summary</h2>
          <table className="cmp-table">
            <thead>
              <tr>
                <th>Hyperparameter</th>
                <th>Value</th>
                <th>Rationale</th>
              </tr>
            </thead>
            <tbody>
              {(tab === 'mri' ? [
                { param:'Learning Rate',    val:'3e-4 (Phase 1)',              why:'Standard Adam LR for fine-tuning pretrained models' },
                { param:'Weight Decay',     val:'2e-4',                        why:'L2 regularisation to prevent overfitting with 63M params' },
                { param:'Dropout',          val:'0.5 (before FC)',             why:'Strong regularisation for final classification layer' },
                { param:'Gradient Clip',    val:'0.5',                         why:'Prevents exploding gradients during Phase 2 unfreeze' },
                { param:'Batch Size',       val:'6 × 2 GPUs × accum 4 = 24',  why:'GPU memory constraint vs. stable gradient estimation' },
                { param:'Scheduler',        val:'CosineAnnealingLR T=300',     why:'Smooth LR decay — avoids local minima stagnation' },
                { param:'Early Stop',       val:'Patience = 60 epochs',        why:'Generous patience for cosine LR oscillations' },
                { param:'Mixed Precision',  val:'torch.amp.autocast',          why:'2× faster training, 2× more GPU memory for larger batches' },
              ] : [
                { param:'Learning Rate',    val:'1e-4',                        why:'AdamW default for training from scratch' },
                { param:'Weight Decay',     val:'1e-3',                        why:'Stronger L2 vs. MRI — smaller model, easier to overfit' },
                { param:'Dropout',          val:'0.5',                         why:'Same aggressive regularisation policy' },
                { param:'Gradient Clip',    val:'1.0',                         why:'Standard clip for AdamW' },
                { param:'N_SYNTHETIC',      val:'5',                           why:'5× copies of each minority sample via StrongAug' },
                { param:'Warmup Epochs',    val:'5',                           why:'Avoid large gradients on randomly initialised weights' },
                { param:'TTA Flips',        val:'4 (original + 3 axes)',       why:'Ensemble effect without additional model weight cost' },
                { param:'Threshold Calib',  val:'Grid [0.15–0.50]⁴',          why:'Per-class threshold to correct systematic bias toward CN' },
              ]).map((row, i) => (
                <tr key={i}>
                  <td style={{ fontWeight:600, color:'var(--text-2)', fontFamily:'var(--mono)', fontSize:'.82rem' }}>{row.param}</td>
                  <td><code style={{ fontFamily:'var(--mono)', color:'var(--accent)', fontSize:'.82rem' }}>{row.val}</code></td>
                  <td style={{ fontSize:'.8rem', color:'var(--text-3)' }}>{row.why}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
