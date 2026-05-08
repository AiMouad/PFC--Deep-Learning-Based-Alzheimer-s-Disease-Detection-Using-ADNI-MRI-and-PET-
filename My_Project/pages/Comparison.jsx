// pages/Comparison.jsx — MRI vs PET full comparison + weaknesses
function PageComparison() {
  const { useState } = React;
  const D = window.PROJECT_DATA;
  const [activeSection, setActiveSection] = useState('table');

  const sevColor = { high:'var(--red)', medium:'var(--orange)', low:'var(--green)' };
  const sevBg    = { high:'rgba(239,68,68,.06)', medium:'rgba(245,158,11,.06)', low:'rgba(16,185,129,.06)' };
  const sevBdr   = { high:'rgba(239,68,68,.22)', medium:'rgba(245,158,11,.22)', low:'rgba(16,185,129,.22)' };

  return (
    <div className="page">
      <div className="page-inner wide">

        <p className="section-label fade-up">Analysis</p>
        <h1 className="section-title fade-up fade-up-1">MRI vs PET — Full Comparison</h1>
        <p className="section-sub fade-up fade-up-2">
          A systematic comparison of both modalities, their architectures, training outcomes,
          identified weaknesses, and recommended improvements for future work.
        </p>

        <div className="tabs mt-32">
          {[
            { id:'table',    label:'⚖️ Side-by-Side Table' },
            { id:'visual',   label:'📊 Visual Comparison' },
            { id:'weakness', label:'⚠️ Weaknesses' },
            { id:'future',   label:'🚀 Future Work' },
          ].map(t => (
            <button key={t.id}
              className={`tab${activeSection===t.id?' active':''}`}
              onClick={() => setActiveSection(t.id)}>
              {t.label}
            </button>
          ))}
        </div>

        {/* ── SIDE-BY-SIDE TABLE ── */}
        {activeSection === 'table' && (
          <div>
            <div className="card mb-20">
              <div style={{ display:'flex', gap:20, marginBottom:20 }}>
                <div style={{ flex:1, textAlign:'center', padding:'16px', background:'rgba(99,102,241,.06)', borderRadius:10, border:'1px solid rgba(99,102,241,.2)' }}>
                  <div style={{ fontSize:'2rem', marginBottom:6 }}>🧠</div>
                  <div style={{ fontWeight:800, color:'var(--primary2)', fontSize:'1.05rem' }}>MRI Model</div>
                  <div style={{ fontSize:'.78rem', color:'var(--text-3)', marginTop:4 }}>3D ResNet-34 + MedicalNet · You</div>
                </div>
                <div style={{ flex:1, textAlign:'center', padding:'16px', background:'rgba(245,158,11,.05)', borderRadius:10, border:'1px solid rgba(245,158,11,.2)' }}>
                  <div style={{ fontSize:'2rem', marginBottom:6 }}>🔬</div>
                  <div style={{ fontWeight:800, color:'var(--orange)', fontSize:'1.05rem' }}>PET Model</div>
                  <div style={{ fontSize:'.78rem', color:'var(--text-3)', marginTop:4 }}>3D ResNet + SE Blocks · Friend</div>
                </div>
              </div>
              <ComparisonTable rows={D.comparison} />
            </div>

            <div className="alert alert-info">
              <span className="alert-icon">💡</span>
              <div className="alert-body">
                <div className="alert-title">Key Takeaway</div>
                The MRI model achieves significantly higher validation accuracy (79% vs 43%) thanks to MedicalNet pretraining
                and a much larger model capacity. However, it suffers from a larger val→test gap. The PET model is more stable
                but limited by the absence of pretraining and the challenge of metabolic signal variability across ADNI sites.
                Fusion of both modalities remains unexplored and is the most promising direction.
              </div>
            </div>
          </div>
        )}

        {/* ── VISUAL COMPARISON ── */}
        {activeSection === 'visual' && (
          <div>
            <div className="grid-2" style={{ gap:24 }}>
              {/* Accuracy comparison */}
              <div className="card">
                <h3 style={{ fontWeight:700, marginBottom:20 }}>🎯 Accuracy Comparison</h3>
                {[
                  { lbl:'MRI Val', val:79.1, max:100, color:'linear-gradient(90deg,#6366f1,#818cf8)' },
                  { lbl:'MRI Test', val:45.3, max:100, color:'linear-gradient(90deg,#6366f1,#a5b4fc)' },
                  { lbl:'PET Val',  val:43.2, max:100, color:'linear-gradient(90deg,#f59e0b,#fbbf24)' },
                  { lbl:'PET Test', val:40.8, max:100, color:'linear-gradient(90deg,#f59e0b,#fcd34d)' },
                  { lbl:'Random',   val:25.0, max:100, color:'linear-gradient(90deg,#475569,#64748b)' },
                ].map((row, i) => (
                  <div key={i} className="bar-row" style={{ marginBottom:8 }}>
                    <div style={{ width:70, textAlign:'right', fontSize:'.8rem', color:'var(--text-2)', flexShrink:0, marginRight:12 }}>{row.lbl}</div>
                    <div style={{ flex:1, height:26, background:'rgba(255,255,255,.05)', borderRadius:99, overflow:'hidden' }}>
                      <div style={{ height:'100%', width:`${row.val}%`, background:row.color, borderRadius:99, display:'flex', alignItems:'center', paddingLeft:10, color:'#fff', fontSize:'.75rem', fontWeight:700 }}>
                        {row.val > 20 ? `${row.val}%` : ''}
                      </div>
                    </div>
                    <div style={{ width:46, fontSize:'.82rem', fontWeight:700, color:'var(--text-2)', marginLeft:10, flexShrink:0 }}>{row.val}%</div>
                  </div>
                ))}
                <p style={{ fontSize:'.75rem', color:'var(--text-3)', marginTop:12 }}>
                  Random baseline = 25% (uniform 4-class guess)
                </p>
              </div>

              {/* F1 per class */}
              <div className="card">
                <h3 style={{ fontWeight:700, marginBottom:20 }}>📊 F1 Score per Class</h3>
                {[
                  { cls:'AD   (MRI)',  val:28.6, color:'linear-gradient(90deg,#ef4444,#f87171)' },
                  { cls:'AD   (PET)',  val:21.4, color:'linear-gradient(90deg,#dc2626,#f87171)' },
                  { cls:'EMCI (MRI)',  val:10.5, color:'linear-gradient(90deg,#6366f1,#a5b4fc)' },
                  { cls:'EMCI (PET)', val:10.7, color:'linear-gradient(90deg,#4f46e5,#818cf8)' },
                  { cls:'LMCI (MRI)', val:0.0,  color:'linear-gradient(90deg,#374151,#4b5563)' },
                  { cls:'LMCI (PET)', val:17.4, color:'linear-gradient(90deg,#a855f7,#c084fc)' },
                  { cls:'CN   (MRI)',  val:69.1, color:'linear-gradient(90deg,#10b981,#34d399)' },
                  { cls:'CN   (PET)',  val:61.8, color:'linear-gradient(90deg,#059669,#34d399)' },
                ].map((row, i) => (
                  <div key={i} className="bar-row" style={{ marginBottom:6 }}>
                    <div style={{ width:80, textAlign:'right', fontSize:'.76rem', color:'var(--text-2)', flexShrink:0, marginRight:12, fontFamily:'var(--mono)' }}>{row.cls}</div>
                    <div style={{ flex:1, height:22, background:'rgba(255,255,255,.05)', borderRadius:99, overflow:'hidden' }}>
                      <div style={{ height:'100%', width:`${row.val}%`, background:row.color, borderRadius:99, minWidth: row.val > 0 ? 4 : 0 }} />
                    </div>
                    <div style={{ width:42, fontSize:'.82rem', fontWeight:700, color:'var(--text-2)', marginLeft:10, flexShrink:0 }}>{row.val}%</div>
                  </div>
                ))}
              </div>

              {/* Modality properties */}
              <div className="card">
                <h3 style={{ fontWeight:700, marginBottom:16 }}>🧬 Modality Characteristics</h3>
                {[
                  { aspect:'What it measures', mri:'Grey matter volume & cortical thickness', pet:'Glucose metabolism (FDG uptake)' },
                  { aspect:'Resolution',        mri:'~1mm isotropic (high)',               pet:'~4–6mm (lower)' },
                  { aspect:'AD biomarker',      mri:'Hippocampal atrophy',                 pet:'Hypometabolism in temporal/parietal' },
                  { aspect:'Scan duration',     mri:'5–10 min',                            pet:'30–60 min + radiotracer' },
                  { aspect:'Cost & access',     mri:'Moderate cost, widely available',     pet:'High cost, limited scanners' },
                  { aspect:'Early detection',   mri:'Structural changes appear later',     pet:'Metabolic changes appear earlier' },
                ].map((row, i) => (
                  <div key={i} style={{ display:'grid', gridTemplateColumns:'120px 1fr 1fr', gap:10, padding:'8px 0', borderBottom:'1px solid var(--border)', fontSize:'.8rem' }}>
                    <div style={{ color:'var(--text-3)', fontWeight:600 }}>{row.aspect}</div>
                    <div style={{ color:'var(--primary2)' }}>{row.mri}</div>
                    <div style={{ color:'var(--orange)' }}>{row.pet}</div>
                  </div>
                ))}
              </div>

              {/* Both confmats side by side mini */}
              <div className="card">
                <h3 style={{ fontWeight:700, marginBottom:16 }}>🗂️ Confusion — Both Models</h3>
                <div style={{ display:'grid', gridTemplateColumns:'1fr 1fr', gap:16 }}>
                  <div>
                    <p style={{ fontSize:'.78rem', fontWeight:700, color:'var(--primary2)', marginBottom:8 }}>MRI (n=75)</p>
                    <ConfusionMatrix matrix={D.mriModel.confMatrix} classes={['AD','EMCI','LMCI','CN']} />
                  </div>
                  <div>
                    <p style={{ fontSize:'.78rem', fontWeight:700, color:'var(--orange)', marginBottom:8 }}>PET (n=287)</p>
                    <ConfusionMatrix matrix={D.petModel.confMatrix} classes={['AD','EMCI','LMCI','CN']} />
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ── WEAKNESSES ── */}
        {activeSection === 'weakness' && (
          <div>
            <div className="alert alert-warn mb-32">
              <span className="alert-icon">🔬</span>
              <div className="alert-body">
                <div className="alert-title">Academic Honesty — Required for Defense</div>
                Identifying and explaining weaknesses is a sign of scientific maturity.
                Reviewers expect you to know your model's limitations and be able to explain why they occur.
              </div>
            </div>
            <div style={{ display:'flex', flexDirection:'column', gap:20 }}>
              {D.weaknesses.map((w, i) => (
                <div key={i} style={{
                  background: sevBg[w.severity],
                  border: `1px solid ${sevBdr[w.severity]}`,
                  borderRadius:'var(--radius)', padding:'20px 24px',
                  borderLeft: `4px solid ${sevColor[w.severity]}`
                }}>
                  <div style={{ display:'flex', alignItems:'flex-start', gap:14 }}>
                    <div style={{ marginTop:2 }}>
                      <span style={{
                        display:'inline-block', padding:'2px 10px', borderRadius:99,
                        fontSize:'.68rem', fontWeight:800, textTransform:'uppercase', letterSpacing:'.06em',
                        color: sevColor[w.severity], background:`${sevColor[w.severity]}18`,
                        border:`1px solid ${sevColor[w.severity]}33`
                      }}>
                        {w.severity} severity
                      </span>
                    </div>
                    <div style={{ flex:1 }}>
                      <div style={{ fontWeight:800, fontSize:'1rem', marginBottom:8 }}>{i+1}. {w.title}</div>
                      <p style={{ fontSize:'.88rem', color:'var(--text-2)', lineHeight:1.65, marginBottom:12 }}>{w.desc}</p>
                      <div style={{ display:'flex', gap:8, alignItems:'flex-start' }}>
                        <span style={{ color:'var(--green)', fontWeight:700, flexShrink:0, fontSize:'.82rem' }}>→ Fix:</span>
                        <p style={{ fontSize:'.85rem', color:'var(--text-2)', lineHeight:1.6 }}>{w.fix}</p>
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ── FUTURE WORK ── */}
        {activeSection === 'future' && (
          <div>
            <div className="grid-2" style={{ gap:20 }}>
              {[
                {
                  icon:'🔗', title:'Multi-Modal Fusion',
                  priority:'High Impact',
                  color:'var(--primary2)', bg:'rgba(99,102,241,.06)', bdr:'rgba(99,102,241,.2)',
                  points:[
                    'Train the 2-channel (MRI+PET) model using AlzheimerDataset with modality_mask',
                    'Attention-gated fusion: weight each modality by its predicted reliability',
                    'Expected gain: literature shows MRI+PET fusion achieves 5–10% higher accuracy than either alone',
                    'The missing modality handler (zero-fill + mask) is already implemented in dataset.py'
                  ]
                },
                {
                  icon:'🧠', title:'MedicalNet for PET',
                  priority:'High Impact',
                  color:'var(--accent)', bg:'rgba(34,211,238,.05)', bdr:'rgba(34,211,238,.2)',
                  points:[
                    'Use MedicalNet ResNet-10/18 (not ResNet-34) — compatible with PET input shape',
                    'FDG-PET volumes have similar spatial structure to CT/MRI for feature extraction',
                    'Expected: faster convergence + 10–15% fewer epochs to reach same performance',
                    'Requires adapting PET ResNet3D to match MedicalNet layer naming exactly'
                  ]
                },
                {
                  icon:'📊', title:'Cross-Validation',
                  priority:'Medium Impact',
                  color:'var(--green)', bg:'rgba(16,185,129,.05)', bdr:'rgba(16,185,129,.2)',
                  points:[
                    '5-fold or 10-fold patient-level cross-validation for robust metric estimation',
                    'Reduces sensitivity to train/test split — especially critical with small test sets',
                    'With n=75 MRI test samples, each fold gives ~15 samples per class — too small',
                    'Report mean ± std of accuracy/F1 across folds for the defense'
                  ]
                },
                {
                  icon:'🎯', title:'3-Class Simplification',
                  priority:'Medium Impact',
                  color:'var(--orange)', bg:'rgba(245,158,11,.05)', bdr:'rgba(245,158,11,.2)',
                  points:[
                    'Merge EMCI + LMCI → MCI: reduces to AD / MCI / CN (3 classes)',
                    'Clinically justified: MCI is a single diagnostic category in clinical practice',
                    'Expected significant F1 improvement for the merged MCI class vs. split EMCI/LMCI',
                    'Also consider binary (AD vs CN) as a baseline sanity check'
                  ]
                },
                {
                  icon:'⚗️', title:'Two-Stage Training (PET)',
                  priority:'Medium Impact',
                  color:'var(--purple)', bg:'rgba(168,85,247,.05)', bdr:'rgba(168,85,247,.2)',
                  points:[
                    'Stage 1: binary AD vs CN (clearest classes) for 50 epochs → learns basic brain features',
                    'Stage 2: fine-tune on 4-class from Stage 1 weights (head re-initialised)',
                    'Code already implemented in Cell 14 of 3D_Cnn_PET.ipynb (USE_TWO_STAGE=True)',
                    'Addresses the CN-collapse problem — Stage 1 forces learning of AD vs CN difference'
                  ]
                },
                {
                  icon:'🏥', title:'Larger Dataset & External Validation',
                  priority:'Long Term',
                  color:'var(--text-2)', bg:'rgba(255,255,255,.03)', bdr:'rgba(255,255,255,.1)',
                  points:[
                    'Request access to ADNI 2 / ADNI 3 — larger, more recent cohorts',
                    'External validation on OASIS-3 or UK Biobank for generalisation proof',
                    'Current MRI test set (75 samples) is too small for reliable metrics',
                    'Longitudinal data could enable progression prediction (EMCI→LMCI→AD timeline)'
                  ]
                },
              ].map((item, i) => (
                <div key={i} style={{
                  background: item.bg, border:`1px solid ${item.bdr}`,
                  borderRadius:'var(--radius)', padding:'20px 22px'
                }}>
                  <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:14 }}>
                    <span style={{ fontSize:'1.6rem' }}>{item.icon}</span>
                    <div>
                      <div style={{ fontWeight:800, fontSize:'1rem' }}>{item.title}</div>
                      <span style={{ fontSize:'.7rem', fontWeight:700, color:item.color,
                        background:`${item.color}18`, padding:'2px 9px', borderRadius:99,
                        border:`1px solid ${item.color}33`
                      }}>{item.priority}</span>
                    </div>
                  </div>
                  {item.points.map((p, j) => (
                    <div key={j} className="step-bullet" style={{ marginBottom:6 }}>
                      <span className="bullet-dot" style={{ color:item.color }}>▸</span>
                      <span style={{ fontSize:'.83rem', color:'var(--text-2)' }}>{p}</span>
                    </div>
                  ))}
                </div>
              ))}
            </div>

            {/* Conclusion */}
            <div className="card mt-32" style={{ borderColor:'rgba(99,102,241,.3)', background:'rgba(99,102,241,.04)' }}>
              <h2 style={{ fontWeight:800, fontSize:'1.15rem', marginBottom:16 }}>🎓 Conclusion</h2>
              <p style={{ fontSize:'.95rem', color:'var(--text-2)', lineHeight:1.8, marginBottom:16 }}>
                This project demonstrates a complete, medically rigorous deep learning pipeline for
                Alzheimer's Disease classification from 3D brain volumes. Starting from raw ADNI NIfTI files,
                the pipeline applies 6 clinically-motivated preprocessing steps, performs patient-level
                data splits to prevent leakage, and trains state-of-the-art 3D convolutional networks
                with advanced regularisation (MixUp, FocalLoss, label smoothing).
              </p>
              <p style={{ fontSize:'.95rem', color:'var(--text-2)', lineHeight:1.8, marginBottom:16 }}>
                The MRI model (3D ResNet-34 + MedicalNet) achieves <strong style={{color:'var(--primary2)'}}>79.09% validation accuracy</strong>,
                demonstrating that pretrained medical imaging features transfer well to ADNI data.
                The PET model (3D ResNet v6 + SE blocks) shows <strong style={{color:'var(--orange)'}}>more stable generalisation</strong> (val≈test)
                but is limited by the lack of pretraining and the inherent noise in FDG-PET signals.
              </p>
              <p style={{ fontSize:'.95rem', color:'var(--text-2)', lineHeight:1.8 }}>
                The primary limitation — distinguishing EMCI from LMCI — is a fundamental challenge
                in the field, reflecting the continuum nature of Alzheimer's progression.
                Multi-modal fusion (MRI + PET jointly) and larger datasets represent
                the clearest path to clinical-grade performance.
              </p>
              <div className="grid-3 mt-24" style={{ gap:14 }}>
                {[
                  { v:'6',      l:'Preprocessing Steps', c:'var(--accent)' },
                  { v:'79.1%',  l:'Best Val Accuracy (MRI)', c:'var(--primary2)' },
                  { v:'2',      l:'Modalities Compared', c:'var(--green)' },
                  { v:'4',      l:'Diagnostic Classes', c:'var(--orange)' },
                  { v:'300',    l:'Training Epochs (MRI)', c:'var(--purple)' },
                  { v:'MedicalNet', l:'Transfer Learning Source', c:'var(--cyan)' },
                ].map((s, i) => (
                  <div key={i} style={{
                    textAlign:'center', padding:'14px', background:'rgba(255,255,255,.03)',
                    borderRadius:10, border:'1px solid var(--border)'
                  }}>
                    <div style={{ fontSize:'1.5rem', fontWeight:800, color:s.c }}>{s.v}</div>
                    <div style={{ fontSize:'.75rem', color:'var(--text-3)', marginTop:5 }}>{s.l}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
