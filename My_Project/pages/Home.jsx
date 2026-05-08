// pages/Home.jsx — Landing page / project overview
function PageHome({ setPage }) {
  const D = window.PROJECT_DATA;

  const stats = [
    { val: '4',       lbl: 'Diagnostic Classes' },
    { val: '2',       lbl: 'Modalities (MRI + PET)' },
    { val: '128³',    lbl: 'Voxel Resolution' },
    { val: '63.5M',   lbl: 'MRI Model Parameters' },
    { val: '300',     lbl: 'Training Epochs (MRI)' },
    { val: 'ADNI',    lbl: 'Dataset Source' },
  ];

  const highlights = [
    {
      icon: '🗂️',
      title: 'Patient-Level Data Split',
      desc: 'Stratified 70/15/15 split at the patient level — all scans from the same subject stay in the same split, preventing any data leakage across train/val/test.'
    },
    {
      icon: '⚙️',
      title: '6-Step Preprocessing',
      desc: 'N4 bias correction → MNI152 registration → skull stripping → brain crop → Z-score normalisation → 128³ resize. Each step medically justified.'
    },
    {
      icon: '🔄',
      title: 'Hybrid Loss + MixUp',
      desc: '70% Cross-Entropy + 30% Focal Loss with label smoothing. MixUp regularisation (α=0.4) applied from Phase 2 to prevent overconfidence on ambiguous classes.'
    },
    {
      icon: '🧠',
      title: 'MedicalNet Pretraining',
      desc: 'MRI ResNet-34 initialised from MedicalNet weights (pretrained on 23 medical imaging datasets). 192/218 layers transferred — accelerates convergence and improves generalisation.'
    },
    {
      icon: '📊',
      title: 'Two-Phase Training',
      desc: 'Phase 1 (ep 1–30): only FC head trained (2,052 params). Phase 2 (ep 31+): layer3+layer4+FC unfrozen with differential learning rates (5%, 20%, 50% of base LR).'
    },
    {
      icon: '🔬',
      title: 'PET Synthetic Oversampling',
      desc: 'PET minority classes (AD, EMCI, LMCI) augmented ×5 with StrongAugmentPET3D — expanding 1,222 real samples to 4,942 training samples. WeightedRandomSampler ensures balanced batches.'
    },
  ];

  return (
    <div className="page">
      {/* ── HERO ── */}
      <div className="hero">
        <div className="hero-bg">
          <div className="hero-orb hero-orb-1" />
          <div className="hero-orb hero-orb-2" />
          <div className="hero-orb hero-orb-3" />
        </div>

        <div className="hero-content">
          <div className="hero-badge fade-up">
            <span className="hero-badge-dot" />
            Final Year Project — PFC 2026
          </div>

          <h1 className="hero-title fade-up fade-up-1">
            Alzheimer's Disease<br />
            <span className="hero-title-grad">Detection System</span>
          </h1>

          <p className="hero-desc fade-up fade-up-2">
            A 4-class brain scan classification pipeline using 3D deep learning on
            structural MRI and FDG-PET volumes from the ADNI dataset. Built with
            3D ResNet architectures, medical-grade preprocessing, and advanced training strategies.
          </p>

          <div className="hero-tags fade-up fade-up-3">
            {['3D ResNet-34', 'MedicalNet', 'Focal Loss', 'MixUp', 'ADNI Dataset',
              'SimpleITK', 'PyTorch', 'Kaggle GPU'].map(t => (
              <span key={t} className={`hero-tag${t === 'MedicalNet' || t === 'ADNI Dataset' ? ' hi' : ''}`}>{t}</span>
            ))}
          </div>

          <div className="hero-stats fade-up fade-up-4">
            {stats.map((s, i) => (
              <div key={i} className="hero-stat">
                <div className="hero-stat-val">{s.val}</div>
                <div className="hero-stat-lbl">{s.lbl}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* ── PROBLEM STATEMENT ── */}
      <div className="page-inner">
        <div className="mb-48">
          <p className="section-label">The Problem</p>
          <h2 className="section-title">Why Alzheimer's Detection Matters</h2>
          <p className="section-sub">
            Alzheimer's Disease is the most prevalent form of dementia, affecting over 55 million people worldwide.
            Early detection — especially distinguishing MCI subtypes from healthy controls — is critical for treatment planning.
            Manual radiological reading is time-consuming and subjective. This project automates 4-class classification
            directly from raw 3D brain volumes.
          </p>

          <div className="grid-2 mt-32">
            <div className="alert alert-warn">
              <span className="alert-icon">⚠️</span>
              <div className="alert-body">
                <div className="alert-title">The Core Challenge</div>
                EMCI and LMCI share nearly identical structural patterns on MRI/PET — they differ primarily
                in longitudinal progression speed, not immediate appearance. This makes 4-class classification
                fundamentally harder than binary (AD vs CN).
              </div>
            </div>
            <div className="alert alert-info">
              <span className="alert-icon">💡</span>
              <div className="alert-body">
                <div className="alert-title">Our Approach</div>
                Multi-modal 3D deep learning pipeline combining structural (MRI) and metabolic (PET) imaging,
                with patient-level data integrity guarantees, medical preprocessing, and transfer learning from
                MedicalNet pretrained weights.
              </div>
            </div>
          </div>
        </div>

        {/* ── CLASSES ── */}
        <div className="mb-48">
          <p className="section-label">Classification Target</p>
          <h2 className="section-title">4-Class Diagnosis</h2>
          <div className="grid-4 mt-24">
            {[
              { cls:'AD',   name:"Alzheimer's Disease",             color:'#ef4444', icon:'🔴', desc:'Severe cognitive decline, visible brain atrophy in hippocampus and cortex.' },
              { cls:'EMCI', name:'Early MCI',                       color:'#6366f1', icon:'🟣', desc:'Mild memory issues. Only subtle structural changes detectable.' },
              { cls:'LMCI', name:'Late MCI',                        color:'#a855f7', icon:'🟡', desc:'Progressive cognitive decline. Higher conversion risk to full AD.' },
              { cls:'CN',   name:'Cognitively Normal',              color:'#10b981', icon:'🟢', desc:'No signs of cognitive impairment. Serves as the healthy baseline.' },
            ].map(c => (
              <div key={c.cls} className="card" style={{ borderColor: `${c.color}22` }}>
                <div style={{ display:'flex', alignItems:'center', gap:10, marginBottom:12 }}>
                  <span style={{ fontSize:'1.5rem' }}>{c.icon}</span>
                  <div>
                    <div style={{ fontWeight:800, color:c.color, fontSize:'1.1rem' }}>{c.cls}</div>
                    <div style={{ fontSize:'.75rem', color:'var(--text-3)' }}>{c.name}</div>
                  </div>
                </div>
                <p className="card-desc">{c.desc}</p>
              </div>
            ))}
          </div>
        </div>

        {/* ── KEY HIGHLIGHTS ── */}
        <div className="mb-32">
          <p className="section-label">Project Highlights</p>
          <h2 className="section-title">Technical Contributions</h2>
          <div className="grid-3 mt-24">
            {highlights.map((h, i) => (
              <div key={i} className="card fade-up" style={{ animationDelay:`${i*80}ms` }}>
                <div style={{ fontSize:'2rem', marginBottom:12 }}>{h.icon}</div>
                <h3 className="card-title">{h.title}</h3>
                <p className="card-desc">{h.desc}</p>
              </div>
            ))}
          </div>
        </div>

        {/* ── QUICK NAV ── */}
        <div className="divider" />
        <div style={{ display:'flex', gap:14, flexWrap:'wrap' }}>
          {[
            { page:'pipeline',   label:'⚙️ View Full Pipeline',  desc:'6-step preprocessing + augmentation flow' },
            { page:'models',     label:'🧠 Explore Models',       desc:'Architecture details & training strategy' },
            { page:'results',    label:'📊 See Results',          desc:'Confusion matrices & per-class metrics' },
            { page:'comparison', label:'⚖️ MRI vs PET',           desc:'Side-by-side comparison & analysis' },
          ].map(n => (
            <div
              key={n.page}
              onClick={() => { setPage(n.page); window.scrollTo(0,0); }}
              style={{
                cursor:'pointer', padding:'18px 24px',
                background:'var(--bg-card)', border:'1px solid var(--border)',
                borderRadius:'var(--radius)', flex:'1', minWidth:200,
                transition:'all .2s',
              }}
              onMouseEnter={e => { e.currentTarget.style.borderColor='rgba(99,102,241,.4)'; e.currentTarget.style.transform='translateY(-3px)'; }}
              onMouseLeave={e => { e.currentTarget.style.borderColor='var(--border)'; e.currentTarget.style.transform='none'; }}
            >
              <div style={{ fontWeight:700, marginBottom:4 }}>{n.label}</div>
              <div style={{ fontSize:'.8rem', color:'var(--text-3)' }}>{n.desc}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
