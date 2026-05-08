// pages/Pipeline.jsx — Full preprocessing + augmentation pipeline page
function PagePipeline() {
  const { useState } = React;
  const D = window.PROJECT_DATA;
  const [activeTab, setActiveTab] = useState('preprocessing');

  return (
    <div className="page">
      <div className="page-inner">

        {/* ── HEADER ── */}
        <p className="section-label fade-up">Methodology</p>
        <h1 className="section-title fade-up fade-up-1">Data Pipeline</h1>
        <p className="section-sub fade-up fade-up-2">
          Every step from raw DICOM/NIfTI files to model-ready 128³ tensors — with the medical rationale
          behind each decision. The pipeline is fully reproducible via <code style={{fontFamily:'var(--mono)',color:'var(--accent)',fontSize:'.9em'}}>run_all.py</code>.
        </p>

        {/* ── PIPELINE FLOW DIAGRAM ── */}
        <div className="mt-40 mb-48" style={{
          background:'var(--bg-card)', border:'1px solid var(--border)',
          borderRadius:'var(--radius)', padding:'28px 24px'
        }}>
          <p className="section-label" style={{ marginBottom:20 }}>End-to-End Flow</p>
          <div style={{ display:'flex', alignItems:'center', gap:8, flexWrap:'wrap' }}>
            {[
              { label:'ADNI CSV',      icon:'📄', color:'var(--text-3)' },
              '→',
              { label:'dataset_organizer.py', icon:'🗂️', color:'var(--accent)' },
              '→',
              { label:'Train / Val / Test', icon:'📁', color:'var(--accent)' },
              '→',
              { label:'6-step Preproc', icon:'⚙️', color:'var(--primary2)' },
              '→',
              { label:'128³ NIfTI', icon:'📦', color:'var(--primary2)' },
              '→',
              { label:'Offline Augmentation', icon:'🔄', color:'var(--orange)' },
              '→',
              { label:'dataset.py', icon:'🐍', color:'var(--green)' },
              '→',
              { label:'3D ResNet', icon:'🧠', color:'var(--green)' },
            ].map((item, i) =>
              typeof item === 'string'
                ? <span key={i} style={{ color:'var(--text-3)', fontSize:'1.2rem', fontWeight:300 }}>{item}</span>
                : (
                  <div key={i} style={{
                    display:'flex', alignItems:'center', gap:6,
                    background:'rgba(255,255,255,.04)', border:'1px solid var(--border)',
                    borderRadius:8, padding:'7px 12px', fontSize:'.78rem', fontWeight:600,
                    color: item.color, whiteSpace:'nowrap'
                  }}>
                    <span>{item.icon}</span> {item.label}
                  </div>
                )
            )}
          </div>
        </div>

        {/* ── TABS ── */}
        <div className="tabs">
          {[
            { id:'preprocessing', label:'⚙️ Preprocessing (6 Steps)' },
            { id:'organiser',     label:'🗂️ Data Organisation' },
            { id:'augmentation',  label:'🔄 Augmentation' },
            { id:'dataset',       label:'🐍 Dataset Loader' },
          ].map(t => (
            <button key={t.id} className={`tab${activeTab===t.id?' active':''}`} onClick={() => setActiveTab(t.id)}>
              {t.label}
            </button>
          ))}
        </div>

        {/* ── PREPROCESSING TAB ── */}
        {activeTab === 'preprocessing' && (
          <div>
            <div className="alert alert-info mb-24">
              <span className="alert-icon">ℹ️</span>
              <div className="alert-body">
                <div className="alert-title">Run command</div>
                <code style={{ fontFamily:'var(--mono)', fontSize:'.82rem' }}>
                  python preprocessing\run_all.py --organised "D:\dataset proj\dataset_organised"
                  --work_dir "D:\dataset proj\preprocessing" --final_out "D:\dataset proj\dataset_preprocessed"
                  --mni_template MNI152_T1_1mm.nii.gz --target_size 128 --n_jobs 1
                </code>
              </div>
            </div>
            <div className="pipeline-wrap">
              {D.preprocessingSteps.map((step, i) => (
                <PipelineStep key={step.id} step={step} index={i} />
              ))}
            </div>
          </div>
        )}

        {/* ── ORGANISER TAB ── */}
        {activeTab === 'organiser' && (
          <div>
            <div className="grid-2" style={{ gap:20 }}>
              <div className="card">
                <h3 className="card-title">🗂️ MRI Matching Logic</h3>
                <p className="card-desc" style={{ marginBottom:16 }}>
                  MRI scans cannot be matched by ID alone — one subject may have multiple T1 scans
                  across sessions. The organiser reads the <strong>dcm2niix sidecar JSON</strong> to
                  extract <code style={{fontFamily:'var(--mono)',color:'var(--accent)',fontSize:'.85em'}}>SeriesDescription</code> and
                  <code style={{fontFamily:'var(--mono)',color:'var(--accent)',fontSize:'.85em'}}> acquisition date</code>, then matches against the CSV.
                </p>
                <div className="step-bullets">
                  {[
                    'Filter: only MPRAGE, IR-SPGR, IR-FSPGR accepted — field maps and scout scans rejected',
                    'Uniqueness: if multiple scans match on same date, first is kept',
                    'JSON fallback: if no sidecar found, folder-level date matching is used',
                  ].map((b, i) => (
                    <div className="step-bullet" key={i}>
                      <span className="bullet-dot">▸</span><span>{b}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="card">
                <h3 className="card-title">🔬 PET Matching Logic</h3>
                <p className="card-desc" style={{ marginBottom:16 }}>
                  PET files contain the subject ID directly in the filename
                  (e.g., <code style={{fontFamily:'var(--mono)',color:'var(--orange)',fontSize:'.85em'}}>NNN_S_NNNN</code>).
                  Matching is done by extracting this pattern and looking it up in the pet_fdg.csv.
                </p>
                <div className="step-bullets">
                  {[
                    '4D PET volumes → averaged along time axis → 3D volume',
                    'Subject ID extracted with regex: \\d{3}_S_\\d{4}',
                    'Diagnosis label assigned from the CSV lookup table',
                  ].map((b, i) => (
                    <div className="step-bullet" key={i}>
                      <span className="bullet-dot">▸</span><span>{b}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="card mt-24">
              <h3 className="card-title">📐 Patient-Level Stratified Split</h3>
              <p className="card-desc" style={{ marginBottom:16 }}>
                The most critical data integrity guarantee in the project. Each patient (subject ID)
                is assigned to exactly ONE split. This prevents the model from "memorising" a patient's
                anatomy across train and test sets.
              </p>
              <div className="grid-3" style={{ gap:14, marginTop:16 }}>
                {[
                  { split:'Train',      pct:'70%', bg:'var(--primary)', n:'~567 subjects' },
                  { split:'Validation', pct:'15%', bg:'var(--accent)',  n:'~121 subjects' },
                  { split:'Test',       pct:'15%', bg:'var(--green)',   n:'~121 subjects' },
                ].map(s => (
                  <div key={s.split} style={{
                    background:'var(--bg-card2)', border:'1px solid var(--border2)',
                    borderRadius:'var(--radius-sm)', padding:16, textAlign:'center'
                  }}>
                    <div style={{ fontWeight:800, fontSize:'1.6rem', color:s.bg }}>{s.pct}</div>
                    <div style={{ fontWeight:600, marginTop:4 }}>{s.split}</div>
                    <div style={{ fontSize:'.78rem', color:'var(--text-3)', marginTop:4 }}>{s.n}</div>
                  </div>
                ))}
              </div>
              <div className="alert alert-success" style={{ marginTop:16 }}>
                <span className="alert-icon">✅</span>
                <div className="alert-body">
                  Stratified by diagnosis class to maintain class proportions in all 3 splits.
                  Seed=42 for full reproducibility.
                </div>
              </div>
            </div>

            <div className="card mt-20">
              <h3 className="card-title">📊 Class Distribution (MRI — Before Augmentation)</h3>
              <div className="mt-16">
                <BarChart data={[
                  { label:'CN',   value: D.datasetStats.classDistMRI.CN },
                  { label:'EMCI', value: D.datasetStats.classDistMRI.EMCI },
                  { label:'AD',   value: D.datasetStats.classDistMRI.AD },
                  { label:'LMCI', value: D.datasetStats.classDistMRI.LMCI },
                ]} />
              </div>
              <p style={{ fontSize:'.82rem', color:'var(--text-3)', marginTop:12 }}>
                CN dominates (244) vs LMCI at only 94 samples — severe imbalance requiring offline augmentation.
              </p>
            </div>
          </div>
        )}

        {/* ── AUGMENTATION TAB ── */}
        {activeTab === 'augmentation' && (
          <div>
            {/* Offline aug */}
            <div className="card mb-20">
              <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:16 }}>
                <span style={{ fontSize:'1.8rem' }}>📁</span>
                <div>
                  <h3 className="card-title" style={{ marginBottom:2 }}>Offline Augmentation (Pre-training, MRI only)</h3>
                  <span className="pill pill-orange">On Kaggle before training · MRI only</span>
                </div>
              </div>
              <p className="card-desc" style={{ marginBottom:20 }}>
                Generates synthetic NIfTI files on-disk for minority classes before training begins.
                All augmented files are saved as real <code style={{fontFamily:'var(--mono)',color:'var(--accent)',fontSize:'.85em'}}>.nii.gz</code> files
                in the dataset tree — the model sees them as real data.
              </p>
              <div className="grid-2" style={{ gap:20 }}>
                <div>
                  <p style={{ fontSize:'.8rem', fontWeight:700, color:'var(--text-3)', marginBottom:8 }}>Before</p>
                  <BarChart data={[
                    { label:'CN',   value: 244 },
                    { label:'EMCI', value: 125 },
                    { label:'AD',   value: 104 },
                    { label:'LMCI', value: 94 },
                  ]} />
                </div>
                <div>
                  <p style={{ fontSize:'.8rem', fontWeight:700, color:'var(--text-3)', marginBottom:8 }}>After (balanced)</p>
                  <BarChart data={[
                    { label:'CN',   value: 244 },
                    { label:'EMCI', value: 244 },
                    { label:'AD',   value: 244 },
                    { label:'LMCI', value: 244 },
                  ]} />
                </div>
              </div>
              <div className="code-block mt-16">
                <span className="code-comment"># medical_safe_augment — rotation ±5° + shift ±2 voxels</span>{'\n'}
                <span className="code-kw">def</span> medical_safe_augment(volume):{'\n'}
                {'    '}angle = random.uniform(<span className="code-num">-5</span>, <span className="code-num">5</span>){'\n'}
                {'    '}aug_vol = rotate(volume, angle, axes=(<span className="code-num">1</span>, <span className="code-num">2</span>), reshape=<span className="code-kw">False</span>, order=<span className="code-num">1</span>){'\n'}
                {'    '}shift_val = [<span className="code-num">0</span>, random.uniform(<span className="code-num">-2</span>, <span className="code-num">2</span>), random.uniform(<span className="code-num">-2</span>, <span className="code-num">2</span>)]{'\n'}
                {'    '}aug_vol = shift(aug_vol, shift_val, order=<span className="code-num">1</span>){'\n'}
                {'    '}<span className="code-kw">return</span> aug_vol.astype(np.float32)
              </div>
            </div>

            {/* Online aug */}
            <div className="card mb-20">
              <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:16 }}>
                <span style={{ fontSize:'1.8rem' }}>🔄</span>
                <div>
                  <h3 className="card-title" style={{ marginBottom:2 }}>Online Augmentation (Augment3D — per batch)</h3>
                  <span className="pill pill-primary">During training · Applied to both channels simultaneously</span>
                </div>
              </div>
              <div className="cmp-table" style={{ marginTop:0 }}>
                <table className="cmp-table">
                  <thead>
                    <tr>
                      <th>Transform</th>
                      <th>Probability</th>
                      <th>Parameters</th>
                      <th>Why</th>
                    </tr>
                  </thead>
                  <tbody>
                    {D.augmentation.online.ops.map((op, i) => (
                      <tr key={i}>
                        <td style={{ fontWeight:600 }}>{op.name}</td>
                        <td><span className="pill pill-accent">{op.prob}</span></td>
                        <td style={{ fontSize:'.82rem', color:'var(--text-2)' }}>{op.axes}</td>
                        <td style={{ fontSize:'.78rem', color:'var(--text-3)' }}>
                          {i===0 ? 'Brain orientation varies across scanners' :
                           i===1 ? 'Brain laterality symmetry' :
                           i===2 ? 'Scanner positioning variation' :
                           i===3 ? 'SNR variation across sites' :
                           'Scanner-specific contrast variation'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="alert alert-info mt-16">
                <span className="alert-icon">🔗</span>
                <div className="alert-body">
                  Spatial transforms (rotation, flip, translation) applied <strong>identically to both MRI and PET</strong> channels
                  to preserve their spatial registration. Intensity transforms applied independently.
                </div>
              </div>
            </div>

            {/* MixUp */}
            <div className="card">
              <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:16 }}>
                <span style={{ fontSize:'1.8rem' }}>🎲</span>
                <div>
                  <h3 className="card-title" style={{ marginBottom:2 }}>MixUp Regularisation</h3>
                  <span className="pill pill-green">Phase 2 only · From epoch 31 · α = 0.4</span>
                </div>
              </div>
              <div className="grid-2" style={{ gap:20 }}>
                <div>
                  <p className="card-desc" style={{ marginBottom:14 }}>
                    Linearly interpolates between two randomly paired training samples and their labels.
                    Forces the network to learn smooth decision boundaries rather than sharp, overconfident ones.
                  </p>
                  <div className="step-bullets">
                    {[
                      'λ ~ Beta(0.4, 0.4), clipped so λ ≥ 0.5 (primary sample always dominates)',
                      'x_mix = λ·xA + (1-λ)·xB  →  soft one-hot label: λ·yA + (1-λ)·yB',
                      'Loss: 70% Soft-CE + 30% Soft-Focal on mixed targets',
                      'Only enabled from epoch 31 — before that it harms convergence of a frozen model',
                      'Applied only during training — validation/test always use hard labels',
                    ].map((b, i) => (
                      <div className="step-bullet" key={i}><span className="bullet-dot">▸</span><span>{b}</span></div>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="code-block">
                    <span className="code-comment"># MixUp batch — 3D MRI volumes</span>{'\n'}
                    <span className="code-kw">def</span> mixup_batch(volumes, labels, α=<span className="code-num">0.4</span>):{'\n'}
                    {'    '}lam = max(Beta(α,α).sample(), <span className="code-num">1</span>-lam){'\n'}
                    {'    '}idx = torch.randperm(B){'\n'}
                    {'    '}y_a = one_hot(labels, num_classes){'\n'}
                    {'    '}y_b = y_a[idx]{'\n'}
                    {'    '}x_mix = lam * volumes + (<span className="code-num">1</span>-lam) * volumes[idx]{'\n'}
                    {'    '}y_mix = lam * y_a + (<span className="code-num">1</span>-lam) * y_b{'\n'}
                    {'    '}<span className="code-kw">return</span> x_mix, y_mix, lam{'\n'}{'\n'}
                    <span className="code-comment"># Hybrid soft loss for mixed targets</span>{'\n'}
                    L = <span className="code-num">0.7</span>*soft_CE + <span className="code-num">0.3</span>*soft_Focal
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ── DATASET LOADER TAB ── */}
        {activeTab === 'dataset' && (
          <div>
            <div className="card mb-20">
              <h3 className="card-title">🐍 AlzheimerDataset (dataset.py)</h3>
              <p className="card-desc" style={{ marginBottom:20 }}>
                A custom PyTorch Dataset class that handles both MRI-only, PET-only, and dual-channel inputs.
                Missing modalities are filled with zero tensors and tracked via a <code style={{fontFamily:'var(--mono)',color:'var(--accent)',fontSize:'.85em'}}>modality_mask</code> tensor.
              </p>
              <div className="grid-3" style={{ gap:14 }}>
                {[
                  { title:'Zero-fill missing modalities', desc:'If MRI or PET missing: zero tensor inserted. modality_mask=[1,0] signals absence to model.', icon:'0️⃣' },
                  { title:'Shared spatial augmentation', desc:'Rotation, flip, translate applied identically to both channels. Independent intensity jitter per channel.', icon:'🔗' },
                  { title:'Custom collate_fn', desc:'Filters out None samples (corrupted NIfTIs) from batches. Protects training from broken files.', icon:'🛡️' },
                ].map((f, i) => (
                  <div key={i} className="card" style={{ background:'rgba(255,255,255,.04)' }}>
                    <div style={{ fontSize:'1.4rem', marginBottom:8 }}>{f.icon}</div>
                    <div style={{ fontWeight:700, fontSize:'.9rem', marginBottom:6 }}>{f.title}</div>
                    <p className="card-desc" style={{ fontSize:'.82rem' }}>{f.desc}</p>
                  </div>
                ))}
              </div>
            </div>
            <div className="card">
              <h3 className="card-title">📦 DataLoader Configuration</h3>
              <div className="grid-2" style={{ gap:20, marginTop:16 }}>
                {[
                  { title:'MRI DataLoader', items:[
                    'batch_size = 6 (DataParallel × 2 GPUs)',
                    'grad_accum = 4 → effective batch = 24',
                    'num_workers = 2, pin_memory = True',
                    'drop_last = True (consistent batch norm)',
                    'No sampler — data balanced via offline aug'
                  ]},
                  { title:'PET DataLoader', items:[
                    'batch_size = 4',
                    'grad_accum = 4 → effective batch = 16',
                    'WeightedRandomSampler on combined dataset',
                    'Real 1222 + Synthetic 3720 = 4942 training',
                    'val/test: PETDataset (no augmentation)'
                  ]},
                ].map((col, i) => (
                  <div key={i}>
                    <p style={{ fontWeight:700, marginBottom:10, color:'var(--primary2)' }}>{col.title}</p>
                    {col.items.map((item, j) => (
                      <div key={j} className="step-bullet">
                        <span className="bullet-dot">▸</span><span>{item}</span>
                      </div>
                    ))}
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
