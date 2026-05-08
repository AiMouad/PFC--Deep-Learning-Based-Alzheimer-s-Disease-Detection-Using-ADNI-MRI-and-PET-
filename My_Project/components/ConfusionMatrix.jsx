// ConfusionMatrix.jsx — Interactive confusion matrix visualisation
function ConfusionMatrix({ matrix, classes, title }) {
  const CLASSES = classes || ['AD', 'EMCI', 'LMCI', 'CN'];
  const n = CLASSES.length;

  // Row sums for normalisation
  const rowSums = matrix.map(row => row.reduce((a, b) => a + b, 0));

  // Color intensity based on value
  const getCellStyle = (r, c, val) => {
    const norm = rowSums[r] > 0 ? val / rowSums[r] : 0;
    if (r === c) {
      // Diagonal — true positives
      const intensity = Math.round(norm * 100);
      return {
        background: `rgba(99,102,241,${0.08 + norm * 0.55})`,
        color: norm > 0.3 ? '#c7d2fe' : '#818cf8',
        fontWeight: 700,
      };
    } else if (val > 0) {
      return {
        background: `rgba(239,68,68,${0.03 + norm * 0.28})`,
        color: norm > 0.15 ? '#fca5a5' : '#94a3b8',
      };
    }
    return { color: '#475569' };
  };

  const total = rowSums.reduce((a, b) => a + b, 0);
  const correctTotal = matrix.reduce((sum, row, i) => sum + row[i], 0);
  const overallAcc = total > 0 ? (correctTotal / total * 100).toFixed(1) : '—';

  return (
    <div>
      {title && (
        <div style={{ display:'flex', alignItems:'center', gap:12, marginBottom:16 }}>
          <h3 style={{ fontWeight:700, fontSize:'1rem' }}>{title}</h3>
          <span className="pill pill-primary">Acc: {overallAcc}%</span>
        </div>
      )}
      <div className="cm-wrap">
        <table className="cm-table">
          <thead>
            <tr>
              <th style={{ background:'transparent', border:'none' }}></th>
              <th colSpan={n} style={{ textAlign:'center', paddingBottom:4, borderBottom:'none' }}>
                <span style={{ fontSize:'.7rem', color:'var(--text-3)' }}>PREDICTED</span>
              </th>
            </tr>
            <tr>
              <th style={{ textAlign:'right', color:'var(--text-3)', fontSize:'.7rem' }}>TRUE ↓</th>
              {CLASSES.map(c => (
                <th key={c} style={{ color: c === 'AD' ? '#f87171' : c === 'CN' ? '#34d399' : c === 'EMCI' ? '#60a5fa' : '#c084fc' }}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => (
              <tr key={r}>
                <th style={{ textAlign:'right', color: r===0?'#f87171':r===3?'#34d399':r===1?'#60a5fa':'#c084fc' }}>
                  {CLASSES[r]}
                </th>
                {row.map((val, c) => {
                  const norm = rowSums[r] > 0 ? (val / rowSums[r] * 100).toFixed(0) : 0;
                  return (
                    <td key={c} style={getCellStyle(r, c, val)}>
                      <div style={{ lineHeight:1.2 }}>
                        <div style={{ fontSize:'1rem' }}>{val}</div>
                        <div style={{ fontSize:'.65rem', opacity:.75 }}>{norm}%</div>
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="cm-legend">
        <div className="cm-legend-item">
          <div className="cm-legend-box" style={{ background:'rgba(99,102,241,.4)' }} />
          <span>Correct prediction (diagonal)</span>
        </div>
        <div className="cm-legend-item">
          <div className="cm-legend-box" style={{ background:'rgba(239,68,68,.25)' }} />
          <span>Misclassification</span>
        </div>
        <div style={{ marginLeft:'auto', color:'var(--text-3)', fontSize:'.75rem' }}>
          Total: {total} samples · Correct: {correctTotal}
        </div>
      </div>
    </div>
  );
}
