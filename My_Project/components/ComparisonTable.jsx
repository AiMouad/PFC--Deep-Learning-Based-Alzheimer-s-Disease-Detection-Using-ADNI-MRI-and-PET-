// ComparisonTable.jsx — MRI vs PET side-by-side table
function ComparisonTable({ rows }) {
  return (
    <div style={{ overflowX:'auto' }}>
      <table className="cmp-table">
        <thead>
          <tr>
            <th>Aspect</th>
            <th>
              <span className="cmp-badge badge-mri">🧠 MRI Model</span>
            </th>
            <th>
              <span className="cmp-badge badge-pet">🔬 PET Model</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              <td style={{ color:'var(--text-2)', fontWeight:500, fontSize:'.83rem' }}>
                {row.metric}
              </td>
              <td>
                {row.highlight === 'mri'
                  ? <span className="cmp-badge badge-best">{row.mri}</span>
                  : <span style={{ fontSize:'.88rem' }}>{row.mri}</span>
                }
              </td>
              <td>
                {row.highlight === 'pet'
                  ? <span className="cmp-badge badge-best">{row.pet}</span>
                  : <span style={{ fontSize:'.88rem' }}>{row.pet}</span>
                }
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
