// BarChart.jsx — Horizontal animated bar chart
function BarChart({ data, colorMap }) {
  const { useEffect, useRef, useState } = React;
  const [animated, setAnimated] = useState(false);
  const ref = useRef();

  const DEFAULT_COLORS = {
    AD:   'linear-gradient(90deg,#f43f5e,#fb7185)',
    EMCI: 'linear-gradient(90deg,#6366f1,#818cf8)',
    LMCI: 'linear-gradient(90deg,#a855f7,#c084fc)',
    CN:   'linear-gradient(90deg,#10b981,#34d399)',
  };

  useEffect(() => {
    const obs = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { setTimeout(() => setAnimated(true), 100); obs.disconnect(); }
    }, { threshold: 0.2 });
    if (ref.current) obs.observe(ref.current);
    return () => obs.disconnect();
  }, []);

  const maxVal = Math.max(...data.map(d => d.value));

  return (
    <div ref={ref} className="bar-chart">
      {data.map((d, i) => {
        const pct = maxVal > 0 ? (d.value / maxVal * 100) : 0;
        const color = (colorMap && colorMap[d.label]) || DEFAULT_COLORS[d.label] || 'linear-gradient(90deg,#6366f1,#818cf8)';
        return (
          <div className="bar-row" key={i}>
            <div className="bar-lbl">{d.label}</div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: animated ? `${pct}%` : '0%',
                  background: color,
                  transition: `width .9s ${i * 120}ms cubic-bezier(.25,.8,.25,1)`,
                  minWidth: animated && pct > 5 ? 'auto' : 0,
                }}
              >
                {pct > 18 && `${d.value}`}
              </div>
            </div>
            <div className="bar-val" style={{ color:'var(--text-2)' }}>{d.value}</div>
          </div>
        );
      })}
    </div>
  );
}
