// MetricCard.jsx — Single metric display card
function MetricCard({ icon, value, label, sub, colorClass, delay }) {
  const { useEffect, useRef, useState } = React;
  const [visible, setVisible] = useState(false);
  const ref = useRef();

  useEffect(() => {
    const obs = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { setVisible(true); obs.disconnect(); }
    }, { threshold: 0.2 });
    if (ref.current) obs.observe(ref.current);
    return () => obs.disconnect();
  }, []);

  return (
    <div
      ref={ref}
      className="metric-card"
      style={{
        opacity: visible ? 1 : 0,
        transform: visible ? 'none' : 'translateY(16px)',
        transition: `opacity .5s ${delay||0}ms ease, transform .5s ${delay||0}ms ease`
      }}
    >
      {icon && <div className="metric-card-icon">{icon}</div>}
      <div className={`metric-card-val ${colorClass || 'val-indigo'}`}>{value}</div>
      <div className="metric-card-lbl">{label}</div>
      {sub && <div className="metric-card-sub">{sub}</div>}
    </div>
  );
}
