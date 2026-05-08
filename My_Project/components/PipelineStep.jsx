// PipelineStep.jsx — Individual step in the pipeline flow
function PipelineStep({ step, index }) {
  const { useEffect, useRef, useState } = React;
  const [visible, setVisible] = useState(false);
  const ref = useRef();

  useEffect(() => {
    const obs = new IntersectionObserver(([e]) => {
      if (e.isIntersecting) { setVisible(true); obs.disconnect(); }
    }, { threshold: 0.1 });
    if (ref.current) obs.observe(ref.current);
    return () => obs.disconnect();
  }, []);

  return (
    <div
      ref={ref}
      className="pipeline-step"
      style={{
        opacity: visible ? 1 : 0,
        transform: visible ? 'none' : 'translateX(-20px)',
        transition: `opacity .5s ${index * 100}ms ease, transform .5s ${index * 100}ms ease`
      }}
    >
      <div className="step-num">{step.id}</div>
      <div className="step-body">
        <div className="step-card">
          <div className="step-header">
            <span className="step-icon">{step.icon}</span>
            <span className="step-title">{step.title}</span>
            {step.tag && <span className="step-tag">{step.tag}</span>}
          </div>
          <p className="step-desc">{step.desc}</p>
          {step.details && (
            <div className="step-bullets">
              {step.details.map((d, i) => (
                <div className="step-bullet" key={i}>
                  <span className="bullet-dot">▸</span>
                  <span>{d}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
