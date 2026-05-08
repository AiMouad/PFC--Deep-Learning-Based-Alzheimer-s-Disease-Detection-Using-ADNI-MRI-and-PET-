// Nav.jsx — Fixed top navigation with page routing
const { useState, useEffect } = React;

function Nav({ page, setPage }) {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 10);
    window.addEventListener('scroll', onScroll);
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const links = [
    { id: 'home',       label: '🏠 Home' },
    { id: 'pipeline',   label: '⚙️ Pipeline' },
    { id: 'models',     label: '🧠 Models' },
    { id: 'results',    label: '📊 Results' },
    { id: 'comparison', label: '⚖️ Comparison' },
  ];

  return (
    <nav className="nav" style={{ boxShadow: scrolled ? '0 4px 32px rgba(0,0,0,.5)' : 'none' }}>
      <a className="nav-brand" onClick={() => setPage('home')} style={{ cursor:'pointer' }}>
        <span className="nav-brand-dot" />
        AlzNet PFC <span style={{ color:'var(--text-3)', fontWeight:400, marginLeft:4 }}>2026</span>
      </a>
      <ul className="nav-links">
        {links.map(l => (
          <li key={l.id}>
            <button
              className={`nav-link${page === l.id ? ' active' : ''}`}
              onClick={() => { setPage(l.id); window.scrollTo(0,0); }}
            >
              {l.label}
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
