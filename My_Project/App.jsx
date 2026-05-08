// App.jsx — Root component: routing + layout
const { useState } = React;

function App() {
  const [page, setPage] = useState('home');

  const pages = {
    home:       React.createElement(PageHome,       { setPage }),
    pipeline:   React.createElement(PagePipeline,   {}),
    models:     React.createElement(PageModels,     {}),
    results:    React.createElement(PageResults,    {}),
    comparison: React.createElement(PageComparison, {}),
  };

  return (
    React.createElement(React.Fragment, null,
      React.createElement(Nav, { page, setPage }),
      React.createElement('main', { key: page, style:{ animation:'fadeUp .35s ease both' } },
        pages[page] || pages.home
      )
    )
  );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(React.createElement(App));
