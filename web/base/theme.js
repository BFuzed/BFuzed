// Runs before anything is painted, so that the page never shows the wrong theme for a moment. The server keeps the choice (it holds for every browser and every port);
// what was seen last is remembered here only for this first moment. Dark is the one to begin with; only who has chosen "System" gets what the system says (look/tokens.css).
(() => {
  let look = {}; try { look = JSON.parse(localStorage.getItem('bfuzed-look')) ?? {}; } catch { /* nothing is remembered */ }
  const theme = look.theme === 'light' || look.theme === 'system' ? look.theme : 'dark';
  if (theme !== 'system') document.documentElement.dataset.theme = theme;
  if (look.still) document.documentElement.dataset.still = '';
  // the ground of the window until the first sheet of styles is here
  if (theme !== 'dark') document.querySelector('meta[name="color-scheme"]')?.setAttribute('content', theme === 'light' ? 'light' : 'light dark');
})();
if (window.chrome && chrome.webview) document.documentElement.dataset.studio = '';

// A file of the page that has an error or is missing can keep all the others from running. Then this is all there is: it says which one, and leads to /original. That page the server
// sends by itself; it puts the original files back and keeps the edited ones.
(() => {
  const root = document.documentElement, name = address => { const i = String(address).indexOf('/web/'); return i < 0 ? '' : String(address).slice(i + 1).split('?')[0]; };
  let first = null;
  addEventListener('error', e => { const file = name(e.filename || e.target?.src || e.target?.href || ''); if (file) first ??= { file, line: e.lineno }; }, true);
  const look = async () => {
    if ('runs' in root.dataset) return;
    // was it only the server that went away while the page came? Then the page is loaded again as soon as it is there
    try { if (!(await fetch('original')).ok) return; } catch { setTimeout(look, 3000); first = null; if (look.gone) return; look.gone = true; return; }
    if (look.gone) { location.reload(); return; }
    const box = document.createElement('div'), says = document.createElement('p'), way = document.createElement('a');
    box.className = 'empty'; box.setAttribute('role', 'alert'); box.style.cssText = 'max-width: 46ch; margin: 14vh auto 0; padding: 0 20px; text-align: center;';
    says.textContent = !first ? 'The interface does not start: one of its files has an error or is missing.' : first.line ? `A file of the interface has an error: ${first.file}, line ${first.line}.` : `A file of the interface is missing or has an error: ${first.file}.`;
    way.href = 'original'; way.className = 'key main'; way.textContent = 'Use the original files';
    box.append(says, way); (document.getElementById('content') ?? document.body).append(box);
  };
  addEventListener('load', () => setTimeout(look, 1500));
})();
