// ---- light and dark mode ----
// The page starts in the mode the user chose last time (saved in this
// browser), or else in the mode of the system. The sun / moon button in the
// app bar switches between the two. The colours are in css/base.css.
const THEME_KEY = 'm3resp-mockup-theme';
const systemDark = window.matchMedia('(prefers-color-scheme: dark)');

// ---- reduce motion ----
// With the "reduce motion" setting of the system, a scroll jumps to its end
// and the steps on the canvas move to their new places at once.
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
function scrollMotion(){ return reduceMotion.matches ? 'auto' : 'smooth'; }

function savedTheme(){
  try { return localStorage.getItem(THEME_KEY); } catch(e){ return null; }
}
function applyTheme(theme){
  document.documentElement.dataset.theme = theme;
  const btn = document.getElementById('themeBtn');
  if(btn){
    // the icon shows the mode a click goes to
    btn.innerHTML = prepIcon(theme==='dark' ? 'sun' : 'moon', 16);
    btn.title = theme==='dark' ? 'Switch to light mode' : 'Switch to dark mode';
    btn.setAttribute('aria-label', btn.title);
  }
}
applyTheme(savedTheme() || (systemDark.matches ? 'dark' : 'light'));
// follow the system while the user has not chosen a mode
systemDark.addEventListener('change', e=>{
  if(!savedTheme()) applyTheme(e.matches ? 'dark' : 'light');
});
document.getElementById('themeBtn').addEventListener('click', ()=>{
  const next = document.documentElement.dataset.theme==='dark' ? 'light' : 'dark';
  try { localStorage.setItem(THEME_KEY, next); } catch(e){}
  applyTheme(next);
});
