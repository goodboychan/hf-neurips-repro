// Walkthrough controls. Runs once when the gr.HTML component mounts (`element` is the component root).
// Plays one slide every DUR ms and stops on the last one; previous / pause-play / next buttons, one button per
// slide, arrow keys when the walkthrough has focus. With prefers-reduced-motion it starts paused and nothing moves.
(function () {
  const root = element.querySelector('.wt');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const DUR = 9000;
  const slides = Array.from(root.querySelectorAll('.wt-slide'));
  const dots = Array.from(root.querySelectorAll('.wt-dot'));
  const playBtn = root.querySelector('[data-play]');
  const count = root.querySelector('.wt-count');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let i = 0, playing = !reduce, timer = null;
  root.style.setProperty('--wt-dur', DUR + 'ms');

  function setPlaying(on) {
    playing = on;
    root.classList.toggle('playing', on);
    playBtn.textContent = on ? '❚❚' : '▶︎';
    playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    schedule();
  }
  function schedule() {
    clearTimeout(timer);
    if (playing) timer = setTimeout(() => {
      if (i + 1 < slides.length) show(i + 1); else setPlaying(false);
    }, DUR);
  }
  function show(k) {
    i = (k + slides.length) % slides.length;
    slides.forEach((s, j) => { s.classList.toggle('on', j === i); s.setAttribute('aria-hidden', j === i ? 'false' : 'true'); });
    dots.forEach((d, j) => { if (j === i) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current'); });
    // restart the progress animation of the active segment
    root.classList.remove('playing'); void root.offsetWidth; root.classList.toggle('playing', playing);
    count.textContent = (i + 1) + ' / ' + slides.length;
    schedule();
  }
  root.querySelector('[data-prev]').addEventListener('click', () => show(i - 1));
  root.querySelector('[data-next]').addEventListener('click', () => show(i + 1));
  playBtn.addEventListener('click', () => {
    if (!playing && i === slides.length - 1) show(0);
    setPlaying(!playing);
  });
  dots.forEach((d) => d.addEventListener('click', () => show(+d.dataset.k)));
  root.addEventListener('keydown', (ev) => {
    if (ev.key === 'ArrowLeft') { show(i - 1); ev.preventDefault(); }
    else if (ev.key === 'ArrowRight') { show(i + 1); ev.preventDefault(); }
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) clearTimeout(timer); else schedule(); });
  root.querySelectorAll('a[href="#try"]').forEach((a) => a.addEventListener('click', (ev) => {
    const target = document.getElementById('try');
    if (target) { ev.preventDefault(); target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }); }
  }));
  setPlaying(playing);
  show(0);
})();
