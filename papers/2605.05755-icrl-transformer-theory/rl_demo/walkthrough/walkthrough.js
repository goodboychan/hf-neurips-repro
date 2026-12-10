// Walkthrough controls. Runs once when the gr.HTML component mounts (`element` is the component root).
// Plays one slide every DUR ms and stops on the last one; previous / pause-play / next buttons, one button per
// slide, arrow keys when the walkthrough has focus. With prefers-reduced-motion it starts paused and nothing moves.
// The timer and the progress bar hold, and then go on, while the mouse is over the slides, while most of the
// walkthrough is out of view, and while the tab is hidden. Keyboard focus inside the walkthrough, or opening a slide's
// details, stops playing; the play button starts it again. Moving to another slide closes the details left open.
(function () {
  const root = element.querySelector('.wt');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const DUR = 9000;
  const slides = Array.from(root.querySelectorAll('.wt-slide'));
  const dots = Array.from(root.querySelectorAll('.wt-dot'));
  const playBtn = root.querySelector('[data-play]');
  const count = root.querySelector('.wt-count');
  const stage = root.querySelector('.wt-stage');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let i = 0, playing = !reduce, timer = null, left = DUR, started = 0;
  const holds = new Set(document.hidden ? ['hidden'] : []);
  root.style.setProperty('--wt-dur', DUR + 'ms');

  function stopTimer() {
    if (timer === null) return;
    clearTimeout(timer);
    timer = null;
    left = Math.max(0, left - (Date.now() - started));
  }
  function schedule() {
    stopTimer();
    root.classList.toggle('held', holds.size > 0);
    if (!playing || holds.size) return;
    started = Date.now();
    timer = setTimeout(() => {
      timer = null;
      if (i + 1 < slides.length) show(i + 1); else setPlaying(false);
    }, left);
  }
  function hold(why, on) {
    if (on === holds.has(why)) return;
    if (on) holds.add(why); else holds.delete(why);
    schedule();
  }
  function setPlaying(on) {
    stopTimer();
    if (on && !playing) left = DUR;          // the progress bar restarts with the slide's full time
    playing = on;
    root.classList.toggle('playing', on);
    playBtn.toggleAttribute('data-on', on);
    playBtn.setAttribute('aria-label', on ? 'Pause' : 'Play');
    schedule();
  }
  function show(k) {
    stopTimer();
    const prev = i;
    i = (k + slides.length) % slides.length;
    if (prev !== i) slides[prev].querySelectorAll('details[open]').forEach((d) => { d.open = false; });
    slides.forEach((s, j) => { s.classList.toggle('on', j === i); s.setAttribute('aria-hidden', j === i ? 'false' : 'true'); });
    dots.forEach((d, j) => { if (j === i) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current'); });
    // restart the progress animation of the active segment
    root.classList.remove('playing'); void root.offsetWidth; root.classList.toggle('playing', playing);
    count.textContent = (i + 1) + ' / ' + slides.length;
    left = DUR;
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
  root.addEventListener('focusin', (ev) => {
    if (playing && ev.target.matches(':focus-visible')) setPlaying(false);
  });
  root.querySelectorAll('details').forEach((d) => d.addEventListener('toggle', () => { if (d.open) setPlaying(false); }));
  stage.addEventListener('pointerenter', (ev) => { if (ev.pointerType === 'mouse') hold('hover', true); });
  stage.addEventListener('pointerleave', (ev) => { if (ev.pointerType === 'mouse') hold('hover', false); });
  document.addEventListener('visibilitychange', () => hold('hidden', document.hidden));
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((entries) => entries.forEach((en) => hold('offscreen', en.intersectionRatio < 0.3)),
                             { threshold: [0, 0.3] }).observe(root);
  }
  root.querySelectorAll('a[href="#try"]').forEach((a) => a.addEventListener('click', (ev) => {
    const target = document.getElementById('try');
    if (target) { ev.preventDefault(); target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }); }
  }));
  setPlaying(playing);
  show(0);
})();
