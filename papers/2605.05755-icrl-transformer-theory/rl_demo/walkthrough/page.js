() => {
  // Light theme only: the walkthrough and the demo's own HTML have no dark-mode colours (walkthrough.css).
  document.body.classList.remove('dark');
  document.documentElement.style.colorScheme = 'light';
  // The code viewer's syntax colours (CodeMirror rules on generated one-class selectors) include light tints below
  // 4.5:1 on white. Scale each such colour in linear RGB, which keeps its hue, to 4.6:1. The rules appear when an
  // editor first highlights code, so look again after the page changes.
  const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
  const enc = (v) => Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055));
  const TARGET = 1.05 / 4.6 - 0.05;        // relative luminance at 4.6:1 against white
  const ONE_CLASS = /^\.ͼ[0-9a-z]+$/;
  const fix = () => {
    for (const sheet of document.styleSheets) {
      let rules;
      try { rules = sheet.cssRules; } catch (err) { continue; }
      for (const rule of rules) {
        if (!rule.style || !ONE_CLASS.test(rule.selectorText || '')) continue;
        const m = (rule.style.color || '').match(/^rgb\((\d+), (\d+), (\d+)\)$/);
        if (!m) continue;
        const c = m.slice(1).map(Number).map(lin);
        const L = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        if (L > TARGET) rule.style.color = 'rgb(' + c.map((v) => enc(v * TARGET / L)).join(', ') + ')';
      }
    }
  };
  let pending = 0;
  new MutationObserver(() => { clearTimeout(pending); pending = setTimeout(fix, 200); })
    .observe(document.body, { childList: true, subtree: true });
  fix();
}
