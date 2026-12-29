/* Apply preferences before the first paint. Changing either is display-only. */
const RebotUI = (() => {
  'use strict';
  const root = document.documentElement;
  function read(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }
  function save(key, value) {
    try { localStorage.setItem(key, value); } catch (_) { /* Private browsing */ }
  }
  root.dataset.theme = read('rebot_theme') === 'dark' ? 'dark' : 'light';
  root.lang = read('rebot_language') === 'en' ? 'en' : 'zh-CN';

  const staticLabels = [];
  const dynamicLabels = new WeakMap();
  function t(source, ...values) {
    const template = root.lang === 'en' ? rebotEnglish(source) : source;
    // Device and saved pose names must remain exactly as the operator entered them.
    if (!values.length) return template;
    return template.replace(/\{(\d+)\}/g, (_, index) => values[index]);
  }

  // Keep controller state, raw messages, and configuration values in their
  // original language. Only format strings at the point they are displayed.
  function text(element, source, ...values) {
    const label = String(source ?? '');
    const old = dynamicLabels.get(element);
    if (old?.label === label && old.values.length === values.length &&
        values.every((value, i) => value === old.values[i])) return;
    dynamicLabels.set(element, {label, values});
    element.textContent = t(label, ...values);
  }

  function option(source, value, ...values) {
    const item = new Option('', value);
    text(item, source, ...values);
    return item;
  }

  // Keep the original select as the source of truth for device IDs, disabled
  // states and change events. Expand names in the inspector, never over it.
  function installPicker(source) {
    const picker = document.createElement('div');
    const toggle = document.createElement('button');
    const list = document.createElement('div');
    picker.className = 'picker';
    toggle.className = 'picker-value';
    toggle.type = 'button';
    list.className = 'picker-list';
    list.id = source.id + 'Options';
    list.setAttribute('role', 'group');
    toggle.setAttribute('aria-controls', list.id);
    picker.append(toggle, list);
    source.after(picker);
    source.classList.add('picker-source');

    function close() {
      list.hidden = true;
      toggle.setAttribute('aria-expanded', 'false');
      list.replaceChildren();
    }
    function sync() {
      const label = source.getAttribute('aria-label');
      const selected = source.selectedOptions[0]?.label || '';
      toggle.textContent = selected;
      toggle.setAttribute('aria-label', label + ' · ' + selected);
      list.setAttribute('aria-label', label);
      toggle.disabled = source.disabled || source.options.length < 2;
      close();
    }
    function open() {
      for (const option of source.options) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = option.label;
        button.disabled = option.disabled;
        button.setAttribute('aria-pressed', String(option.selected));
        button.addEventListener('click', () => {
          if (source.disabled || option.disabled || !source.contains(option)) return;
          if (!option.selected) {
            source.selectedIndex = option.index;
            source.dispatchEvent(new Event('change', {bubbles:true}));
          }
          close();
          toggle.focus({preventScroll:true});
        });
        list.append(button);
      }
      toggle.setAttribute('aria-expanded', 'true');
      list.hidden = false;
      const selected = list.querySelector('[aria-pressed=true]:enabled') || list.querySelector(':enabled');
      selected?.focus();
    }
    toggle.addEventListener('click', () => list.hidden ? open() : close());
    picker.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !list.hidden) {
        event.preventDefault();
        close();
        toggle.focus();
        return;
      }
      if (!['ArrowDown','ArrowUp','Home','End'].includes(event.key)) return;
      event.preventDefault();
      if (list.hidden) return open();
      const choices = [...list.querySelectorAll('button:enabled')];
      const i = choices.indexOf(event.target);
      const next = {Home:0, End:choices.length - 1, ArrowUp:i - 1, ArrowDown:i + 1}[event.key];
      choices[Math.max(0, Math.min(choices.length - 1, next))]?.focus();
    });
    document.addEventListener('click', event => {
      if (!list.hidden && !picker.contains(event.target)) close();
    });
    picker.addEventListener('focusout', event => {
      if (event.relatedTarget && !picker.contains(event.relatedTarget)) close();
    });
    source.addEventListener('change', sync);
    // Polling writes the same disabled/hidden flags repeatedly. Ignore
    // redundant attributes so an open list survives telemetry updates.
    new MutationObserver(records => {
      if (records.some(r => r.type !== 'attributes' ||
        r.oldValue !== r.target.getAttribute(r.attributeName))) sync();
    }).observe(source, {subtree:true, childList:true, characterData:true, attributeOldValue:true,
      attributeFilter:['disabled','hidden','aria-label','selected']});
    sync();
  }

  function renderPreferences() {
    const language = document.getElementById('languageToggle');
    const theme = document.getElementById('themeToggle');
    const english = root.lang === 'en', dark = root.dataset.theme === 'dark';
    language.textContent = english ? '中文' : 'EN';
    language.lang = english ? 'zh-CN' : 'en';
    language.title = english ? '切换到中文' : 'Switch to English';
    language.setAttribute('aria-label', language.title);
    theme.setAttribute('aria-pressed', String(dark));
    theme.textContent = t(dark ? '浅色' : '深色');
    theme.title = t(dark ? '切换至浅色模式' : '切换至深色模式');
  }

  function applyLanguage() {
    // Update only text nodes and accessible labels. Never replace a control,
    // restart the render loop or dispatch a device event on a language change.
    for (const [node, source] of staticLabels) {
      node.nodeValue = source.replace(source.trim(), () => t(source.trim()));
    }
    for (const element of document.querySelectorAll('*')) {
      const entry = dynamicLabels.get(element);
      if (entry) element.textContent = t(entry.label, ...entry.values);
    }
    renderPreferences();
  }

  function init() {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node; (node = walker.nextNode());) {
      if (/[\u3400-\u9fff]/.test(node.nodeValue)) staticLabels.push([node, node.nodeValue]);
    }
    for (const el of document.querySelectorAll('[title], [aria-label], [alt], [placeholder]')) {
      for (const name of ['title', 'aria-label', 'alt', 'placeholder']) {
        const attr = el.getAttributeNode(name);
        if (attr && /[\u3400-\u9fff]/.test(attr.value)) staticLabels.push([attr, attr.value]);
      }
    }
    document.getElementById('languageToggle').addEventListener('click', () => {
      root.lang = root.lang === 'en' ? 'zh-CN' : 'en';
      save('rebot_language', root.lang);
      applyLanguage();
    });
    document.getElementById('themeToggle').addEventListener('click', () => {
      root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
      save('rebot_theme', root.dataset.theme);
      renderPreferences();
      document.dispatchEvent(new Event('rebot-theme'));
    });
    applyLanguage();
    document.querySelectorAll('select').forEach(installPicker);
  }
  // The sample wrist is an illustration only. Never use it for device selection
  // or to infer a camera while showing live telemetry.
  function wristModel(camera, controller, online) {
    if (camera === 'webcam') return null;
    if (camera) return camera;
    if (controller.running || controller.preview_running || online) return null;
    return 'd435i';
  }

  // These are form defaults only. Keep the model-specific distance, FPS,
  // tracking algorithm and protections out of the shared motion preset.
  function motionPreset(data, model) {
    if (!data || !model) return null;
    const source = {
      d435i: ['d435i', 'configured'], gemini305: ['d435i', 'configured'],
      gemini2: ['presets', 'medium'], gemini336: ['presets', 'medium'],
      webcam: ['webcam', 'slow']
    }[model];
    if (!source) return null;
    const [profile, speed] = source;
    const settings = data[profile]?.[speed];
    return settings ? {speed, settings} : null;
  }
  return {init, text, option, t, wristModel, motionPreset};
})();
