(() => {
  const rail = document.getElementById('course-rail');
  const drawer = document.getElementById('course-drawer');
  const mobile = matchMedia('(max-width: 760px)');
  const menu = document.querySelector('.mobile-menu');
  const toggle = rail.querySelector('.shell-toggle');
  const shortcut = document.querySelector('.mobile-top [data-shortcut]');
  const pref = 'course.sidebar.compact';
  let compact = false;
  try { compact = localStorage.getItem(pref) === '1'; } catch {}

  for (const button of rail.querySelectorAll('nav button')) {
    const name = button.textContent.trim();
    button.setAttribute('aria-label', name);
    button.title = name;
  }
  function update() {
    document.body.classList.toggle('compact-rail', !mobile.matches && compact);
    const label = mobile.matches ? '关闭导航' : compact ? '展开侧栏' : '收起侧栏';
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
    toggle.setAttribute('aria-expanded', String(mobile.matches ? drawer.open : !compact));
    menu.setAttribute('aria-expanded', String(drawer.open));
  }
  function closeDrawer() {
    if (drawer.open) drawer.close();
    drawer.after(rail);
    update();
  }
  menu.addEventListener('click', () => {
    drawer.append(rail);
    drawer.showModal();
    update();
    toggle.focus({preventScroll: true});
  });
  toggle.addEventListener('click', () => {
    if (mobile.matches) { closeDrawer(); return; }
    compact = !compact;
    try { localStorage.setItem(pref, compact ? '1' : '0'); } catch {}
    update();
  });
  drawer.addEventListener('cancel', event => { event.preventDefault(); closeDrawer(); });
  drawer.addEventListener('click', event => {
    if (event.target === drawer && event.clientX >= drawer.getBoundingClientRect().right) closeDrawer();
  });
  // Release the native modal before the selected action opens search or focuses the editor.
  rail.addEventListener('click', event => {
    if (drawer.open && event.target.closest('nav button, #new-chat, #quick-find, #recent-list button')) closeDrawer();
  }, true);
  shortcut.addEventListener('click', () => document.getElementById(shortcut.dataset.shortcut).click());
  mobile.addEventListener('change', () => {
    if (!mobile.matches && drawer.open) { closeDrawer(); toggle.focus({preventScroll:true}); }
    else update();
  });
  update();
})();
