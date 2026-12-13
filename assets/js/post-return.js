(() => {
  const revision = document.getElementById('revision');
  if (revision) {
    const showRevision = () => {
      if (location.hash === '#revision') revision.open = true;
    };
    showRevision();
    window.addEventListener('hashchange', showRevision);
  }

  const navigation = document.querySelector('.atlas-return');
  if (!navigation || !document.referrer) return;
  const previous = new URL(document.referrer);
  if (previous.origin !== location.origin || !previous.search) return;

  // Only restore the query on one of the local routes already in the page.
  const index = navigation.querySelector('[data-note-index]');
  const map = navigation.querySelector('[data-note-map]');
  const route = [index, map].find(link => link.pathname === previous.pathname);
  if (!route) return;
  const back = navigation.querySelector('[data-back-filter]');
  back.href = route.pathname + previous.search + route.hash;
  back.textContent = route === map ? '← 返回图谱筛选' : '← 返回笔记筛选';
  back.hidden = false;
})();
