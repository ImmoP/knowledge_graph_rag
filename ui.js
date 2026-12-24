const main = document.querySelector('main');
const ask = document.querySelector('#ask form');
const backend = ask.elements.backend;
let preference = backend.dataset.default;
function configure() {
  const mode = ask.elements.mode.value;
  const fast = mode === 'standard';
  backend.value = fast ? 'local' : preference;
  backend.options[1].disabled = fast;
  const cloud = backend.value === 'cloud';
  const help = {
    standard: 'Direct answer from retrieved evidence. Fast uses Local only.',
    reason: 'Decompose complex questions, calculate and verify findings.',
    solve: 'Identify gaps and search arXiv. No publications acquired without approval.'
  };
  document.querySelector('#hint').textContent = help[mode] + (cloud ? ' Review each exact payload before sending.' : '');
  ask.querySelector('button').textContent = cloud ? 'Prepare for review' :
    {standard: 'Ask', reason: 'Reason', solve: 'Solve'}[mode];
  ask.dataset.pending = cloud ? 'Preparing the payload locally for review' :
    mode === 'solve' ? 'Solving and checking for gaps · no automatic acquisition' : 'Retrieving evidence and calling the local model';
}
ask.addEventListener('change', event => {
  if (event.target === backend) preference = backend.value;
  configure();
});
configure();

const sort = document.querySelector('#sort-papers');
if (sort) {
  const body = document.querySelector('#papers tbody');
  const rows = [...body.rows];
  function sortPapers() {
    const title = row => row.querySelector('strong').textContent;
    const date = row => row.querySelector('time')?.dateTime || '';
    const compare = {
      title: (a, b) => title(a).localeCompare(title(b)),
      date: (a, b) => date(b).localeCompare(date(a)),
      claims: (a, b) => b.dataset.claims - a.dataset.claims
    };
    rows.sort(compare[sort.value]);
    body.append(...rows);
  }
  sort.onchange = sortPapers;
  sortPapers();
}

const answer = document.querySelector('#answer');
const evidence = document.querySelector('#evidence');
if (evidence) {
  answer.before(evidence);
  const cards = [...evidence.querySelectorAll('.card')];
  const cited = new Set();
  let citedOnly;
  if (cards.length) {
    const summary = evidence.querySelector('summary');
    summary.textContent = `Evidence inspector (${cards.length} passages)`;
    const label = document.createElement('label');
    const spacing = document.createElement('input');
    spacing.type = 'checkbox';
    spacing.checked = true;
    spacing.className = 'spacing';
    label.append(spacing, ' Original spacing');
    summary.after(label);
  }
  for (const [i, link] of answer.querySelectorAll('a.cite[href^="#"]').entries()) {
    const card = document.getElementById(link.hash.slice(1));
    if (!card || !evidence.contains(card)) continue;
    if (!link.closest('.claim')) cited.add(card);
    link.id = `reference-${i}`;
    link.title = link.textContent;
    link.textContent = `[${cards.indexOf(card) + 1}]`;
    link.setAttribute('aria-label', `Evidence ${link.textContent}: ${link.title}`);
    link.addEventListener('click', () => {
      evidence.open = true;
      if (card.hidden) citedOnly.click();
      card.querySelector('.return').href = '#' + link.id;
      card.focus({preventScroll:true});
    });
    card.dataset.reference = link.id;
  }
  cards.forEach((card, i) => {
    card.tabIndex = -1;
    const back = document.createElement('a');
    back.className = 'return';
    back.href = '#' + (card.dataset.reference || 'answer');
    back.textContent = `[${i + 1}] ${cited.has(card) ? 'Back to citation' : 'Back to answer'}`;
    card.prepend(back);
  });
  if (cited.size && cited.size < cards.length) {
    const filter = document.createElement('label');
    citedOnly = document.createElement('input');
    citedOnly.type = 'checkbox';
    filter.append(citedOnly, ` Cited only (${cited.size})`);
    evidence.querySelector('summary').after(filter);
    citedOnly.onchange = () => cards.forEach(card => card.hidden = citedOnly.checked && !cited.has(card));
  }
}

function navigate() {
  const hash = location.hash.slice(1);
  const home = location.pathname === '/';
  const view = home && ['ask','papers','discovery','entities','stats','services'].includes(hash) ? hash : main.dataset.view;
  const approval = document.querySelector('#cloud-approval');
  const acquired = document.querySelector('#acquire-result');
  const groups = {
    ask: approval ? ['cloud-approval'] : acquired ? ['acquire-result'] : ['ask', answer ? 'answer' : 'recent'],
    papers: ['ingest','ingestion','papers'], entities: ['entities','results']
  };
  for (const section of main.querySelectorAll(':scope > section')) {
    section.hidden = !(groups[view] || [view]).includes(section.id);
  }
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#' + view || (view === 'claims' && !link.hash)) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (home && hash && hash === view) {
    main.focus({preventScroll:true});
    window.scrollTo(0, 0);
  }
}
navigate();
window.addEventListener('hashchange', navigate);

const batch = document.querySelector('[data-selected]');
if (batch) {
  const limit = batch.form.elements.limit;
  const update = () => batch.textContent = `Integrate ${Math.min(limit.value, batch.dataset.selected)} of ${batch.dataset.selected} selected`;
  limit.onchange = update;
  update();
}

const busy = document.querySelector('#busy');
let timer;
document.addEventListener('submit', event => {
  const form = event.target;
  const start = Date.now();
  const button = event.submitter || form.querySelector('button');
  button.disabled = true;
  button.dataset.busy = '';
  form.after(busy);
  busy.hidden = false;
  busy.textContent = form.dataset.pending || button.textContent + ' in progress';
  const elapsed = document.createElement('span');
  elapsed.setAttribute('aria-hidden', 'true');
  busy.append(elapsed);
  clearInterval(timer);
  timer = setInterval(() => elapsed.textContent = ` · ${Math.floor((Date.now() - start) / 1000)} s`, 1000);
});
window.addEventListener('pageshow', () => {
  clearInterval(timer);
  busy.hidden = true;
  for (const button of document.querySelectorAll('[data-busy]')) button.disabled = false;
  configure();
});
