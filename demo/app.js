const models = {
  base: { correctness: "Incorrect", step: "Step 2", type: "Algebra", evidence: "Student incorrectly evaluates the antiderivative at the bounds, leading to an incorrect final answer.", feedback: "The student correctly sets up the improper integral as a limit but incorrectly evaluates the antiderivative at the bounds. The correct antiderivative is -1/x, so the evaluation should be [-1/b - (-1/1)] = -1/b + 1, which approaches 1 as b → ∞.", confidence: "95%" },
  q05: { correctness: "Incorrect", step: "Step 1", type: "Bounds", evidence: "Student step 1 contains the first mathematical error.", feedback: "The lower limit contributes +1, so the value is -1 + 1 = 0. The integral diverges.", confidence: "90%" },
  v6: { correctness: "Incorrect", step: "Step 1", type: "Bounds", evidence: "Student step 1 contains the first mathematical error.", feedback: "The lower limit contributes +1, not -1: lim(b→∞)(-1/b + 1) = 1.", confidence: "90%" },
  q07: { correctness: "Incorrect", step: "Step 1", type: "Bounds", evidence: "Student step 1 contains the first mathematical error.", feedback: "The lower limit contributes +1, so the value is -1 + 1 = 0. The integral diverges.", confidence: "90%" },
  pbase: { correctness: "Incorrect", step: "Step 2", type: "Algebra", evidence: "The student incorrectly evaluated the antiderivative at the upper limit, leading to an incorrect final answer.", feedback: "The student made an algebraic error in the evaluation of the antiderivative at the upper limit. The correct antiderivative evaluated at b should be -1/b + 1, not -1/b - 1.", confidence: "100%" },
  p05: { correctness: "Incorrect", step: "Step 2", type: "Bounds", evidence: "Student step 2 contains the first mathematical error.", feedback: "The lower limit must be included: -1/b + 1 = 1 - 1/b, and as b → ∞, 1 - 1/b → 1.", confidence: "90%" },
  p06: { correctness: "Incorrect", step: "Step 2", type: "Bounds", evidence: "Student step 2 contains the first mathematical error.", feedback: "The lower limit must be subtracted last: -1/b - (-1) = 1 - 1/b. As b → ∞, 1 - 1/b → 1.", confidence: "90%" },
  phi: { correctness: "Incorrect", step: "Step 1", type: "Bounds", evidence: "Student step 1 contains the first mathematical error.", feedback: "The lower limit must be included: -1/b + 1 = 1.", confidence: "90%" }
};
const tabs = [...document.querySelectorAll('.model-tabs [role="tab"]')];
const panel = document.querySelector('#model-panel');
function render(tab) {
  const model = models[tab.dataset.model];
  const output = {
    overall_correctness: model.correctness.toLowerCase().replaceAll(' ', '_'),
    first_error_step: Number(model.step.replace('Step ', '')),
    error_taxonomy: model.type.toLowerCase(),
    evidence: model.evidence,
    grader_feedback: model.feedback,
    confidence: Number.parseFloat(model.confidence) / 100
  };
  const pre = document.createElement('pre');
  pre.className = 'json-output';
  const code = document.createElement('code');
  code.textContent = JSON.stringify(output, null, 2);
  pre.append(code);
  panel.replaceChildren(pre);
  tabs.forEach(t => { const active = t === tab; t.setAttribute('aria-selected', String(active)); t.tabIndex = active ? 0 : -1; });
  panel.setAttribute('aria-labelledby', tab.id);
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => render(tab));
  tab.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
    tabs[next].focus(); render(tabs[next]);
  });
});
render(tabs[0]);

const pageLinks = [...document.querySelectorAll('[data-page-link]')];
function showPage() {
  const requested = location.hash.slice(1);
  const page = pageLinks.some(link => link.dataset.pageLink === requested) ? requested : 'home';
  document.querySelectorAll('.page').forEach(section => { section.hidden = section.id !== page; });
  pageLinks.forEach(link => {
    if (link.dataset.pageLink === page) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('hashchange', showPage);
showPage();
