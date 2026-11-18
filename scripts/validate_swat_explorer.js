// Local smoke test for the generated self-contained explorer, without a browser dependency.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync('reports/swat/relationships/comprehensive/relationship_explorer.html', 'utf8');
assert(!/<script\s+src=/i.test(html));
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor() { this.value = ''; this.checked = false; this.children = []; this.innerHTML = ''; this.textContent = ''; }
  appendChild(child) { this.children.push(child); }
  replaceChildren(...children) { this.children = children; }
}
const elements = {};
const element = id => elements[id] ||= new Element();
element('metric').value = 'information_excess';
const context = vm.createContext({document: {getElementById: element, createElement: () => new Element()}, console});
vm.runInContext(script, context, {timeout: 10000});
assert.equal(vm.runInContext('DATA.length', context), 1275);
assert.equal(vm.runInContext('CARDS.length', context), 51);
assert.equal(vm.runInContext('CURVES.length', context), 301);
assert.equal(element('rows').children.length, 100);
assert.match(element('count').textContent, /^1275 pairs/);
element('node').value = 'FIT201';
element('type').value = 'sensor_sensor';
element('node').onchange();
assert.equal(element('rows').children.length, 24);
element('rows').children[0].onclick();
assert.match(element('curve').innerHTML, /<path /);
element('node').value = 'P603';
element('type').value = '';
element('node').onchange();
assert.equal(element('rows').children.length, 50);
assert.match(element('nodeinfo').textContent, /Constant in reference/);
assert(vm.runInContext("DATA.filter(r=>r.source==='P603'||r.target==='P603').every(r=>r.nmi===null)", context));
element('node').value = 'P501';
element('type').value = 'actuator_sensor';
element('metric').value = 'eta_squared';
element('node').onchange();
assert.equal(element('rows').children.length, 25);
element('rows').children[0].onclick();
assert.match(element('curve').innerHTML, /Dense curves apply/);
assert.equal(vm.runInContext("score({information_excess:-0.3}, 'information_excess')", context), -.3);
assert.equal(vm.runInContext("score({pearson:-0.8}, 'pearson')", context), .8);
element('node').value = '';
element('type').value = '';
element('metric').value = 'information_excess';
element('minimum').value = '0.2';
element('physical').checked = true;
element('minimum').onchange();
const expected = vm.runInContext('DATA.filter(r=>r.physical_catalogue_rows>0&&r.information_excess!==null&&r.information_excess>=0.2).length', context);
assert(element('count').textContent.startsWith(expected+' pairs'));
console.log('Explorer checks passed: 1,275 pairs, 51 variables, filters, constant channels, dense curves, categorical cases and signed control scores.');
