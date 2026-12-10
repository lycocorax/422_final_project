// Exercise linked viewer interactions without external browser dependencies.
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const path = require("path");

class Element {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.value = "";
    this.style = {};
    this.clientWidth = 640;
  }
  append(element) { this.children.push(element); }
  replaceChildren() { this.children = []; }
  setAttribute(name, value) { this[name] = value; }
  getContext() {
    return new Proxy({}, {
      get: (object, key) => object[key] || (() => {}),
      set: (object, key, value) => { object[key] = value; return true; }
    });
  }
  getBoundingClientRect() { return {left: 0, top: 0, width: 640, height: 500}; }
  setPointerCapture() {}
}
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element("div"));
    return elements.get(id);
  },
  createElement: tag => new Element(tag),
  body: new Element("body")
};
document.getElementById("threshold").value = "5";
document.getElementById("edge-limit").value = "60";
document.getElementById("gallery-match").value = "a";
const context = vm.createContext({
  document,
  window: {devicePixelRatio: 1, addEventListener() {}},
  requestAnimationFrame() {}
});
const data = {
  classes: ["a", "b", "c"], split: "test", cache: "synthetic", point_count: 1024,
  objects: Array.from({length: 6}, (_, i) => ({
    id: "shape" + i, label: Math.floor(i / 2), points: [[0,0,0], [1,0,0], [0,1,0]]
  })),
  runs: [
    {name: "A", accuracy: .5, parameters: 10, matrix: [[1,1,0], [0,1,1], [1,0,1]],
      predictions: [0,1,1,2,2,0]},
    {name: "B", accuracy: 1, parameters: 20, matrix: [[2,0,0], [0,2,0], [0,0,2]],
      predictions: [0,0,1,1,2,2]}
  ]
};
const template = fs.readFileSync(path.join(__dirname, "..", "shrec_viewer.html"), "utf8");
const html = template.replace("/*__SHREC_DATA__*/null", JSON.stringify(data));
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script).runInContext(context);
const evaluate = code => vm.runInContext(code, context);
assert.strictEqual(evaluate("graphEdges.length"), 3);
assert.strictEqual(evaluate("normalize([[1,1],[0,0]])[0][0]"), .5);
assert.strictEqual(evaluate("normalize([[1,1],[0,0]])[1][0]"), 0);
document.getElementById("difference-mode").onclick();
assert.strictEqual(evaluate("difference"), true);
evaluate("selectClass(0,1)");
assert.strictEqual(document.getElementById("gallery").children.length, 1);
assert.strictEqual(document.getElementById("gallery-title").textContent, "a \u2192 b");
document.getElementById("gallery-match").value = "b";
document.getElementById("gallery-match").onchange();
assert.strictEqual(document.getElementById("gallery").children.length, 0);
document.getElementById("gallery-match").value = "either";
document.getElementById("gallery-match").onchange();
assert.strictEqual(document.getElementById("gallery").children.length, 1);
document.getElementById("clear-filter").onclick();
assert.strictEqual(document.getElementById("gallery").children.length, 2);
evaluate(`
  const clicked = nodes[1];
  graph.onpointerdown({clientX: clicked.x, clientY: clicked.y, pointerId: 1});
  graph.onpointerup({clientX: clicked.x, clientY: clicked.y});
`);
assert.strictEqual(evaluate("selectedClass"), 1);
evaluate(`
  const oldX = nodes[1].x;
  graph.onpointerdown({clientX: nodes[1].x, clientY: nodes[1].y, pointerId: 1});
  graph.onpointermove({clientX: oldX + 25, clientY: nodes[1].y});
  graph.onpointerup({clientX: oldX + 25, clientY: nodes[1].y});
`);
assert.strictEqual(evaluate("nodes[1].fixed"), true);
document.getElementById("threshold").value = "60";
document.getElementById("threshold").oninput();
assert.strictEqual(evaluate("graphEdges.length"), 0);
console.log("Passed viewer normalization, difference mode, gallery filtering, node selection, dragging and thresholds.");
