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
      get: (object, key) => key === "arc" ? (...values) => { this.lastArc = values; } :
        object[key] || (() => {}),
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
    {name: "A", accuracy: .5, validation_accuracy: .6, test_accuracy: .5, parameters: 10, matrix: [[1,1,0], [0,1,1], [1,0,1]],
      predictions: [0,1,1,2,2,0]},
    {name: "B", accuracy: 1, parameters: 20, matrix: [[2,0,0], [0,2,0], [0,0,2]],
      predictions: [0,0,1,1,2,2]}
  ]
};
const template = fs.readFileSync(path.join(__dirname, "..", "templates", "shrec_viewer.html"), "utf8");
const html = template.replace("/*__SHREC_DATA__*/null", JSON.stringify(data));
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(script).runInContext(context);
const evaluate = code => vm.runInContext(code, context);
const aResult = evaluate("resultControls[0]");
const bResult = evaluate("resultControls[1]");
assert.strictEqual(aResult.row.children[2].textContent, "60.0%");
assert.strictEqual(aResult.row.children[4].textContent, "-10.0");
assert.strictEqual(bResult.row.children[3].textContent, "—");
const firstHeading = document.getElementById("metric-headings").children[0].children[0];
assert.match(firstHeading.title, /validation shapes/);
firstHeading.onclick();
assert.strictEqual(document.getElementById("metric-description").textContent, firstHeading.title);
bResult.assignA.onclick();
assert.strictEqual(document.getElementById("run-a").value, 1);
assert.strictEqual(bResult.assignA["aria-pressed"], true);
assert.strictEqual(evaluate("graphEdges.length"), 0);
aResult.assignB.onclick();
assert.strictEqual(document.getElementById("run-b").value, 0);
document.getElementById("run-a").onchange({target:{value:"0"}});
assert.strictEqual(aResult.assignA["aria-pressed"], true);
bResult.assignB.onclick();
assert.strictEqual(evaluate("graphEdges.length"), 3);
assert.strictEqual(evaluate("graphEdges.every(edge => edge.source < edge.target && edge.weight === .25 && edge.mistakes === 1)"), true);
assert.strictEqual(evaluate("edgeTargetLength(4) < edgeTargetLength(1)"), true);
assert.strictEqual(evaluate("edgeSpring({x:0,y:0},{x:300,y:0},4)[0] > edgeSpring({x:0,y:0},{x:300,y:0},1)[0]"), true);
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
assert.strictEqual(evaluate("draggedNode"), null);
assert.strictEqual(evaluate("edgeWidth(4) > edgeWidth(1)"), true);
evaluate(`
  nodes = [
    {x:100,y:100,vx:0,vy:0}, {x:300,y:100,vx:0,vy:0}, {x:500,y:400,vx:0,vy:0}
  ];
  drawGraph();
  graph.onpointerdown({clientX:200,clientY:100,pointerId:1});
  graph.onpointerup({clientX:200,clientY:100});
`);
assert.strictEqual(evaluate("selectedPair.join(',')"), "0,1");
assert.strictEqual(document.getElementById("gallery").children.length, 1);
assert.strictEqual(document.getElementById("gallery-title").textContent, "a \u2194 b");
evaluate("DATA.runs[0].matrix=[[1,4,0],[2,3,0],[0,0,5]]; normalizedA=normalize(DATA.runs[0].matrix); updateEdges()");
assert.strictEqual(evaluate("graphEdges.length"), 1);
assert.ok(Math.abs(evaluate("graphEdges[0].weight")-.6) < 1e-10);
assert.strictEqual(evaluate("componentOf[0] === componentOf[1] && componentOf[0] !== componentOf[2]"), true);
evaluate("for (let step=0; step<300; step++) animate()");
assert.strictEqual(evaluate(`
  Math.hypot(nodes[0].x-nodes[1].x,nodes[0].y-nodes[1].y) <
  Math.min(
    Math.hypot(nodes[0].x-nodes[2].x,nodes[0].y-nodes[2].y),
    Math.hypot(nodes[1].x-nodes[2].x,nodes[1].y-nodes[2].y)
  )
`), true, "connected nodes must settle closer together than the disconnected category");
assert.strictEqual(evaluate(`
  const pairDistance = () => Math.hypot(nodes[0].x-nodes[1].x,nodes[0].y-nodes[1].y);
  const restingDistance = pairDistance();
  graph.onpointerdown({clientX:nodes[1].x,clientY:nodes[1].y,pointerId:1});
  graph.onpointermove({clientX:625,clientY:460});
  graph.onpointerup({clientX:625,clientY:460});
  const stretchedDistance = pairDistance();
  for (let step=0; step<300; step++) animate();
  stretchedDistance > restingDistance + 100 &&
    Math.abs(pairDistance() - edgeTargetLength(6)*lengthScale) < 3 &&
    nodes.every(node => node.x > 40 && node.x < 600 && node.y > 40 && node.y < 460);
`), true, "released nodes should return to spring length inside the canvas");
const cloud = new Element("canvas");
context.cloud = cloud;
evaluate("pointCloud(cloud,[[1,0,0]])");
const initialX = cloud.lastArc[0];
cloud.onpointerdown({clientX:0,clientY:0,pointerId:1});
cloud.onpointermove({clientX:10,clientY:0});
assert.ok(cloud.lastArc[0] > initialX, "horizontal drag must use the corrected yaw direction");
document.getElementById("threshold").value = "70";
document.getElementById("threshold").oninput();
assert.strictEqual(evaluate("graphEdges.length"), 0);
console.log("Passed results table, run selection, normalization, linked galleries, spring recovery and rotation direction.");
