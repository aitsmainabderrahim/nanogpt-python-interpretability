// This document is isolated by sandbox and CSP. Do not load any external modules.
const statusBox = document.getElementById("bv-status");
let failed = false;
const deadline = setTimeout(() => fallback("délai dépassé"), 8000);

function fallback(reason) {
    if (failed) return;
    failed = true;
    clearTimeout(deadline);
    console.warn("BertViz:", reason);
    statusBox.textContent = "BertViz indisponible · " + reason + " · Visualisation locale personnalisée";
    // Wait until the parser has finished, including any broken renderer scripts.
    setTimeout(() => {
        const doc = new DOMParser().parseFromString(localDocument, "text/html");
        const script = document.createElement("script");
        script.textContent = doc.querySelector("script").textContent;
        document.head.append(doc.querySelector("style"));
        document.body.replaceChildren(statusBox, ...doc.body.querySelectorAll("header, #heads, #readout, main"));
        document.body.append(script);
    }, 0);
}

window.addEventListener("error", () => fallback("erreur JavaScript"));
window.addEventListener("unhandledrejection", () => fallback("erreur asynchrone"));

window.requirejs = window.require = (deps, callback) => {
    const modules = new Map([["jquery", window.jQuery], ["d3", window.d3]]);
    if (deps.some(name => !modules.get(name))) {
        fallback("dépendance locale absente");
        return;
    }
    callback(...deps.map(name => modules.get(name)));
};
window.require.config = () => window.require;

function checkBertViz() {
    if (failed) return;
    const [kind, layers, heads, length] = expected;
    const svg = document.querySelector("#vis svg");
    const ready = svg && svg.querySelector("line") && (kind === "head"
        ? document.querySelectorAll("#layer option").length === layers &&
          svg.querySelectorAll(".headAttention").length === heads &&
          svg.querySelectorAll("text").length >= 2 * length
        : svg.querySelectorAll(".attn_background").length === layers * heads);
    if (!ready) return fallback("rendu SVG incomplet");
    clearTimeout(deadline);
    statusBox.textContent = "BertViz · Jesse Vig";
    statusBox.dataset.ready = kind;
}
