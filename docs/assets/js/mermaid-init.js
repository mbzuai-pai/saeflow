/* Render the architecture diagrams from a vendored mermaid.
 *
 * mkdocs-material fetches mermaid from unpkg at runtime, so on a doc site
 * served locally without internet the diagrams silently vanish -- and reading
 * this site locally is the intended path. mermaid.min.js is vendored beside
 * this file and sets globalThis.mermaid.
 *
 * The blocks carry class "mermaid-diagram", not "mermaid". Material's loader
 * claims the latter, and would render each block a second time: the source is
 * gone by then, so it parses the CSS of the SVG we just produced and swaps the
 * diagram for a syntax-error graphic.
 *
 * The wait matters: that bundle is several megabytes, and this script can run
 * before it has finished parsing. Rendering once and giving up leaves the page
 * with five empty boxes.
 *
 * mermaid stamps data-processed on what it renders, so material's own loader
 * is a no-op if it ever does succeed.
 */
(() => {
  const ready = () =>
    new Promise((resolve) => {
      if (globalThis.mermaid) return resolve(globalThis.mermaid);
      let waited = 0;
      const tick = setInterval(() => {
        if (globalThis.mermaid || (waited += 50) > 10000) {
          clearInterval(tick);
          resolve(globalThis.mermaid);
        }
      }, 50);
    });

  const render = async () => {
    const mermaid = await ready();
    if (!mermaid) return;
    const slate = document.body.getAttribute("data-md-color-scheme") === "slate";
    mermaid.initialize({
      startOnLoad: false,
      theme: slate ? "dark" : "default",
      // antiscript, not strict: strict drops the <br/> in labels and runs
      // every caption together with the title above it.
      securityLevel: "antiscript",
      flowchart: { useMaxWidth: true, htmlLabels: true },
    });
    // Render from the text we extract, rather than letting mermaid read the
    // node. superfences wraps the source in <code>, and mermaid's run() picks
    // up that wrapper along with the source and fails to parse it -- every
    // diagram comes out as a syntax-error graphic. textContent unwraps it.
    const pending = [...document.querySelectorAll(".mermaid-diagram")].filter(
      (node) => !node.hasAttribute("data-sf-rendered"),
    );
    for (const [index, node] of pending.entries()) {
      const source = node.textContent.trim();
      if (!source) continue;
      node.setAttribute("data-sf-rendered", "");
      try {
        const { svg } = await mermaid.render(`sf-diagram-${Date.now()}-${index}`, source);
        node.innerHTML = svg;
      } catch (error) {
        // Leave the source visible rather than replacing it with a bomb icon:
        // an unrendered diagram a reader can still read beats a broken one.
        node.textContent = source;
        console.error("mermaid failed to render a diagram", error);
      }
    }
  };

  // Render this page now. Subscribing alone is not enough: this script loads
  // after material's bundle, and document$ has usually emitted for the current
  // page by then, so a late subscriber hears nothing and the page stays blank.
  void render();

  // And again on each instant navigation, for the pages visited after this one.
  if (globalThis.document$ && typeof globalThis.document$.subscribe === "function") {
    globalThis.document$.subscribe(() => {
      void render();
    });
  }
})();
