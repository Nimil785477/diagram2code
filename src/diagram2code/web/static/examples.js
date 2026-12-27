// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* Pictures and a chart to try. Where the handwritten page comes from is in NOTICE.md. */

const EXAMPLES = [
  { file: "example-orders.png", title: "Order", about: "Colours, a database and a loop" },
  { file: "example-plant.png", title: "House plant", about: "Shadows, and no arrowheads" },
  { file: "example-sketch.png", title: "Pen sketch", about: "Uneven lines and letters" },
  { file: "example-paper.jpg", title: "Paper page", about: "Real handwriting. Some words need correcting" },
  {
    title: "Mermaid chart",
    about: "Starts from text",
    chart: `flowchart TD
    start([New visitor]) --> ask{Has an account?}
    ask -->|No| join[/Fill in the form/]
    ask -->|Yes| sign_in[Sign in]
    join --> mail[Confirm the email]
    mail -.-> sign_in
    sign_in --> right{Password right?}
    right -->|No| sign_in
    right -->|Yes| home([Show the start page])
    style start fill:#d5e8d4,stroke:#5d8f45
    style home fill:#d5e8d4,stroke:#5d8f45
    style ask fill:#fff2cc,stroke:#b8962e
    style right fill:#fff2cc,stroke:#b8962e
`,
  },
];

$("example-menu").replaceChildren(
  ...EXAMPLES.map(({ file, title, about, chart }) => {
    const button = document.createElement("button");
    button.type = "button";
    const sign = document.createElement(file ? "img" : "span");
    if (file) Object.assign(sign, { src: file, alt: "", loading: "lazy" });
    else Object.assign(sign, { className: "sign", textContent: "A --> B" });
    const name = document.createElement("strong");
    name.textContent = title;
    const more = document.createElement("span");
    more.textContent = about;
    button.append(sign, name, more);
    button.addEventListener("click", async () => {
      $("example-menu").hidePopover();
      if (chart) openChart(chart);
      else openPicture(await (await fetch(file)).blob(), true);
    });
    return button;
  }),
);
