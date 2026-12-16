import React from "react";
import { createRoot } from "react-dom/client";
import { App } from "./app";

// The terminal mounts into <div id="mro-terminal" data-base="..."> - standalone (web/index.html) or embedded in a
// page of the website, where it picks up the host's colour tokens. data-base is where data/ and vendor/ live.
const host = document.getElementById("mro-terminal");
if (host) {
  host.classList.add("mro");
  createRoot(host).render(<App base={host.dataset.base || "./"} />);
}
