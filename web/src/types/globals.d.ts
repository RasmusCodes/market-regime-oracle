// Plotly is loaded as its official UMD build (plotly.js-cartesian-dist-min) and used through this minimal surface.
declare const Plotly: {
  react(el: HTMLElement, data: object[], layout: object, config?: object): Promise<unknown>;
  purge(el: HTMLElement): void;
  Plots: { resize(el: HTMLElement): void };
};
