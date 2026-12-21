// Explicit TEST-ONLY host-profile preload. The pinned Pi package owns the
// dispatcher implementation; this file only activates it before the Worker.
const { configureHttpDispatcher } = await import(
  "./node_modules/@earendil-works/pi-coding-agent/dist/core/http-dispatcher.js"
);
configureHttpDispatcher();
