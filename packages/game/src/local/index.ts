// The game logic without the UI: runs in a Web Worker in play/, next to the
// WebAssembly engine and the ONNX bot.
export { LocalSession, type EngineLike, type Policy } from "./session";
export { decodeAction, NUM_ACTIONS } from "./actions";
