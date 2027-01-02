// What an online room (play/worker) and its players' pages share.
export * from "./protocol";
export type { GameView } from "../types";
export { applyStep } from "./applyStep";
export { seatView, TableStep } from "./seatView";
