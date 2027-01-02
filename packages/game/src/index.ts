// The game screen shared by the internal tool (web/, server-backed) and the
// public in-browser client: board, panels, replay animations and sounds.
export { GamePage, type GameDriver, type GamePageProps } from "./GamePage";
export { GameScreen, type GameScreenProps } from "./GameScreen";
export { PLAYER_COLORS } from "./board/layout";
export type * from "./types";
