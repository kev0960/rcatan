import type { GameView } from "../types";
import type { StepMessage } from "./protocol";

/** Steps kept in the view. The replay queues each as it arrives, so this only
 * has to cover those that come in between two renders. */
const MAX_FRAMES = 60;

/** The view after a step, with its frame added to those to replay. */
export function applyStep(view: GameView, msg: StepMessage): GameView {
  const history = view.history ?? [];
  const frames = view.frames ?? [{ seq_end: history.length, state: view.state }];
  return {
    ...view,
    is_human_turn: msg.legal_actions.length > 0,
    finished: msg.finished,
    winner: msg.winner,
    state: msg.frame.state,
    legal_actions: msg.legal_actions,
    history: [...history, ...msg.entries],
    frames: [...frames, msg.frame].slice(-MAX_FRAMES),
  };
}
