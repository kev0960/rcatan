import type { GameDriver, GameView } from "@rcatan/game";

async function unwrap<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export interface CheckpointList {
  runs: string[];
  default: string | null;
}

export async function listCheckpoints(): Promise<CheckpointList> {
  const res = await fetch("/checkpoints");
  return unwrap<CheckpointList>(res);
}

export async function newGame(opts: {
  human_seat?: number;
  seed?: number;
  checkpoint?: string;
}): Promise<GameView> {
  const res = await fetch("/games", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(opts),
  });
  return unwrap<GameView>(res);
}

/** Game views from the Python server, which also plays the bots. An empty
 * `checkpoint` lets the server pick its default. */
export function serverDriver(checkpoint: string): GameDriver {
  return {
    newGame: (opts) =>
      newGame({ ...opts, ...(checkpoint ? { checkpoint } : {}) }),
    act: (view, actionIndex) => postAction(view.game_id, actionIndex),
  };
}

export async function getGame(gameId: string): Promise<GameView> {
  const res = await fetch(`/games/${gameId}`);
  return unwrap<GameView>(res);
}

export async function postAction(
  gameId: string,
  actionIndex: number,
): Promise<GameView> {
  const res = await fetch(`/games/${gameId}/action`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ action_index: actionIndex }),
  });
  return unwrap<GameView>(res);
}

export interface TrainingRunSummary {
  name: string;
  timestamp: string;
  tag: string | null;
  /** When this log's invocation started (YYYYMMDD-HHMMSS): the resume time for a resumed run. The list is ordered by it. */
  started: string;
  has_train: boolean;
  /** checkpoints/<run>/config.json parsed; null for runs without one. */
  config: RunConfig | null;
  modified: number;
}

/** The fields of config.json the UI reads (see python/train/__main__.py). */
export interface RunConfig {
  network?: string;
  actor_layers?: number;
  advantage?: string;
  gae_lambda?: number;
  batch_size?: number;
  actor_passes?: number;
  critic_passes?: number;
  lr_decay?: string;
  [key: string]: unknown;
}

/** A metrics log by column name, in the log's column order. Every column has
 * one value per logged iteration, null where the log has no number. */
export type MetricsTable = Record<string, (number | null)[]>;

export interface TrainingRun {
  name: string;
  /** checkpoints/<run>/config.json verbatim; null for runs without one. */
  config: string | null;
  train: MetricsTable;
  validation: MetricsTable;
}

export async function listTrainingRuns(): Promise<TrainingRunSummary[]> {
  const res = await fetch("/training");
  return (await unwrap<{ runs: TrainingRunSummary[] }>(res)).runs;
}

export async function getTrainingRun(name: string): Promise<TrainingRun> {
  const res = await fetch(`/training/${encodeURIComponent(name)}`);
  return unwrap<TrainingRun>(res);
}
