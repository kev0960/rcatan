import { useEffect, useState, type ReactNode } from "react";
import { GameScreen } from "./GameScreen";
import type { GameView } from "./types";

/** Where game views come from: the only thing that differs between the
 * server-backed internal tool and the in-browser client. Both calls return
 * the view once every bot move up to the human's next decision is made;
 * its `frames` drive the replay. */
export interface GameDriver {
  newGame(opts: { human_seat?: number }): Promise<GameView>;
  act(view: GameView, actionIndex: number): Promise<GameView>;
}

export interface GamePageProps {
  driver: GameDriver;
  title?: string;
  /** Extra header controls, before the new-game buttons. */
  controls?: ReactNode;
  showBotHints?: boolean;
  showDebug?: boolean;
}

/** One human against bots: a game starts right away. */
export function GamePage({ driver, controls, ...screen }: GamePageProps) {
  const [view, setView] = useState<GameView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function start(seat?: number) {
    setBusy(true);
    setError(null);
    try {
      const v = await driver.newGame(
        seat !== undefined ? { human_seat: seat } : {},
      );
      setView(v);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function act(idx: number) {
    if (!view || busy) return;
    setBusy(true);
    setError(null);
    try {
      setView(await driver.act(view, idx));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  async function sendOffer(idx: number) {
    const initiate = view?.legal_actions.find((a) => a.kind === "initiate_trade");
    if (!view || !initiate || busy) return;
    setBusy(true);
    setError(null);
    let v = view;
    try {
      v = await driver.act(v, initiate.index);
      v = await driver.act(v, idx);
    } catch (e) {
      setError(String(e));
    } finally {
      // If only the first step went through, show where that left the game.
      setView(v);
      setBusy(false);
    }
  }

  // Auto-start a game on first load.
  useEffect(() => {
    if (!view) start();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <GameScreen
      {...screen}
      view={view}
      error={error}
      busy={busy}
      onAct={act}
      onOffer={sendOffer}
      controls={
        <>
          {controls}
          <button onClick={() => start()} disabled={busy}>
            New game (random seat)
          </button>
          {[0, 1, 2, 3].map((s) => (
            <button key={s} onClick={() => start(s)} disabled={busy}>
              New as P{s}
            </button>
          ))}
        </>
      }
    />
  );
}
