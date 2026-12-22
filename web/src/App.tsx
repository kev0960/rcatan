import { useEffect, useMemo, useState } from "react";
import { GamePage } from "@rcatan/game";
import TopNav from "./TopNav";
import { listCheckpoints, serverDriver } from "./api";

/** The shared game screen, played against the Python server, with the
 * internal extras: a checkpoint picker, the bot's suggestions and debug
 * labels. */
export default function App() {
  const [runs, setRuns] = useState<string[]>([]);
  // "" means "let the server pick the latest checkpoint".
  const [checkpoint, setCheckpoint] = useState<string>("");
  const driver = useMemo(() => serverDriver(checkpoint), [checkpoint]);

  useEffect(() => {
    listCheckpoints()
      .then((c) => setRuns(c.runs))
      .catch(() => setRuns([]));
  }, []);

  return (
    <GamePage
      driver={driver}
      showBotHints
      showDebug
      controls={
        <>
          <TopNav page="play" className="in-menu" />
          <label className="checkpoint-select">
            bot:
            <select
              value={checkpoint}
              onChange={(e) => setCheckpoint(e.target.value)}
            >
              <option value="">latest</option>
              {runs.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>
        </>
      }
    />
  );
}
