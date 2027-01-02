import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { GamePage } from "@rcatan/game";
import { localDriver } from "./driver";
import { ONLINE_HASH, OnlinePage, roomFromHash } from "./online/OnlinePage";

/** `models/index.json`, written by `python -m train.export_onnx`. */
interface ModelIndex {
  default: string;
  models: Array<{ id: string; file: string; label?: string }>;
}

const INDEX_URL = new URL("models/index.json", document.baseURI).href;

function onHashChange(listener: () => void): () => void {
  window.addEventListener("hashchange", listener);
  return () => window.removeEventListener("hashchange", listener);
}

export default function App() {
  const room = roomFromHash(useSyncExternalStore(onHashChange, () => location.hash));
  const [index, setIndex] = useState<ModelIndex | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [modelId, setModelId] = useState<string>("");

  useEffect(() => {
    fetch(INDEX_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        return r.json() as Promise<ModelIndex>;
      })
      .then((idx) => {
        if (idx.models.length === 0) throw new Error("it lists no models");
        setIndex(idx);
        setModelId(idx.default);
      })
      .catch((e) => setLoadError(String(e instanceof Error ? e.message : e)));
  }, []);

  const model = index?.models.find((m) => m.id === modelId) ?? index?.models[0];
  const modelUrl = model && new URL(`models/${model.file}`, document.baseURI).href;
  const driver = useMemo(() => (modelUrl ? localDriver(modelUrl) : null), [modelUrl]);

  const modelSelect = index && model && index.models.length > 1 && (
    <label className="model-select">
      Opponent:
      <select value={model.id} onChange={(e) => setModelId(e.target.value)}>
        {index.models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label ?? m.id}
          </option>
        ))}
      </select>
    </label>
  );

  if (!index && !loadError) return null;
  // Only the host needs a bot, so friends can join without one.
  if (room !== undefined) {
    return <OnlinePage code={room} modelUrl={modelUrl ?? null} modelSelect={modelSelect} />;
  }
  if (loadError) {
    return (
      <div className="notice">
        <strong>No bot to play against.</strong> Couldn&apos;t load{" "}
        <code>models/index.json</code> ({loadError}). Export one with{" "}
        <code>uv run --group export python -m train.export_onnx &lt;run&gt;</code>{" "}
        from <code>python/</code>.
      </div>
    );
  }
  if (!model || !driver) return null;

  return (
    <GamePage
      key={model.id}
      driver={driver}
      controls={
        <>
          <button onClick={() => (location.hash = ONLINE_HASH)}>Play with friends</button>
          {modelSelect}
        </>
      }
    />
  );
}
