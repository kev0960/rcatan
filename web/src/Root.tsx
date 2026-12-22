import { useEffect, useState } from "react";
import App from "./App";
import TopNav, { type Page } from "./TopNav";
import TrainingPage from "./training/TrainingPage";

// Hash-based routing: `/training` is already an API path proxied to the server,
// so pages live under `#/...` instead.

function pageFromHash(): Page {
  return window.location.hash.startsWith("#/training") ? "training" : "play";
}

export default function Root() {
  const [page, setPage] = useState<Page>(pageFromHash);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <>
      <TopNav page={page} className={page === "play" ? "above-game" : undefined} />
      {page === "play" ? <App /> : <TrainingPage />}
    </>
  );
}
