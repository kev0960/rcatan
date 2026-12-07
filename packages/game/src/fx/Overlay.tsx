import { useEffect, useMemo, useState } from "react";
import { PLAYER_COLORS } from "../board/layout";
import type { DiceFx, ToastFx } from "./playback";

// Pip positions on a 3x3 grid (row-major cells 0..8) for faces 1..6.
const PIPS: Record<number, number[]> = {
  1: [4],
  2: [0, 8],
  3: [0, 4, 8],
  4: [0, 2, 6, 8],
  5: [0, 2, 4, 6, 8],
  6: [0, 2, 3, 5, 6, 8],
};

function Die({ value, className }: { value: number; className: string }) {
  return (
    <div className={`die ${className}`}>
      {Array.from({ length: 9 }, (_, i) => (
        <span key={i} className={PIPS[value].includes(i) ? "pip" : undefined} />
      ))}
    </div>
  );
}

/** Split a total into two plausible die faces. */
function splitTotal(total: number): [number, number] {
  const lo = Math.max(1, total - 6);
  const hi = Math.min(6, total - 1);
  const a = lo + Math.floor(Math.random() * (hi - lo + 1));
  return [a, total - a];
}

const roll = () => 1 + Math.floor(Math.random() * 6);

export function DiceOverlay({ dice, speed }: { dice: DiceFx; speed: number }) {
  const final = useMemo(() => splitTotal(dice.total), [dice.key, dice.total]);
  const [faces, setFaces] = useState<[number, number]>([roll(), roll()]);
  const [landed, setLanded] = useState(false);
  const [gone, setGone] = useState(false);

  useEffect(() => {
    setLanded(false);
    setGone(false);
    const tick = setInterval(() => setFaces([roll(), roll()]), 70 / speed);
    const stop = setTimeout(() => {
      clearInterval(tick);
      setFaces(final);
      setLanded(true);
    }, 600 / speed);
    const hide = setTimeout(() => setGone(true), 1450 / speed);
    return () => {
      clearInterval(tick);
      clearTimeout(stop);
      clearTimeout(hide);
    };
  }, [dice.key, final, speed]);

  if (gone) return null;
  const who = dice.mine ? "You" : `P${dice.seat}`;
  return (
    <div
      key={dice.key}
      className={`dice-overlay${landed ? " landed" : ""}${dice.total === 7 && landed ? " seven" : ""}`}
      style={{ ["--seat" as string]: PLAYER_COLORS[dice.seat] }}
    >
      <div className="dice-pair">
        <Die value={faces[0]} className="die-a" />
        <Die value={faces[1]} className="die-b" />
      </div>
      <div className="dice-caption">
        <span className="dot" style={{ background: PLAYER_COLORS[dice.seat] }} />
        {landed ? (
          <>
            {who} rolled <strong>{dice.total}</strong>
            {dice.total === 7 && " — robber!"}
          </>
        ) : (
          <>{dice.mine ? "Your turn" : `P${dice.seat}'s turn`}</>
        )}
      </div>
    </div>
  );
}

export function Toast({ toast }: { toast: ToastFx }) {
  const [visible, setVisible] = useState(true);
  useEffect(() => {
    setVisible(true);
    const t = setTimeout(() => setVisible(false), 1600);
    return () => clearTimeout(t);
  }, [toast.key]);
  if (!visible) return null;
  return (
    <div key={toast.key} className="fx-toast">
      <span className="dot" style={{ background: PLAYER_COLORS[toast.seat] }} />
      {toast.text}
    </div>
  );
}
