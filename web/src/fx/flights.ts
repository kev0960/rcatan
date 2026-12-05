// Cards flying between the board and the player panels. Each card is a
// short-lived DOM node in a fixed overlay, animated with the Web Animations
// API and removed once it lands.

import { BOARD_HEIGHT, BOARD_WIDTH } from "../board/layout";

export interface Pt {
  x: number;
  y: number;
}

export const RESOURCE_GLYPHS: Record<string, string> = {
  brick: "🧱",
  lumber: "🌲",
  ore: "⛰️",
  grain: "🌾",
  wool: "🐑",
};

const CARD_COLORS: Record<string, string> = {
  brick: "#c0392b",
  lumber: "#1e8449",
  ore: "#7f8c8d",
  grain: "#f4c542",
  wool: "#a9dfbf",
  dev: "#6c3fb5",
  hidden: "#5b4636",
};

let layer: HTMLDivElement | null = null;

function fxLayer(): HTMLDivElement {
  if (!layer || !layer.isConnected) {
    layer = document.createElement("div");
    layer.className = "fx-layer";
    document.body.appendChild(layer);
  }
  return layer;
}

/** A point in board (SVG viewBox) coordinates, in viewport pixels. */
export function boardPoint(svg: SVGSVGElement | null, x: number, y: number): Pt | null {
  if (!svg) return null;
  const r = svg.getBoundingClientRect();
  return {
    x: r.left + (x * r.width) / BOARD_WIDTH,
    y: r.top + (y * r.height) / BOARD_HEIGHT,
  };
}

export function boardCenter(svg: SVGSVGElement | null): Pt | null {
  return boardPoint(svg, BOARD_WIDTH / 2, BOARD_HEIGHT / 2);
}

function seatEl(seat: number): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-seat="${seat}"]`);
}

/** A bank slot: a resource name, or "dev" for the development card deck. */
function bankEl(kind: string): HTMLElement | null {
  return document.querySelector<HTMLElement>(`[data-bank="${kind}"]`);
}

function middle(el: HTMLElement | null): Pt | null {
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
}

/** The middle of a player's panel. */
export function seatPoint(seat: number): Pt | null {
  return middle(seatEl(seat));
}

/** The bank's stack of `kind` cards. */
export function bankPoint(kind: string): Pt | null {
  return middle(bankEl(kind));
}

function bump(el: HTMLElement | null) {
  el?.animate(
    [
      { transform: "scale(1)" },
      { transform: "scale(1.025)", boxShadow: "0 0 0 3px rgba(255,200,0,0.5)" },
      { transform: "scale(1)" },
    ],
    { duration: 220, easing: "ease-out" },
  );
}

export interface FlightOpts {
  /** A resource name, "dev" for a development card or "hidden" for a back. */
  kind: string;
  delay?: number; // ms
  duration?: number; // ms
  /** Seat whose panel gets a little bump on arrival. */
  arriveSeat?: number;
  /** Bank slot that gets a little bump on arrival. */
  arriveBank?: string;
}

export function flyCard(from: Pt, to: Pt, opts: FlightOpts): void {
  const { kind, delay = 0, duration = 600, arriveSeat, arriveBank } = opts;
  const el = document.createElement("div");
  el.className = `fx-card fx-card-${kind}`;
  el.style.background = CARD_COLORS[kind] ?? CARD_COLORS.hidden;
  el.textContent =
    RESOURCE_GLYPHS[kind] ?? (kind === "dev" ? "★" : kind === "hidden" ? "?" : "");
  fxLayer().appendChild(el);

  // Arc upwards through a lifted midpoint, so crossing paths stay readable.
  const mx = (from.x + to.x) / 2;
  const my = Math.min(from.y, to.y) - 40 - Math.random() * 20;
  const tilt = (Math.random() - 0.5) * 30;
  const at = (p: Pt, s: number, r: number) =>
    `translate(${p.x - 11}px, ${p.y - 15}px) scale(${s}) rotate(${r}deg)`;
  const anim = el.animate(
    [
      { transform: at(from, 0.4, 0), opacity: 0 },
      { transform: at(from, 1.1, tilt / 2), opacity: 1, offset: 0.15 },
      { transform: at({ x: mx, y: my }, 1, tilt), opacity: 1, offset: 0.55 },
      { transform: at(to, 0.7, 0), opacity: 0.9 },
    ],
    { duration, delay, easing: "cubic-bezier(.45,.05,.4,1)", fill: "both" },
  );
  anim.finished
    .then(() => {
      if (arriveSeat !== undefined) bump(seatEl(arriveSeat));
      if (arriveBank !== undefined) bump(bankEl(arriveBank));
    })
    .catch(() => undefined)
    .finally(() => el.remove());
}
