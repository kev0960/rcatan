// Replays the steps of one server response a step at a time, so bot moves
// (and the human's own) are visible instead of jumping straight to the end.
//
// The server sends `frames`: frames[0] is the board before the first step,
// and each later frame is the board after one step, with `seq_end` marking
// where that step's history entries end. For every step we pick an
// animation from its entries (dice roll, build, robber, card movements),
// show the frame, and wait a beat before the next one.

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { TILE_TO_NODE } from "../board/layout";
import type { Frame, FullState, GameView, HistoryEntry } from "../types";
import { bankPoint, boardCenter, flyCard, seatPoint } from "./flights";
import { sfx } from "./sound";

export type Speed = 1 | 2 | 4;

/** Board highlights for the step on screen. `key` changes every step. */
export interface BoardFx {
  key: number;
  newRoad?: number;
  newNode?: number;
  robberTile?: number;
  /** Tiles that just paid out on a roll. */
  producing?: number[];
  seat?: number;
}

export interface DiceFx {
  key: number;
  seat: number;
  total: number;
  mine: boolean;
}

export interface ToastFx {
  key: number;
  seat: number;
  text: string;
}

export interface Shown {
  state: FullState;
  historyLen: number;
  /** Who made the step on screen (the turn may already have passed on). */
  actor?: number;
}

const RESOURCES = ["brick", "lumber", "ore", "grain", "wool"] as const;


const DEV_CARD_NAMES: Record<string, string> = {
  play_knight: "Knight",
  play_road_building: "Road Building",
  play_year_of_plenty: "Year of Plenty",
  play_monopoly: "Monopoly",
  play_victory_point: "a Victory Point",
};

function shownOf(view: GameView): Shown {
  return { state: view.state, historyLen: view.history?.length ?? 0 };
}

let nextKey = 1;
const key = () => nextKey++;

export function usePlayback(
  view: GameView | null,
  svgRef: RefObject<SVGSVGElement | null>,
) {
  const [shown, setShown] = useState<Shown | null>(null);
  const [playing, setPlaying] = useState(false);
  const [boardFx, setBoardFx] = useState<BoardFx>({ key: 0 });
  const [dice, setDice] = useState<DiceFx | null>(null);
  const [toast, setToast] = useState<ToastFx | null>(null);
  const [speed, setSpeedState] = useState<Speed>(() => {
    const s = Number(localStorage.getItem("rcatan.speed"));
    return s === 2 || s === 4 ? s : 1;
  });
  const speedRef = useRef(speed);
  const runRef = useRef<{ cancelled: boolean } | null>(null);

  const setSpeed = useCallback((s: Speed) => {
    speedRef.current = s;
    setSpeedState(s);
    localStorage.setItem("rcatan.speed", String(s));
  }, []);

  useEffect(() => {
    if (!view) return;
    const run = { cancelled: false };
    runRef.current = run;
    const frames = view.frames;
    const history = view.history ?? [];
    if (!frames || frames.length < 2) {
      setShown(shownOf(view));
      setPlaying(false);
      return;
    }

    const wait = (ms: number) =>
      new Promise<void>((resolve) =>
        setTimeout(resolve, ms / speedRef.current),
      );
    const human = view.human_seat;
    const svg = () => svgRef.current;
    const dur = (ms: number) => ms / speedRef.current;
    const name = (seat: number) => (seat === human ? "You" : `P${seat}`);

    const showToast = (seat: number, text: string) =>
      setToast({ key: key(), seat, text });

    async function playStep(prev: Frame, next: Frame, entries: HistoryEntry[]) {
      const roll = entries.find((e) => e.dice !== undefined);
      const main = entries.find((e) => e.dice === undefined);
      const kind = main?.action.kind;
      const seat = main?.seat ?? roll!.seat;
      const mine = seat === human;
      const showNext = (actor: number) =>
        setShown({ state: next.state, historyLen: next.seq_end, actor });
      setShown((s) => (s ? { ...s, actor: seat } : s));
      const show = (fx: Omit<BoardFx, "key">) => {
        showNext(seat);
        setBoardFx({ key: key(), ...fx });
      };

      // 1. The step's own action.
      let shownYet = false;
      switch (kind) {
        case "build_road": {
          show({ newRoad: main!.action.road_id, seat });
          shownYet = true;
          sfx.road();
          flyCosts(prev.state, next.state, seat);
          await wait(mine ? 450 : 650);
          break;
        }
        case "build_settlement":
        case "build_city": {
          show({ newNode: main!.action.node_id, seat });
          shownYet = true;
          if (kind === "build_city") sfx.city();
          else sfx.settlement();
          flyCosts(prev.state, next.state, seat);
          // The second setup settlement pays out its neighbouring tiles.
          flyTransfers(prev.state, next.state, human, 250);
          await wait(mine ? 500 : 750);
          break;
        }
        case "move_robber": {
          show({ robberTile: main!.action.tile_id, seat });
          shownYet = true;
          sfx.robber();
          if (!mine) showToast(seat, `${name(seat)} moved the robber`);
          await wait(mine ? 450 : 700);
          break;
        }
        case "steal_card":
        case "discard_resource":
        case "maritime_trade":
        case "year_of_plenty_select":
        case "monopoly_select": {
          show({});
          shownYet = true;
          sfx.card();
          if (!mine && kind === "maritime_trade") showToast(seat, `${name(seat)}: ${main!.action.label}`);
          if (kind === "monopoly_select") showToast(seat, `${name(seat)}: ${main!.action.label}`);
          flyTransfers(prev.state, next.state, human);
          await wait(kind === "discard_resource" ? 300 : mine ? 400 : 650);
          break;
        }
        case "buy_dev_card": {
          show({});
          shownYet = true;
          sfx.card();
          if (!mine) showToast(seat, `${name(seat)} bought a development card`);
          flyCosts(prev.state, next.state, seat);
          const from = bankPoint("dev");
          const to = seatPoint(seat);
          if (from && to) {
            flyCard(from, to, { kind: "dev", delay: dur(150), duration: dur(600), arriveSeat: seat });
          }
          await wait(mine ? 450 : 700);
          break;
        }
        case "end_turn":
          // The roll that follows starts the next turn; nothing to show yet.
          await wait(mine ? 100 : 250);
          break;
        default:
          if (kind?.startsWith("play_")) {
            show({});
            shownYet = true;
            sfx.devCard();
            showToast(seat, `${name(seat)} played ${DEV_CARD_NAMES[kind] ?? kind}`);
            const from = seatPoint(seat);
            const to = boardCenter(svg());
            if (from && to) flyCard(from, to, { kind: "dev", duration: dur(550) });
            flyTransfers(prev.state, next.state, human);
            await wait(800);
          }
          break;
      }
      if (run.cancelled) return;

      // 2. A roll logged in the same step: the next turn starting (after
      //    end_turn or setup), or the roll after a pre-roll dev card.
      if (roll) {
        const rollerMine = roll.seat === human;
        if (kind === "end_turn" || kind === undefined || kind.startsWith("build")) {
          sfx.turn(rollerMine);
        }
        setShown((s) => (s ? { ...s, actor: roll.seat } : s));
        setDice({ key: key(), seat: roll.seat, total: roll.dice!, mine: rollerMine });
        sfx.dice();
        await wait(650);
        if (run.cancelled) return;
        sfx.diceLand();
        showNext(roll.seat);
        shownYet = true;
        setBoardFx({ key: key(), producing: flyProduction(prev.state, next.state, roll.dice!) });
        await wait(roll.dice === 7 ? 700 : 900);
        if (run.cancelled) return;
      }

      if (!shownYet) showNext(seat);
      announceAwards(prev.state, next.state);
    }

    // Resources a player paid go back to the bank.
    function flyCosts(prev: FullState, next: FullState, seat: number) {
      const from = seatPoint(seat);
      if (!from) return;
      let i = 0;
      for (const r of RESOURCES) {
        const to = bankPoint(r);
        if (!to) continue;
        const lost = prev.players[seat].cards[r] - next.players[seat].cards[r];
        for (let k = 0; k < lost; k++) {
          flyCard(from, to, {
            kind: r,
            delay: dur(i++ * 70),
            duration: dur(500),
            arriveBank: r,
          });
        }
      }
    }

    // Cards changing hands: losers' cards fly to gainers' panels (steal,
    // monopoly); the rest come from or go to their bank stack (trade,
    // discard, year of plenty, setup payouts). Cards moving between two
    // bots show only their back.
    function flyTransfers(
      prev: FullState,
      next: FullState,
      humanSeat: number,
      startDelay = 0,
    ) {
      let i = 0;
      for (const r of RESOURCES) {
        const bank = bankPoint(r);
        const losers: number[] = [];
        const gainers: number[] = [];
        next.players.forEach((p, seat) => {
          const d = p.cards[r] - prev.players[seat].cards[r];
          for (let k = 0; k < Math.abs(d); k++) (d < 0 ? losers : gainers).push(seat);
        });
        while (losers.length || gainers.length) {
          const fromSeat = losers.shift();
          const toSeat = gainers.shift();
          const from = fromSeat !== undefined ? seatPoint(fromSeat) : bank;
          const to = toSeat !== undefined ? seatPoint(toSeat) : bank;
          if (!from || !to) continue;
          const visible =
            fromSeat === undefined ||
            toSeat === undefined ||
            fromSeat === humanSeat ||
            toSeat === humanSeat;
          flyCard(from, to, {
            kind: visible ? r : "hidden",
            delay: dur(startDelay + i++ * 70),
            duration: dur(600),
            arriveSeat: toSeat,
            arriveBank: toSeat === undefined ? r : undefined,
          });
        }
      }
    }

    // After a roll, the bank pays each owner of a building on a producing
    // tile. Returns those tiles, to highlight. Payouts are capped by what
    // each hand actually gained: the bank skips a resource it can't cover.
    function flyProduction(prev: FullState, next: FullState, total: number): number[] {
      if (total === 7) return [];
      const owners = new Map<number, { player: number; n: number }>();
      for (const s of next.structures) {
        owners.set(s.node_id, { player: s.player, n: s.building === "city" ? 2 : 1 });
      }
      const left = next.players.map((p, seat) => {
        const gained: Record<string, number> = {};
        for (const r of RESOURCES) gained[r] = p.cards[r] - prev.players[seat].cards[r];
        return gained;
      });
      const producing: number[] = [];
      let i = 0;
      next.tiles.forEach((tile, t) => {
        if (tile.dice !== total || tile.has_robber || tile.resource === "desert") return;
        producing.push(t);
        const from = bankPoint(tile.resource);
        if (!from) return;
        for (const nodeId of TILE_TO_NODE[t]) {
          const o = owners.get(nodeId);
          if (!o) continue;
          const to = seatPoint(o.player);
          if (!to) continue;
          const n = Math.min(o.n, left[o.player][tile.resource]);
          left[o.player][tile.resource] -= n;
          for (let k = 0; k < n; k++) {
            flyCard(from, to, {
              kind: tile.resource,
              delay: dur(150 + i++ * 90),
              duration: dur(650),
              arriveSeat: o.player,
            });
          }
        }
      });
      if (i > 0) setTimeout(() => sfx.card(), dur(300));
      return producing;
    }

    function announceAwards(prev: FullState, next: FullState) {
      const road = next.longest_road?.player;
      if (road !== undefined && road !== prev.longest_road?.player) {
        sfx.fanfare();
        showToast(road, `${name(road)} took Longest Road!`);
      }
      const army = next.largest_army?.player;
      if (army !== undefined && army !== prev.largest_army?.player) {
        sfx.fanfare();
        showToast(army, `${name(army)} took Largest Army!`);
      }
    }

    setShown({ state: frames[0].state, historyLen: frames[0].seq_end });
    setPlaying(true);
    void (async () => {
      for (let i = 1; i < frames.length; i++) {
        if (run.cancelled) return;
        const entries = history.slice(frames[i - 1].seq_end, frames[i].seq_end);
        await playStep(frames[i - 1], frames[i], entries);
      }
      if (run.cancelled) return;
      finish(view, run);
      const botMoved = history
        .slice(frames[0].seq_end)
        .some((e) => e.seat !== human);
      if (view.is_human_turn && botMoved) {
        showToast(human, "Your turn");
      } else if (view.finished) {
        sfx.fanfare();
      }
    })();

    return () => {
      run.cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  function finish(v: GameView, run: { cancelled: boolean }) {
    run.cancelled = true;
    setShown(shownOf(v));
    setDice(null);
    setPlaying(false);
  }

  const skip = useCallback(() => {
    if (view && runRef.current) {
      finish(view, runRef.current);
      setBoardFx({ key: key() });
      setToast(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  return { shown, playing, boardFx, dice, toast, speed, setSpeed, skip };
}
