import { useEffect, useRef, useState, type ReactNode } from "react";
import { Board } from "./board/Board";
import { PLAYER_COLORS } from "./board/layout";
import { RESOURCE_GLYPHS } from "./fx/flights";
import { bankTrades } from "./bankTrade";
import { DiceOverlay, Toast } from "./fx/Overlay";
import { usePlayback, type Speed } from "./fx/playback";
import { isMuted, setMuted } from "./fx/sound";
import { replayPhaseText, yourPhaseText } from "./phase";
import { offersAfterInitiate, ownTradeOffer, type TradeAnswer } from "./trade";
import { tradeOptions, type TradeDraft } from "./tradeDraft";
import type {
  DecodedAction,
  DevCardKind,
  FullState,
  GameView,
  PlayerInfo,
} from "./types";
import "./game.css";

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
  /** The bot's top picks for the human, in a panel and outlined on the
   * board. */
  showBotHints?: boolean;
  /** Show the engine phase and its details above the board. */
  showDebug?: boolean;
}

const NON_BOARD_KINDS = new Set([
  "roll_dice",
  "discard_resource",
  "steal_card",
  "end_turn",
  "buy_dev_card",
  "play_knight",
  "play_victory_point",
  "play_road_building",
  "play_year_of_plenty",
  "play_monopoly",
  "year_of_plenty_select",
  "monopoly_select",
  "broadcast_trade_offer",
  "accept_trade",
  "reject_trade",
  "select_trade_partner",
]);

// Kinds with at most one legal instance — render as a single inline button
// instead of a labelled group with one button inside.
const SINGLE_BUTTON_KINDS = new Set([
  "roll_dice",
  "end_turn",
  "buy_dev_card",
  "play_knight",
  "play_victory_point",
  "play_road_building",
  "play_year_of_plenty",
  "play_monopoly",
  "accept_trade",
  "reject_trade",
]);

function isBoardAction(a: DecodedAction): boolean {
  return (
    a.kind === "build_road" ||
    a.kind === "build_settlement" ||
    a.kind === "build_city" ||
    a.kind === "move_robber"
  );
}

function PhaseLabel({ state }: { state: FullState }) {
  const detail = state.phase_data ? ` ${JSON.stringify(state.phase_data)}` : "";
  return (
    <span className="phase-debug">
      <strong>phase:</strong> {state.phase}
      {detail}
    </span>
  );
}

function WinnerBanner({ view }: { view: GameView }) {
  const winner = view.winner;
  const youWon = winner !== null && winner === view.human_seat;
  const p = winner !== null ? view.state.players[winner] : undefined;
  return (
    <div className={`winner-banner${youWon ? " you" : ""}`}>
      <span className="trophy">🏆</span>
      <div>
        <div className="winner-title">
          {winner === null
            ? "Game over"
            : youWon
              ? "You won!"
              : `P${winner} wins`}
        </div>
        {p && (
          <div className="winner-sub">
            <span
              className="dot"
              style={{ background: PLAYER_COLORS[p.id] }}
            />
            P{p.id} reached {p.vp} VP
            {youWon ? "" : ` · you finished with ${view.state.players[view.human_seat].vp} VP`}
          </div>
        )}
      </div>
    </div>
  );
}

const DEV_CARD_INFO: { kind: DevCardKind; glyph: string; name: string }[] = [
  { kind: "knight", glyph: "⚔️", name: "Knight" },
  { kind: "victory_point", glyph: "⭐", name: "Victory Point" },
  { kind: "road_building", glyph: "🛣️", name: "Road Building" },
  { kind: "year_of_plenty", glyph: "🎁", name: "Year of Plenty" },
  { kind: "monopoly", glyph: "💰", name: "Monopoly" },
];

/** Dev cards by kind. Ones bought this turn are marked "new": they can't be
 * played until the next turn. */
function DevHand({ p }: { p: PlayerInfo }) {
  if (!p.dev_hand && !p.dev_bought) return null;
  const chips = DEV_CARD_INFO.flatMap(({ kind, glyph, name }) => {
    const held = p.dev_hand?.[kind] ?? 0;
    const fresh = p.dev_bought?.[kind] ?? 0;
    const out = [];
    if (held > 0) {
      out.push(
        <span key={kind} className="dev-chip" title={name}>
          {glyph} {name}
          {held > 1 && ` ×${held}`}
        </span>,
      );
    }
    if (fresh > 0) {
      out.push(
        <span
          key={`${kind}-new-${fresh}`}
          className="dev-chip dev-chip-new"
          title={`${name}: bought this turn, playable from your next turn`}
        >
          {glyph} {name}
          {fresh > 1 && ` ×${fresh}`}
          <span className="dev-new">new</span>
        </span>,
      );
    }
    return out;
  });
  if (chips.length === 0) return null;
  return <div className="dev-hand">{chips}</div>;
}

function PlayersPanel({
  view,
  state,
  playing,
  current,
}: {
  view: GameView;
  state: FullState;
  playing: boolean;
  current: number;
}) {
  const finished = view.finished && !playing;
  return (
    <div className="players">
      {state.players.map((p) => {
        const totalCards =
          p.cards.brick +
          p.cards.lumber +
          p.cards.ore +
          p.cards.grain +
          p.cards.wool;
        const isWinner = finished && view.winner === p.id;
        const isCurrent = !finished && current === p.id;
        const isHuman = view.human_seat === p.id;
        const hasLongestRoad = state.longest_road?.player === p.id;
        const hasLargestArmy = state.largest_army?.player === p.id;
        // VP cards that aren't public: the human's own, and everyone's once
        // the game has visibly ended. Not before: the replay of the winning
        // step already shows the finished board, which isn't masked.
        const vp = isHuman || finished ? p.vp : (p.public_vp ?? p.vp);
        const hiddenVp = vp - (p.public_vp ?? vp);
        return (
          <div
            key={p.id}
            data-seat={p.id}
            className={`player${isCurrent ? " current" : ""}${isWinner ? " winner" : ""}`}
            style={{ borderLeft: `6px solid ${PLAYER_COLORS[p.id]}` }}
          >
            <div className="player-header">
              <strong>P{p.id}</strong>
              {isHuman && <span className="badge">you</span>}
              {isCurrent && <span className="badge current-badge">turn</span>}
              {isWinner && <span className="badge winner-badge">🏆 winner</span>}
              <span
                className="vp"
                title={
                  hiddenVp > 0
                    ? `${p.public_vp} public + ${hiddenVp} from VP cards`
                    : undefined
                }
              >
                {vp} VP
                {hiddenVp > 0 && <span className="vp-hidden"> ({hiddenVp}★)</span>}
              </span>
            </div>
            {(hasLongestRoad || hasLargestArmy) && (
              <div className="awards">
                {hasLongestRoad && (
                  <span className="award" title="Longest road: +2 VP">
                    🛣️ Longest road · {state.longest_road!.length}
                  </span>
                )}
                {hasLargestArmy && (
                  <span className="award" title="Largest army: +2 VP">
                    ⚔️ Largest army · {state.largest_army!.knights}
                  </span>
                )}
              </div>
            )}
            <div className="player-stats">
              <span title="longest continuous road">
                road {p.road_length ?? 0}
              </span>
              <span title="knights played">knights {p.knights_played ?? 0}</span>
              <span title="development cards held">dev {p.dev_cards ?? 0}</span>
            </div>
            <div className="cards">
              {isHuman ? (
                <>
                  <span title="brick">🧱 {p.cards.brick}</span>
                  <span title="lumber">🌲 {p.cards.lumber}</span>
                  <span title="ore">⛰️ {p.cards.ore}</span>
                  <span title="grain">🌾 {p.cards.grain}</span>
                  <span title="wool">🐑 {p.cards.wool}</span>
                </>
              ) : (
                <span key={totalCards} className="card-count">
                  cards: {totalCards}
                </span>
              )}
            </div>
            {(isHuman || finished) && <DevHand p={p} />}
          </div>
        );
      })}
    </div>
  );
}

const BANK_RESOURCES = ["brick", "lumber", "ore", "grain", "wool"] as const;
const CARDS_PER_RESOURCE = 19;

/** Cards left in the bank, and the development card deck. Card flights
 * (fx/flights.ts) find each stack by its `data-bank` attribute. */
function BankPanel({ state }: { state: FullState }) {
  // Resource cards are never created or destroyed, so a server that doesn't
  // send the bank yet still gives it away: whatever no player holds.
  const count = (r: (typeof BANK_RESOURCES)[number]) =>
    state.bank?.[r] ??
    CARDS_PER_RESOURCE - state.players.reduce((n, p) => n + p.cards[r], 0);
  const stacks = [
    ...BANK_RESOURCES.map((r) => ({
      kind: r,
      label: r,
      glyph: RESOURCE_GLYPHS[r],
      n: count(r) as number | undefined,
    })),
    { kind: "dev", label: "dev cards", glyph: "★", n: state.dev_cards_left },
  ];
  return (
    <div className="bank">
      <h4>Bank</h4>
      <div className="bank-stacks">
        {stacks.map(({ kind, label, glyph, n }) => (
          <div
            key={kind}
            data-bank={kind}
            className={`bank-stack${n === 0 ? " empty" : n !== undefined && n <= 3 ? " low" : ""}`}
            title={`${n ?? "?"} ${label} left`}
          >
            <div className={`bank-card bank-card-${kind}`}>{glyph}</div>
            <span key={n} className="bank-count">
              {n ?? "?"}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

type ResourceCounts = Partial<Record<string, number>>;

/** A row of resource cards, one per kind, with a count badge. */
function TradeCards({ counts }: { counts: ResourceCounts }) {
  const kinds = BANK_RESOURCES.filter((r) => (counts[r] ?? 0) > 0);
  if (kinds.length === 0) return <span className="trade-nothing">nothing</span>;
  return (
    <div className="trade-cards">
      {kinds.map((r) => (
        <div key={r} className={`trade-card bank-card-${r}`} title={`${counts[r]} ${r}`}>
          {RESOURCE_GLYPHS[r]}
          <span className="trade-card-n">{counts[r]}</span>
        </div>
      ))}
    </div>
  );
}

type BankResource = (typeof BANK_RESOURCES)[number];

/** One side of a trade being composed: the picked cards, and a button per
 * resource to pick from. */
function TradeSide({
  giving,
  hint,
  picks,
  busy,
  canPick,
  onPick,
  onRemove,
  amount,
}: {
  giving: boolean;
  /** Shown until something is picked. */
  hint: string;
  picks: BankResource[];
  busy: boolean;
  canPick: (r: BankResource) => boolean;
  onPick: (r: BankResource) => void;
  onRemove: (i: number) => void;
  /** Cards a single pick stands for, when that isn't always one. */
  amount?: (r: BankResource) => number | undefined;
}) {
  const label = giving ? "You give" : "You get";
  const name = (r: BankResource) => {
    const n = amount?.(r);
    return n ? `${n} ${r}` : r;
  };
  return (
    <div role="group" aria-label={label} className="trade-picker">
      <div className={`trade-row ${giving ? "give" : "get"}`}>
        <span className="trade-arrow" aria-hidden>{giving ? "⬆" : "⬇"}</span>
        <strong>{label}</strong>
        <div className="trade-picks" aria-live="polite">
          {!picks.length && hint}
          {picks.map((r, i) => (
            <button
              key={i}
              disabled={busy}
              aria-label={`Remove ${name(r)} from ${label}`}
              onClick={() => onRemove(i)}
            >
              {RESOURCE_GLYPHS[r]} {name(r)} <span aria-hidden>×</span>
            </button>
          ))}
        </div>
      </div>
      <div className="trade-choices">
        {BANK_RESOURCES.map((r) => (
          <button key={r} disabled={busy || !canPick(r)} onClick={() => onPick(r)}>
            <span className={`bank-card-${r}`} aria-hidden>{RESOURCE_GLYPHS[r]}</span>
            {name(r)}
          </button>
        ))}
      </div>
    </div>
  );
}

/** The bottom of a trade composer. Until a trade is complete, `label` says
 * what is still missing. */
function TradeFooter({
  label,
  ready,
  busy,
  onSend,
  onCancel,
}: {
  label: string;
  ready: boolean;
  busy: boolean;
  onSend: () => void;
  onCancel?: () => void;
}) {
  return (
    <div className="trade-footer">
      {onCancel && (
        <button className="trade-back" disabled={busy} onClick={onCancel}>
          Cancel
        </button>
      )}
      <button
        className="trade-send"
        aria-live="polite"
        disabled={busy || !ready}
        onClick={onSend}
      >
        {label}
      </button>
    </div>
  );
}

/** Trade with the bank or a port: one resource for one card of another, at
 * the player's best rate. */
function BankTradeComposer({
  legal,
  seat,
  busy,
  onPick,
  onClose,
}: {
  legal: DecodedAction[];
  seat: number;
  busy: boolean;
  onPick: (idx: number) => void;
  onClose: () => void;
}) {
  const trades = bankTrades(legal);
  const [give, setGive] = useState<BankResource | null>(
    // Nothing to choose when only one resource can be traded in.
    trades.size === 1 ? ([...trades.keys()][0] as BankResource) : null,
  );
  const [want, setWant] = useState<BankResource | null>(null);
  const composer = useRef<HTMLElement>(null);
  useEffect(() => {
    composer.current?.focus({ preventScroll: true });
    composer.current?.scrollIntoView({ block: "nearest" });
  }, []);

  const match = give && want ? trades.get(give)?.get(want) : undefined;
  return (
    <section
      ref={composer}
      tabIndex={-1}
      className="trade-offer trade-composer"
      aria-label="Trade with the bank"
    >
      <div className="trade-offer-title">
        <span className="dot" style={{ background: PLAYER_COLORS[seat] }} />
        Trade with the bank
      </div>
      <TradeSide
        giving
        hint="Pick a resource"
        picks={give ? [give] : []}
        busy={busy}
        canPick={(r) => r !== give && trades.has(r)}
        onPick={(r) => {
          setGive(r);
          if (want === r) setWant(null);
        }}
        onRemove={() => setGive(null)}
        amount={(r) => trades.get(r)?.values().next().value?.give_amount}
      />
      <TradeSide
        giving={false}
        hint="Pick 1 card"
        picks={want ? [want] : []}
        busy={busy}
        canPick={(r) =>
          r !== want &&
          (give ? !!trades.get(give)?.has(r) : [...trades.values()].some((w) => w.has(r)))
        }
        onPick={setWant}
        onRemove={() => setWant(null)}
      />
      <TradeFooter
        label={match?.label ?? (give ? "Pick a card to get" : "Pick a resource to give")}
        ready={!!match}
        busy={busy}
        onSend={() => match && onPick(match.index)}
        onCancel={onClose}
      />
    </section>
  );
}

const EMPTY_TRADE: TradeDraft = { gives: [], wants: [] };

function TradeComposer({
  offers,
  seat,
  busy,
  onPick,
  onClose,
}: {
  offers: DecodedAction[];
  seat: number;
  busy: boolean;
  onPick: (idx: number) => void;
  /** Absent once the engine has started the trade: there's no way back. */
  onClose?: () => void;
}) {
  const [draft, setDraft] = useState(EMPTY_TRADE);
  const composer = useRef<HTMLElement>(null);
  useEffect(() => {
    composer.current?.focus({ preventScroll: true });
    composer.current?.scrollIntoView({ block: "nearest" });
  }, []);

  const { allowsPair, canAdd, match } = tradeOptions(offers, draft);
  const { gives, wants } = draft;
  return (
    <section
      ref={composer}
      tabIndex={-1}
      className="trade-offer trade-composer"
      aria-label="Offer a trade"
    >
      <div className="trade-offer-title">
        <span className="dot" style={{ background: PLAYER_COLORS[seat] }} />
        Offer a trade
        <button
          className="trade-clear"
          disabled={busy || (!gives.length && !wants.length)}
          onClick={() => setDraft(EMPTY_TRADE)}
        >
          Clear
        </button>
      </div>
      {(["gives", "wants"] as const).map((side) => {
        const giving = side === "gives";
        const cards = draft[side];
        return (
          <TradeSide
            key={side}
            giving={giving}
            hint={allowsPair(side) ? "Pick 1 or 2 cards" : "Pick 1 card"}
            picks={cards}
            busy={busy}
            canPick={(r) => canAdd(side, r)}
            onPick={(r) => setDraft({ ...draft, [side]: [...cards, r] })}
            onRemove={(i) => setDraft({ ...draft, [side]: cards.filter((_, j) => j !== i) })}
          />
        );
      })}
      <TradeFooter
        label={
          match?.label ??
          (!gives.length
            ? "Pick a card to give"
            : !wants.length
              ? "Pick a card to get"
              : "Add or change a card")
        }
        ready={!!match}
        busy={busy}
        onSend={() => match && onPick(match.index)}
        onCancel={onClose}
      />
    </section>
  );
}

/** Another player's offer to the human: what the human gets on top, what
 * they give below, and yes / no on the right. */
function TradeOfferCard({
  view,
  state,
  onPick,
}: {
  view: GameView;
  state: FullState;
  onPick: (idx: number) => void;
}) {
  if (state.phase !== "respond_to_trade" || !state.phase_data) return null;
  const accept = view.legal_actions.find((a) => a.kind === "accept_trade");
  const reject = view.legal_actions.find((a) => a.kind === "reject_trade");
  if (!accept && !reject) return null;
  const data = state.phase_data as {
    offerer: number;
    gives: ResourceCounts;
    wants: ResourceCounts;
  };
  const me = view.human_seat;
  return (
    <div className="trade-offer">
      <div className="trade-offer-title">
        <span className="dot" style={{ background: PLAYER_COLORS[data.offerer] }} />
        P{data.offerer} offers you a trade
      </div>
      <div className="trade-offer-body">
        <div className="trade-rows">
          <div className="trade-row get">
            <span className="dot" style={{ background: PLAYER_COLORS[me] }} />
            <span className="trade-arrow" aria-hidden>⬇</span>
            <span className="trade-row-label">You get</span>
            <TradeCards counts={data.gives} />
          </div>
          <div className="trade-row give">
            <span className="dot" style={{ background: PLAYER_COLORS[data.offerer] }} />
            <span className="trade-arrow" aria-hidden>⬆</span>
            <span className="trade-row-label">You give</span>
            <TradeCards counts={data.wants} />
          </div>
        </div>
        <div className="trade-buttons">
          <button
            className="trade-yes"
            disabled={!accept}
            title={accept ? "Accept the trade" : "You don't have the cards for this trade"}
            onClick={() => accept && onPick(accept.index)}
          >
            ✔ Yes
          </button>
          <button
            className="trade-no"
            disabled={!reject}
            title="Reject the trade"
            onClick={() => reject && onPick(reject.index)}
          >
            ✖ No
          </button>
        </div>
      </div>
    </div>
  );
}

const TRADE_ANSWERS: Record<TradeAnswer, { mark: string; text: string }> = {
  accepted: { mark: "✔", text: "Accepted" },
  rejected: { mark: "✖", text: "Rejected" },
};

/** The human's own offer: what they give and get, then how each opponent
 * answered, with a button on every player who accepted to trade with them.
 * Stays up after an offer nobody accepted, until the human's next action. */
function OwnTradeOfferCard({
  view,
  onPick,
}: {
  view: GameView;
  onPick: (idx: number) => void;
}) {
  const offer = ownTradeOffer(view);
  if (!offer) return null;
  const me = view.human_seat;
  const { decline } = offer;
  const anyAccepted = offer.responses.some((r) => r.answer === "accepted");
  return (
    <div className="trade-offer">
      <div className="trade-offer-title">
        <span className="dot" style={{ background: PLAYER_COLORS[me] }} />
        {decline
          ? "Your offer: pick who to trade with"
          : anyAccepted
            ? "Your offer"
            : "Your offer: nobody accepted"}
      </div>
      <div className="trade-rows">
        <div className="trade-row give">
          <span className="trade-arrow" aria-hidden>⬆</span>
          <span className="trade-row-label">You give</span>
          <TradeCards counts={offer.gives} />
        </div>
        <div className="trade-row get">
          <span className="trade-arrow" aria-hidden>⬇</span>
          <span className="trade-row-label">You get</span>
          <TradeCards counts={offer.wants} />
        </div>
      </div>
      <ul className="trade-responses">
        {offer.responses.map(({ seat, answer, select }) => (
          <li key={seat} className={`trade-response ${answer}`}>
            <span className="dot" style={{ background: PLAYER_COLORS[seat] }} />
            <span className="trade-response-who">P{seat}</span>
            <span className="trade-response-answer">
              <span aria-hidden>{TRADE_ANSWERS[answer].mark}</span>{" "}
              {TRADE_ANSWERS[answer].text}
            </span>
            {select && (
              <button
                className="trade-yes"
                title={`Trade with P${seat}`}
                onClick={() => onPick(select.index)}
              >
                Trade
              </button>
            )}
          </li>
        ))}
      </ul>
      {decline && (
        <button
          className="trade-cancel"
          title="Trade with nobody"
          onClick={() => onPick(decline.index)}
        >
          Cancel the trade
        </button>
      )}
    </div>
  );
}

const ACTION_KIND_LABELS: Record<string, string> = {
  roll_dice: "Roll dice",
  build_road: "Build road",
  build_settlement: "Build settlement",
  build_city: "Build city",
  buy_dev_card: "Buy dev card",
  play_knight: "Play knight",
  play_victory_point: "Reveal victory point",
  play_road_building: "Play road building",
  play_year_of_plenty: "Play year of plenty",
  play_monopoly: "Play monopoly",
  year_of_plenty_select: "Year of plenty: pick a resource",
  monopoly_select: "Monopoly: pick a resource",
  move_robber: "Move robber",
  steal_card: "Steal card",
  discard_resource: "Discard",
  accept_trade: "Accept the trade",
  reject_trade: "Reject the trade",
  select_trade_partner: "Pick a trade partner",
  end_turn: "End turn",
};

type TradePanel = "bank" | "players";

function LegalActionsPanel({
  view,
  onPick,
  openTrade,
  onOpenTrade,
}: {
  view: GameView;
  onPick: (idx: number) => void;
  /** The trade panel already open, whose button is left out. */
  openTrade: TradePanel | null;
  onOpenTrade: (panel: TradePanel) => void;
}) {
  const canBankTrade = openTrade !== "bank" && bankTrades(view.legal_actions).size > 0;
  const canOffer = openTrade !== "players" && offersAfterInitiate(view).length > 0;
  const byKind = new Map<string, DecodedAction[]>();
  for (const a of view.legal_actions) {
    // These actions have dedicated trade controls.
    if (
      a.kind === "maritime_trade" ||
      a.kind === "initiate_trade" ||
      a.kind === "broadcast_trade_offer" ||
      a.kind === "accept_trade" ||
      a.kind === "reject_trade" ||
      a.kind === "select_trade_partner"
    ) {
      continue;
    }
    const list = byKind.get(a.kind) ?? [];
    list.push(a);
    byKind.set(a.kind, list);
  }
  if (byKind.size === 0 && !canBankTrade && !canOffer) return null;
  const total = Array.from(byKind.values()).reduce(
    (n, l) => n + l.length,
    Number(canBankTrade) + Number(canOffer),
  );
  return (
    <div className="action-list">
      <h4>Available actions ({total})</h4>
      {canBankTrade && (
        <button onClick={() => onOpenTrade("bank")}>Trade with the bank</button>
      )}
      {canOffer && <button onClick={() => onOpenTrade("players")}>Offer a trade</button>}
      {Array.from(byKind.entries()).map(([kind, acts]) => {
        const label = ACTION_KIND_LABELS[kind] ?? kind;
        const onBoard = !NON_BOARD_KINDS.has(kind) && isBoardAction(acts[0]);
        if (SINGLE_BUTTON_KINDS.has(kind) && acts.length === 1) {
          return (
            <button key={kind} onClick={() => onPick(acts[0].index)}>
              {label}
            </button>
          );
        }
        if (onBoard) {
          return (
            <div key={kind} className="action-summary">
              <span>{label}</span>
              <span className="count">
                {acts.length} {acts.length === 1 ? "spot" : "spots"} on board
              </span>
            </div>
          );
        }
        return (
          <div key={kind} className="action-group">
            <div className="action-group-label">
              {label} ({acts.length})
            </div>
            {acts.map((a) => (
              <button key={a.index} onClick={() => onPick(a.index)}>
                {a.label}
              </button>
            ))}
          </div>
        );
      })}
    </div>
  );
}

function TopAiPanel({
  view,
  onHover,
}: {
  view: GameView;
  /** The move under the pointer, to highlight on the board; null on leave. */
  onHover: (move: DecodedAction | null) => void;
}) {
  if (!view.is_human_turn || view.top_ai_moves.length === 0) return null;
  return (
    <div className="ai-panel">
      <h4>Bot would pick</h4>
      <ol>
        {view.top_ai_moves.map((m, i) => {
          const onBoard = isBoardAction(m);
          return (
            <li
              key={i}
              className={onBoard ? "on-board" : undefined}
              onMouseEnter={onBoard ? () => onHover(m) : undefined}
              onMouseLeave={onBoard ? () => onHover(null) : undefined}
            >
              <span className={`rank rank-${i}`}>#{i + 1}</span>
              <span>{m.label}</span>
              {m.logit !== undefined && (
                <span className="logit">{m.logit.toFixed(2)}</span>
              )}
              {!onBoard && (
                <span className="hint" title="not shown on board">
                  ◇
                </span>
              )}
            </li>
          );
        })}
      </ol>
      <p className="hint">
        On-board suggestions are also outlined in yellow on the board; hover
        one to spotlight it.
      </p>
    </div>
  );
}

function ActionHistory({
  view,
  historyLen,
}: {
  view: GameView;
  historyLen: number;
}) {
  const { human_seat } = view;
  if (view.history === undefined) {
    return (
      <div className="ai-log">
        <h4>Action history</h4>
        <p className="hint">
          The server didn&apos;t send any history. Restart it to pick up the
          latest code.
        </p>
      </div>
    );
  }
  // Only what the replay has reached so far.
  const history = view.history.slice(0, historyLen);
  if (history.length === 0) {
    return (
      <div className="ai-log">
        <h4>Action history</h4>
        <p className="hint">No actions yet.</p>
      </div>
    );
  }
  // Everything after the human's most recent action is "new" since their move.
  let lastHumanSeq = -1;
  for (let i = history.length - 1; i >= 0; i--) {
    const e = history[i];
    if (e.seat === human_seat && e.action.kind !== "roll_dice") {
      lastHumanSeq = e.seq;
      break;
    }
  }
  return (
    <div className="ai-log">
      <h4>Action history ({history.length})</h4>
      <ul>
        {[...history].reverse().map((entry) => {
          const isRoll = entry.dice !== undefined;
          const classes = [
            entry.seq > lastHumanSeq ? "new" : "",
            entry.seat === human_seat ? "mine" : "",
            isRoll ? "roll" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <li key={entry.seq} className={classes}>
              <span className="seq">{entry.seq + 1}</span>
              <span
                className="dot"
                style={{ background: PLAYER_COLORS[entry.seat] }}
              />
              <span className="who">
                P{entry.seat}
                {entry.seat === human_seat && " (you)"}
              </span>
              {isRoll ? (
                <span className={`dice-chip${entry.dice === 7 ? " seven" : ""}`}>
                  🎲 {entry.dice}
                </span>
              ) : (
                <span>{entry.action.label}</span>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

export function GamePage({
  driver,
  title = "rcatan",
  controls,
  showBotHints = false,
  showDebug = false,
}: GamePageProps) {
  const [view, setView] = useState<GameView | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [muted, setMutedState] = useState(isMuted);
  // Only matters on narrow screens, where the header controls collapse.
  const [menuOpen, setMenuOpen] = useState(false);
  // The trade panel the human opened, and at which position: any move since
  // closes it.
  const [tradeOpen, setTradeOpen] = useState<{ panel: TradePanel; at: string } | null>(null);
  const [hoveredHint, setHoveredHint] = useState<DecodedAction | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const pb = usePlayback(view);

  async function start(seat?: number) {
    setMenuOpen(false);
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
      const v = await driver.act(view, idx);
      setHoveredHint(null);
      setView(v);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  /** Start a trade and send its offer in one go. */
  async function sendOffer(idx: number) {
    const initiate = view?.legal_actions.find((a) => a.kind === "initiate_trade");
    if (!view || !initiate || busy) return;
    setBusy(true);
    setError(null);
    let v = view;
    try {
      v = await driver.act(v, initiate.index);
      v = await driver.act(v, idx);
      setHoveredHint(null);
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

  // Shown above the board, or in the menu on narrow screens.
  const playbackSettings = (
    <>
      <span className="speed" title="Replay speed">
        {([1, 2, 4] as Speed[]).map((s) => (
          <button
            key={s}
            className={pb.speed === s ? "active" : undefined}
            onClick={() => pb.setSpeed(s)}
          >
            {s}×
          </button>
        ))}
      </span>
      <button
        onClick={() => {
          setMuted(!muted);
          setMutedState(!muted);
        }}
        title={muted ? "Unmute sounds" : "Mute sounds"}
      >
        {muted ? "🔇" : "🔊"}
      </button>
    </>
  );

  return (
    <div className="app">
      <header>
        <h1>{title}</h1>
        <button
          className="menu-toggle"
          aria-expanded={menuOpen}
          aria-controls="game-menu"
          onClick={() => setMenuOpen(!menuOpen)}
        >
          {menuOpen ? "✕ Close" : "☰ Menu"}
        </button>
        <div id="game-menu" className={`controls${menuOpen ? " open" : ""}`}>
          {controls}
          <button onClick={() => start()} disabled={busy}>
            New game (random seat)
          </button>
          {[0, 1, 2, 3].map((s) => (
            <button key={s} onClick={() => start(s)} disabled={busy}>
              New as P{s}
            </button>
          ))}
          <span className="playback-controls in-menu">{playbackSettings}</span>
        </div>
      </header>

      {error && <div className="error">error: {error}</div>}

      {view && (() => {
        const state = pb.shown?.state ?? view.state;
        const historyLen = pb.shown?.historyLen ?? view.history?.length ?? 0;
        const playing = pb.playing;
        const finished = view.finished && !playing;
        const actor =
          (playing ? pb.shown?.actor : undefined) ?? state.current_player;
        // Hold input until the replay has caught up with the server.
        const humanTurn = view.is_human_turn && !playing;
        const position = `${view.game_id}-${historyLen}`;
        const openTrade = tradeOpen?.at === position ? tradeOpen.panel : null;
        // Listed by the engine only once a trade has been started.
        const offers = humanTurn
          ? view.legal_actions.filter((a) => a.kind === "broadcast_trade_offer")
          : [];
        return (
          <div
            className="layout"
            style={{ ["--fx-speed" as string]: pb.speed }}
          >
            <div className="board-wrap">
              <div className="status">
                {state.last_dice_roll !== null && (
                  <span
                    key={`${historyLen}-${state.last_dice_roll}`}
                    className={`dice${state.last_dice_roll === 7 ? " seven" : ""}`}
                    title="last dice roll"
                  >
                    🎲 {state.last_dice_roll}
                  </span>
                )}
                {finished ? null : playing ? (
                  <span className="phase-text">
                    {actor === view.human_seat ? "You" : `P${actor}`}:{" "}
                    {replayPhaseText(state, actor)}
                  </span>
                ) : view.is_human_turn ? (
                  <span className="phase-text your-turn">
                    Your turn: {yourPhaseText(state, view.human_seat, view.legal_actions)}
                  </span>
                ) : (
                  <span className="phase-text">Bot thinking…</span>
                )}
                {!finished && showDebug && <PhaseLabel state={state} />}
                <span className="playback-controls">
                  {playing && (
                    <button onClick={pb.skip} title="Jump to the end of the replay">
                      Skip ⏭
                    </button>
                  )}
                  <span className="playback-settings">{playbackSettings}</span>
                </span>
              </div>
              {finished && <WinnerBanner view={view} />}
              <div className="board-stage">
                <Board
                  state={state}
                  legalActions={humanTurn ? view.legal_actions : []}
                  topAiMoves={humanTurn && showBotHints ? view.top_ai_moves : []}
                  isHumanTurn={humanTurn}
                  onAction={act}
                  svgRef={svgRef}
                  fx={pb.boardFx}
                  highlight={humanTurn && showBotHints ? hoveredHint : null}
                />
                {pb.dice && (
                  <DiceOverlay key={pb.dice.key} dice={pb.dice} speed={pb.speed} />
                )}
                {pb.toast && <Toast key={pb.toast.key} toast={pb.toast} />}
              </div>
            </div>

            <aside className="sidebar">
              <PlayersPanel
                view={view}
                state={state}
                playing={playing}
                current={actor}
              />
              <BankPanel state={state} />
              {humanTurn && (
                <TradeOfferCard view={view} state={state} onPick={act} />
              )}
              {humanTurn && <OwnTradeOfferCard view={view} onPick={act} />}
              {offers.length > 0 && (
                <TradeComposer
                  key={position}
                  offers={offers}
                  seat={view.human_seat}
                  busy={busy}
                  onPick={act}
                />
              )}
              {humanTurn && openTrade === "players" && (
                <TradeComposer
                  offers={offersAfterInitiate(view)}
                  seat={view.human_seat}
                  busy={busy}
                  onPick={sendOffer}
                  onClose={() => setTradeOpen(null)}
                />
              )}
              {humanTurn && openTrade === "bank" && (
                <BankTradeComposer
                  legal={view.legal_actions}
                  seat={view.human_seat}
                  busy={busy}
                  onPick={act}
                  onClose={() => setTradeOpen(null)}
                />
              )}
              {humanTurn && showBotHints && <TopAiPanel view={view} onHover={setHoveredHint} />}
              {humanTurn && (
                <LegalActionsPanel
                  view={view}
                  onPick={act}
                  openTrade={openTrade}
                  onOpenTrade={(panel) => setTradeOpen({ panel, at: position })}
                />
              )}
              <ActionHistory view={view} historyLen={historyLen} />
            </aside>
          </div>
        );
      })()}
    </div>
  );
}
