// Wire types — mirror what the Starlette backend returns.

export interface Tile {
  tile_id: number;
  resource: "brick" | "lumber" | "ore" | "grain" | "wool" | "desert";
  dice: number;
  has_robber: boolean;
}

export interface RoadOnBoard {
  road_id: number;
  player: number;
}

export interface StructureOnBoard {
  node_id: number;
  building: "settlement" | "city";
  player: number;
}

export interface PlayerInfo {
  id: number;
  // Opponents' hidden VP cards are excluded while the game is running.
  vp: number;
  public_vp: number;
  knights_played: number;
  road_length: number;
  dev_cards: number;
  cards: {
    brick: number;
    lumber: number;
    ore: number;
    grain: number;
    wool: number;
  };
  // Resource cards in total. Online views send it for opponents, whose
  // `cards` are then all zero.
  card_count?: number;
  // Dev cards by kind: the playable hand, and those bought this turn
  // (playable from the next). Only the human's own while the game runs;
  // missing from servers built before the engine exported them.
  dev_hand?: DevCounts;
  dev_bought?: DevCounts;
}

export type DevCardKind =
  | "knight"
  | "victory_point"
  | "road_building"
  | "year_of_plenty"
  | "monopoly";

export type DevCounts = Record<DevCardKind, number>;

export type Phase =
  | "initial_settlement_placement"
  | "initial_road_placement"
  | "discard"
  | "move_robber"
  | "steal_resource"
  | "before_roll"
  | "continue_action"
  | "propose_trade"
  | "respond_to_trade"
  | "select_trade_partner"
  | "game_ended";

export interface FullState {
  current_player: number;
  last_dice_roll: number | null;
  winner: number | null;
  phase: Phase;
  phase_data: Record<string, unknown> | null;
  longest_road: { player: number; length: number } | null;
  largest_army: { player: number; knights: number } | null;
  tiles: Tile[];
  roads: RoadOnBoard[];
  structures: StructureOnBoard[];
  players: PlayerInfo[];
  // Resource cards left in the bank, and dev cards left in the deck.
  // Missing from servers built before the engine exported them.
  bank?: Record<"brick" | "lumber" | "ore" | "grain" | "wool", number>;
  dev_cards_left?: number;
  trade_offers_left?: number;
}

export interface DecodedAction {
  index: number;
  kind: string;
  label: string;
  // Optional fields per kind
  road_id?: number;
  node_id?: number;
  tile_id?: number;
  player_id?: number;
  resource?: string;
  give_resource?: string;
  give_amount?: number;
  want_resource?: string;
  dev_card?: string;
  // broadcast_trade_offer: what the offerer gives and wants.
  gives?: Record<string, number>;
  wants?: Record<string, number>;
  // Only present in top_ai_moves
  logit?: number;
}

export interface AIActionLog {
  seat: number;
  action: DecodedAction;
}

export interface HistoryEntry {
  seq: number;
  seat: number;
  action: DecodedAction;
  // Present on "Rolled N" entries: rolls the engine made on its own, and
  // explicit roll_dice actions.
  dice?: number;
}

/** What a step did to one hand: cards gained (or lost, negative) by resource.
 * `hidden` counts cards whose kind the viewer may not know. */
export type CardChange = Partial<Record<string, number>>;

/** A board snapshot: the state once history reached `seq_end` entries. */
export interface Frame {
  seq_end: number;
  state: FullState;
  // What the step leading here did to each seat's hand. Sent with online
  // views, where opponents' hands can't be compared across frames.
  card_changes?: CardChange[];
}

export interface GameView {
  game_id: string;
  human_seat: number;
  is_human_turn: boolean;
  finished: boolean;
  winner: number | null;
  state: FullState;
  legal_actions: DecodedAction[];
  top_ai_moves: DecodedAction[];
  last_ai_actions: AIActionLog[];
  history?: HistoryEntry[];
  // The last request's steps, for replay: frames[0] is the board before its
  // first step, each later frame the board after one step.
  frames?: Frame[];
}
