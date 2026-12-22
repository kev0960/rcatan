import type { DecodedAction } from "./types";

/** The bank and port trades worth offering, as give → want → action. The
 * engine lists every rate a player has (4:1 next to a port's 2:1) and trades
 * of a resource for itself; only the cheapest rate of the real ones is kept. */
export function bankTrades(
  legal: DecodedAction[],
): Map<string, Map<string, DecodedAction>> {
  const trades = new Map<string, Map<string, DecodedAction>>();
  for (const a of legal) {
    if (a.kind !== "maritime_trade") continue;
    const give = a.give_resource!;
    const want = a.want_resource!;
    if (give === want) continue;
    const byWant = trades.get(give) ?? new Map<string, DecodedAction>();
    const best = byWant.get(want);
    if (!best || a.give_amount! < best.give_amount!) byWant.set(want, a);
    trades.set(give, byWant);
  }
  return trades;
}
