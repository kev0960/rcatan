import { expect, test } from "vitest";
import { bankTrades } from "./bankTrade";
import { decodeAction } from "./local/actions";

// Every bank trade in the catalog: 5 gives × 3 rates × 5 wants.
const all = Array.from({ length: 75 }, (_, i) => decodeAction(208 + i, 0));

test("keeps the cheapest rate and drops same-resource trades", () => {
  const trades = bankTrades(all);
  expect(trades.size).toBe(5);
  for (const [give, wants] of trades) {
    expect(wants.size).toBe(4);
    expect(wants.has(give)).toBe(false);
    for (const [want, a] of wants) {
      expect(a).toMatchObject({ give_resource: give, want_resource: want, give_amount: 2 });
    }
  }
});

test("only lists what is legal", () => {
  const legal = all.filter(
    (a) => a.give_resource === "brick" && a.give_amount === 4 && a.want_resource !== "ore",
  );
  const trades = bankTrades([...legal, decodeAction(283, 0)]);
  expect([...trades.keys()]).toEqual(["brick"]);
  expect([...trades.get("brick")!.keys()]).toEqual(["lumber", "grain", "wool"]);
  expect(bankTrades([decodeAction(283, 0)]).size).toBe(0);
});
