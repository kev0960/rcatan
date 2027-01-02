// The Worker behind online games. Static files are served before it runs, so
// it only sees /api:
//
//   POST /api/rooms        {token}  -> {code}   make a room; the token's
//                                               owner is its host
//   GET  /api/rooms/<code>          WebSocket   join it (online/protocol.ts)

import {
  CODE_ALPHABET,
  CODE_LENGTH,
  CODE_PATTERN,
  TOKEN_PATTERN,
} from "@rcatan/game/online";

export { Room } from "./room";

function randomCode(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(CODE_LENGTH));
  return Array.from(bytes, (b) => CODE_ALPHABET[b % CODE_ALPHABET.length]).join("");
}

async function createRoom(request: Request, ctx: ExecutionContext): Promise<Response> {
  const body: unknown = await request.json().catch(() => null);
  const token = (body as { token?: unknown } | null)?.token;
  if (typeof token !== "string" || !TOKEN_PATTERN.test(token)) {
    return Response.json({ error: "bad token" }, { status: 400 });
  }
  // A code already in use is very unlikely; two in a row, more so.
  for (let i = 0; i < 5; i++) {
    const code = randomCode();
    if (await ctx.exports.Room.getByName(code).create(code, token)) {
      return Response.json({ code });
    }
  }
  return Response.json({ error: "no free room code" }, { status: 503 });
}

export default {
  async fetch(request, _env, ctx): Promise<Response> {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/rooms") {
      if (request.method !== "POST") return new Response(null, { status: 405 });
      return createRoom(request, ctx);
    }
    const code = /^\/api\/rooms\/([^/]+)$/.exec(pathname)?.[1];
    if (code && CODE_PATTERN.test(code)) {
      if (request.headers.get("Upgrade")?.toLowerCase() !== "websocket") {
        return new Response("expected a WebSocket", { status: 426 });
      }
      return ctx.exports.Room.getByName(code).fetch(request);
    }
    return new Response("not found", { status: 404 });
  },
} satisfies ExportedHandler<Env>;
